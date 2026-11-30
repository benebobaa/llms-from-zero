// Interactive explorer: the roofline of a chip.
//
//   attainable = min(P, I x B)        P = peak compute (GFLOP/s), B = bandwidth (GB/s), I = intensity (FLOP/byte)
//   ridge      = P / B                limit = "memory" if I x B < P else "compute"
//   share      = attainable / P       (fraction of the compute roof)
//
// Presets and quick-set intensities come from roofline.props.json (data/make-props.py: measured values read
// from data/lab-4-1-roofline/*.csv, spec values from the named public pages, labelled "spec, not measured").
// Server-rendered, then hydrated: no browser-only calls during render. Colours: var(--cds-*) only; the roof,
// the shaded side and the point are told apart by line weight, shape and text, not by colour alone.
import { useId, useRef, useState } from 'react';

const X_LO = -2; // log10 of intensity 0.01
const X_HI = 4; // log10 of intensity 10,000
const P_RANGE = [1, 6.5]; // log10 GFLOP/s: 10 .. ~3.2 million
const B_RANGE = [1, 4.3]; // log10 GB/s: 10 .. ~20,000

const VB_W = 560;
const VB_H = 372;
const PAD = { top: 16, right: 18, bottom: 48, left: 66 };
const PLOT_W = VB_W - PAD.left - PAD.right;
const PLOT_H = VB_H - PAD.top - PAD.bottom;
const mono = 'var(--font-mono, ui-monospace, Menlo, Consolas, monospace)';

const lg = Math.log10;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const r1 = (n) => Math.round(n * 10) / 10;

function group(n, d) {
  const [i, f] = Number(n).toFixed(d).split('.');
  const g = i.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  return f ? `${g}.${f}` : g;
}
// up to one decimal, trailing ".0" dropped: 336.2, 360, 12,737.5
const fmtN = (n) => group(n, 1).replace(/\.0$/, '');
const fmtI = (n) => (n < 1 ? n.toFixed(3) : n < 10 ? n.toFixed(2) : group(n, 1));
const fmtAtt = (n) => (n < 1 ? n.toFixed(3) : n < 10 ? n.toFixed(2) : group(n, 1));
const fmtPct = (n) => (n < 0.1 ? n.toFixed(2) : n.toFixed(1));

// Liang-Barsky: clip the segment (x0, y0)-(x1, y1) to the box [xa, xb] x [ya, yb]; null if outside.
function clipSeg(x0, y0, x1, y1, xa, xb, ya, yb) {
  let t0 = 0;
  let t1 = 1;
  const dx = x1 - x0;
  const dy = y1 - y0;
  const tests = [
    [-dx, x0 - xa],
    [dx, xb - x0],
    [-dy, y0 - ya],
    [dy, yb - y0],
  ];
  for (const [p, q] of tests) {
    if (p === 0) {
      if (q < 0) return null;
    } else {
      const t = q / p;
      if (p < 0) {
        if (t > t1) return null;
        if (t > t0) t0 = t;
      } else {
        if (t < t0) return null;
        if (t < t1) t1 = t;
      }
    }
  }
  return [x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy];
}

export default function RooflineExplorer({ presets = [], quick = [], initialPreset, initialIntensity = 0.0833 }) {
  const idPrefix = useId();
  const first = presets.find((p) => p.id === initialPreset) || presets[0] || { id: 'custom', P: 9477.7, B: 336.2, precision: 'float32', label: 'custom', source: '', kind: '' };
  const [presetId, setPresetId] = useState(first.id);
  const [P, setP] = useState(first.P);
  const [B, setB] = useState(first.B);
  const [I, setI] = useState(initialIntensity);
  const svgRef = useRef(null);
  const dragging = useRef(false);

  const preset = presets.find((p) => p.id === presetId) || null;

  // ---- the maths ----
  const ridge = P / B;
  const memLimit = I * B;
  const attainable = Math.min(P, memLimit);
  const limit = memLimit < P ? 'memory' : 'compute';
  const share = (attainable / P) * 100;

  // ---- axes ----
  const yMax = Math.max(2000000, P * 2);
  const Y_HI = lg(yMax);
  const toX = (x) => PAD.left + ((lg(x) - X_LO) / (X_HI - X_LO)) * PLOT_W;
  const toY = (y) => PAD.top + ((Y_HI - lg(clamp(y, 1, yMax))) / Y_HI) * PLOT_H;
  const px = (lx) => PAD.left + ((lx - X_LO) / (X_HI - X_LO)) * PLOT_W;
  const py = (ly) => PAD.top + ((Y_HI - ly) / Y_HI) * PLOT_H;
  const bottom = PAD.top + PLOT_H;
  const right = PAD.left + PLOT_W;

  const yTicks = [];
  for (let e = 0; e <= Math.floor(Y_HI + 1e-9); e += 1) yTicks.push(10 ** e);
  const xTicks = [0.01, 0.1, 1, 10, 100, 1000, 10000];

  // roof as two segments in log-log space, clipped to the plot box
  const lr = lg(ridge);
  const segs = [
    [X_LO, lg(B) + X_LO, lr, lg(P)], // memory slope: log y = log B + log x
    [lr, lg(P), X_HI, lg(P)], // flat compute roof
  ];
  const roofPath = segs
    .map((s) => {
      // the slope only exists left of the ridge, the flat roof only right of it
      const c = clipSeg(s[0], s[1], s[2], s[3], X_LO, X_HI, 0, Y_HI);
      if (!c) return '';
      return `M${px(c[0]).toFixed(1)} ${py(c[1]).toFixed(1)}L${px(c[2]).toFixed(1)} ${py(c[3]).toFixed(1)}`;
    })
    .join('');
  const ridgeIn = ridge >= 0.01 && ridge <= 10000;
  const rx = ridgeIn ? toX(ridge) : lr < X_LO ? PAD.left : right;

  const ix = toX(I);
  const iy = toY(attainable);
  const offBottom = attainable < 1;

  // ---- pointer and keyboard ----
  const setLogI = (l) => setI(10 ** clamp(l, X_LO, X_HI));
  const fromEvent = (e) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    if (!rect.width) return;
    const vx = ((e.clientX - rect.left) / rect.width) * VB_W;
    setLogI(X_LO + ((vx - PAD.left) / PLOT_W) * (X_HI - X_LO));
  };
  const onDown = (e) => {
    dragging.current = true;
    if (e.currentTarget.setPointerCapture) e.currentTarget.setPointerCapture(e.pointerId);
    fromEvent(e);
  };
  const onMove = (e) => {
    if (dragging.current) fromEvent(e);
  };
  const onUp = () => {
    dragging.current = false;
  };
  const onKey = (e) => {
    const step = e.shiftKey ? 0.25 : 0.05;
    if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') setLogI(lg(I) - step);
    else if (e.key === 'ArrowRight' || e.key === 'ArrowUp') setLogI(lg(I) + step);
    else if (e.key === 'Home') setLogI(X_LO);
    else if (e.key === 'End') setLogI(X_HI);
    else return;
    e.preventDefault();
  };

  const choosePreset = (id) => {
    const p = presets.find((q) => q.id === id);
    if (!p) return;
    setPresetId(p.id);
    setP(p.P);
    setB(p.B);
  };
  const reset = () => {
    choosePreset(first.id);
    setI(initialIntensity);
  };

  const pId = `${idPrefix}-p`;
  const bId = `${idPrefix}-b`;
  const iId = `${idPrefix}-i`;
  const presetSel = `${idPrefix}-preset`;

  const halo = { stroke: 'var(--cds-bg-primary)', strokeWidth: 3.5, paintOrder: 'stroke' };
  const memW = rx - PAD.left;
  const cmpW = right - rx;
  const precision = preset ? preset.precision : 'custom';
  const kind = preset ? preset.kind : 'custom values';

  const labelRight = ix > PAD.left + PLOT_W * 0.62;
  const valueLabel = `${fmtAtt(attainable)} GFLOP/s`;

  return (
    <div className="explorer-root">
      <div className="explorer-header">
        <span className="explorer-metric" aria-live="polite">
          {limit}-bound · {fmtPct(share)} % of compute roof
        </span>
        <div className="explorer-legend" aria-label="Plot legend">
          <span className="explorer-legend-item">
            <svg width="22" height="12" viewBox="0 0 22 12" aria-hidden="true">
              <path d="M1 10L10 2H21" fill="none" stroke="var(--cds-chart-categorical-1)" strokeWidth="2.4" />
            </svg>
            roof: min(P, I × B)
          </span>
          <span className="explorer-legend-item">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
              <circle cx="6" cy="6" r="4.2" fill="var(--cds-chart-categorical-1)" />
            </svg>
            attainable
          </span>
          <span className="explorer-legend-item">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
              <polygon points="6,1.5 11,10.5 1,10.5" fill="var(--cds-bg-primary)" stroke="var(--cds-chart-categorical-1)" strokeWidth="1.6" />
            </svg>
            intensity I (drag)
          </span>
          <span className="explorer-legend-item">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
              <rect x="1" y="1" width="10" height="10" fill="var(--cds-chart-reference-tint)" stroke="var(--cds-border)" strokeWidth="1" />
            </svg>
            memory-bound side
          </span>
        </div>
      </div>

      <svg
        ref={svgRef}
        viewBox={`0 0 ${VB_W} ${VB_H}`}
        role="img"
        aria-label={`Roofline plot, log-log: intensity from 0.01 to 10,000 FLOP per byte against GFLOP per second. The roof rises with slope ${fmtN(B)} GB per second up to the ridge at ${fmtN(r1(ridge))} FLOP per byte, then stays flat at ${fmtN(P)} GFLOP per second. At intensity ${fmtI(I)} the operation is ${limit}-bound and attains ${fmtAtt(attainable)} GFLOP per second`}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={onUp}
        style={{ touchAction: 'pan-y' }}
      >
        {/* sides of the ridge */}
        {memW > 0 && <rect x={PAD.left} y={PAD.top} width={memW} height={PLOT_H} fill="var(--cds-chart-reference-tint)" />}
        {cmpW > 0 && <rect x={rx} y={PAD.top} width={cmpW} height={PLOT_H} fill="var(--cds-bg-primary)" />}

        {/* grid */}
        {yTicks.map((v) => (
          <g key={`y${v}`}>
            <line x1={PAD.left} y1={toY(v)} x2={right} y2={toY(v)} stroke="var(--cds-chart-grid)" strokeWidth="1" />
            <text x={PAD.left - 8} y={toY(v) + 4} textAnchor="end" fontSize="11" fontFamily={mono} fill="var(--cds-text-secondary)">
              {group(v, 0)}
            </text>
          </g>
        ))}
        {xTicks.map((v) => (
          <g key={`x${v}`}>
            <line x1={toX(v)} y1={PAD.top} x2={toX(v)} y2={bottom} stroke="var(--cds-chart-grid)" strokeWidth="1" />
            <text x={toX(v) + (v === 10000 ? 14 : 0)} y={bottom + 16} textAnchor="middle" fontSize="11" fontFamily={mono} fill="var(--cds-text-secondary)">
              {v >= 1 ? group(v, 0) : v}
            </text>
          </g>
        ))}
        <rect x={PAD.left} y={PAD.top} width={PLOT_W} height={PLOT_H} fill="none" stroke="var(--cds-chart-axis)" strokeWidth="1" />
        <text x={PAD.left + PLOT_W / 2} y={VB_H - 8} textAnchor="middle" fontSize="12" fontFamily={mono} fill="var(--cds-text-primary)">
          intensity I · FLOP per byte (log)
        </text>
        <text x="14" y={PAD.top + PLOT_H / 2} textAnchor="middle" fontSize="12" fontFamily={mono} fill="var(--cds-text-primary)" transform={`rotate(-90 14 ${PAD.top + PLOT_H / 2})`}>
          GFLOP/s (log)
        </text>

        {/* side labels */}
        {memW > 110 && (
          <text x={PAD.left + 8} y={bottom - 8} fontSize="11" fontFamily={mono} fontWeight="600" fill="var(--cds-text-primary)">
            memory-bound
          </text>
        )}
        {cmpW > 120 && (
          <text x={right - 8} y={bottom - 8} textAnchor="end" fontSize="11" fontFamily={mono} fontWeight="600" fill="var(--cds-text-primary)">
            compute-bound
          </text>
        )}

        {/* ridge */}
        {ridgeIn && (
          <g>
            <line x1={rx} y1={PAD.top} x2={rx} y2={bottom} stroke="var(--cds-chart-axis)" strokeWidth="1.2" strokeDasharray="5 4" />
            <text
              x={rx + (rx > right - 90 ? -6 : 6)}
              y={Math.max(PAD.top + 14, toY(P) - 9)}
              textAnchor={rx > right - 90 ? 'end' : 'start'}
              fontSize="11"
              fontFamily={mono}
              fill="var(--cds-text-primary)"
              {...halo}
            >
              ridge {fmtN(r1(ridge))}
            </text>
          </g>
        )}

        {/* the roof */}
        <path d={roofPath} fill="none" stroke="var(--cds-chart-categorical-1)" strokeWidth="2.6" strokeLinecap="round" />

        {/* drop line, attainable point, value */}
        <line x1={ix} y1={bottom} x2={ix} y2={iy} stroke="var(--cds-chart-categorical-1)" strokeWidth="1.3" strokeDasharray="3 3" />
        <line x1={PAD.left} y1={iy} x2={ix} y2={iy} stroke="var(--cds-chart-categorical-2)" strokeWidth="1" strokeDasharray="2 3" />
        <circle
          cx={ix}
          cy={iy}
          r="5.5"
          fill={offBottom ? 'var(--cds-bg-primary)' : 'var(--cds-chart-categorical-1)'}
          stroke="var(--cds-chart-categorical-1)"
          strokeWidth="2"
        />
        <text
          x={ix + (labelRight ? -10 : 10)}
          y={clamp(labelRight ? iy - 9 : iy + 20, PAD.top + 12, bottom - 28)}
          textAnchor={labelRight ? 'end' : 'start'}
          fontSize="11.5"
          fontFamily={mono}
          fontWeight="600"
          fill="var(--cds-text-primary)"
          {...halo}
        >
          {offBottom ? `below 1 GFLOP/s: ${valueLabel}` : valueLabel}
        </text>

        {/* draggable intensity handle on the x axis */}
        <rect
          x={PAD.left}
          y={PAD.top}
          width={PLOT_W}
          height={PLOT_H}
          fill="transparent"
          onPointerDown={onDown}
          style={{ cursor: 'ew-resize', touchAction: 'none' }}
        />
        <g
          role="slider"
          tabIndex={0}
          aria-label="Arithmetic intensity, FLOP per byte (drag, or use the arrow keys)"
          aria-valuemin={0.01}
          aria-valuemax={10000}
          aria-valuenow={Number(I.toPrecision(4))}
          aria-valuetext={`${fmtI(I)} FLOP per byte`}
          onKeyDown={onKey}
          onPointerDown={onDown}
          style={{ cursor: 'ew-resize', touchAction: 'none', outline: 'none' }}
        >
          <circle cx={ix} cy={bottom + 1} r="14" fill="transparent" />
          <polygon
            points={`${ix},${bottom - 11} ${ix - 8},${bottom + 3} ${ix + 8},${bottom + 3}`}
            fill="var(--cds-bg-primary)"
            stroke="var(--cds-chart-categorical-1)"
            strokeWidth="2"
          />
        </g>
      </svg>

      <div className="explorer-controls">
        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={presetSel}>Preset</label>
            <span className="explorer-metric">{precision}</span>
          </div>
          <select id={presetSel} className="explorer-select" value={presetId} onChange={(e) => choosePreset(e.target.value)}>
            {presetId === 'custom' && <option value="custom">custom (sliders moved)</option>}
            {presets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
          </select>
        </div>

        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={pId}>Peak compute P</label>
            <output htmlFor={pId}>{fmtN(P)} GFLOP/s</output>
          </div>
          <input
            id={pId}
            type="range"
            min={P_RANGE[0]}
            max={P_RANGE[1]}
            step={0.01}
            value={clamp(lg(P), P_RANGE[0], P_RANGE[1])}
            aria-valuetext={`${fmtN(P)} GFLOP per second`}
            onChange={(e) => {
              setP(10 ** Number(e.target.value));
              setPresetId('custom');
            }}
          />
        </div>

        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={bId}>Bandwidth B</label>
            <output htmlFor={bId}>{fmtN(B)} GB/s</output>
          </div>
          <input
            id={bId}
            type="range"
            min={B_RANGE[0]}
            max={B_RANGE[1]}
            step={0.01}
            value={clamp(lg(B), B_RANGE[0], B_RANGE[1])}
            aria-valuetext={`${fmtN(B)} GB per second`}
            onChange={(e) => {
              setB(10 ** Number(e.target.value));
              setPresetId('custom');
            }}
          />
        </div>

        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={iId}>Intensity I of the operation</label>
            <output htmlFor={iId}>{fmtI(I)} FLOP/byte</output>
          </div>
          <input
            id={iId}
            type="range"
            min={X_LO}
            max={X_HI}
            step={0.01}
            value={clamp(lg(I), X_LO, X_HI)}
            aria-valuetext={`${fmtI(I)} FLOP per byte`}
            onChange={(e) => setLogI(Number(e.target.value))}
          />
        </div>
      </div>

      <div className="explorer-inspector">
        <div className="explorer-inspector-head">
          <span style={{ fontFamily: mono, fontSize: '0.75rem', color: 'var(--cds-text-secondary)' }}>Set the intensity to</span>
          <button type="button" className="explorer-reset" onClick={reset}>
            Reset
          </button>
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', margin: '0.5rem 0 0.75rem' }}>
          {quick.map((q) => (
            <button
              key={q.id}
              type="button"
              className="explorer-reset"
              aria-pressed={Math.abs(lg(I) - lg(q.I)) < 1e-9}
              title={q.note}
              onClick={() => setI(q.I)}
            >
              {q.label} {fmtI(q.I)}
            </button>
          ))}
        </div>

        <div className="explorer-math" aria-live="polite">
          <div>
            Intensity {fmtI(I)} FLOP/byte: <strong>{limit}-bound</strong>. Attainable <strong>{fmtAtt(attainable)} GFLOP/s</strong> = {fmtPct(share)} % of the compute roof.
            Ridge {fmtN(r1(ridge))}.
          </div>
          <div style={{ color: 'var(--cds-text-secondary)' }}>
            I × B = {fmtAtt(memLimit)} GFLOP/s (memory roof) against P = {fmtN(P)} GFLOP/s (compute roof).
          </div>
        </div>

        <p style={{ margin: '0.75rem 0 0', fontSize: '0.8rem', color: 'var(--cds-text-secondary)' }}>
          {preset ? (
            <>
              <strong style={{ color: 'var(--cds-text-primary)' }}>{preset.label}</strong> ({preset.kind}). Source: {preset.source}
            </>
          ) : (
            <>Custom values: P and B come from the sliders, not from a datasheet or a measurement.</>
          )}
        </p>

        <table style={{ marginTop: '0.75rem', borderCollapse: 'collapse', fontSize: '0.78rem', width: '100%' }}>
          <caption style={{ textAlign: 'left', color: 'var(--cds-text-secondary)', paddingBottom: '0.25rem' }}>
            Ridge P / B of each preset (FLOP per byte); an operation left of its ridge is memory-bound
          </caption>
          <thead>
            <tr>
              <th scope="col" style={{ textAlign: 'left', borderBottom: '1px solid var(--cds-border)', padding: '2px 6px 2px 0' }}>Preset</th>
              <th scope="col" style={{ textAlign: 'left', borderBottom: '1px solid var(--cds-border)', padding: '2px 6px' }}>Kind</th>
              <th scope="col" style={{ textAlign: 'right', borderBottom: '1px solid var(--cds-border)', padding: '2px 0 2px 6px' }}>Ridge</th>
            </tr>
          </thead>
          <tbody>
            {presets.map((p) => (
              <tr key={p.id} style={{ fontWeight: p.id === presetId ? 600 : 400 }}>
                <td style={{ padding: '2px 6px 2px 0' }}>{p.label}</td>
                <td style={{ padding: '2px 6px', color: 'var(--cds-text-secondary)' }}>{p.kind.split(';')[0]}</td>
                <td style={{ padding: '2px 0 2px 6px', textAlign: 'right', fontFamily: mono }}>{fmtN(r1(p.P / p.B))}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
