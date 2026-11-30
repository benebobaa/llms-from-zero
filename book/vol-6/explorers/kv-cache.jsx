// Interactive explorer: the KV cache of a model.
//
//   per-token bytes = 2 x layers x kv_heads x head_dim x b        (b = bytes per number)
//   KV bytes        = per-token bytes x T x B                      (T tokens per sequence, B sequences)
//   weights bytes   = parameters x 2                               (16-bit weights)
//   largest B on a GPU = floor((memory - weights) / (per-token bytes x T))
//
// Presets, GPU memory lines and the lab's own figures come from kv-cache.props.json (data/make-props.py, from
// data/models.json and the Lab 6.1 / Lab 4.1 CSVs). Server-rendered, then hydrated: no browser-only calls during
// render. Colours: var(--cds-*) only; the bar, the three GPU lines and "does not fit" are told apart by line
// style, hatching and text, not by colour alone.
import { useId, useState } from 'react';

const VB_W = 560;
const VB_H = 190;
const PAD = { top: 54, right: 16, bottom: 52, left: 16 };
const PLOT_W = VB_W - PAD.left - PAD.right;
const PLOT_H = VB_H - PAD.top - PAD.bottom;
const LO = -3; // log10 GB at the left edge: 0.001 GB
const HI = 5; // log10 GB at the right edge: 100,000 GB
const mono = 'var(--font-mono, ui-monospace, Menlo, Consolas, monospace)';
const lg = Math.log10;
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function group(n, d = 0) {
  const [i, f] = Number(n).toFixed(d).split('.');
  const g = i.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  return f ? `${g}.${f}` : g;
}
const fmtGB = (v) => (v < 0.01 ? v.toFixed(4) : v < 10 ? v.toFixed(2) : v < 1000 ? v.toFixed(1) : group(v, 0));
const fmtB = (n) => group(Math.round(n), 0);
const fmtBytesNum = (b) => (b === 0.5 ? '0.5' : String(b));
const gibStr = (bytes) => {
  const gib = bytes / 1073741824;
  return gib < 1 ? `${(bytes / 1048576).toFixed(bytes / 1048576 < 10 ? 1 : 0)} MiB` : `${gib.toFixed(2)} GiB`;
};

export default function KvCacheExplorer({
  presets = [],
  gpus = [],
  initialPreset,
  initialTokens = 4096,
  initialBatch = 1,
  initialBytes = 2,
  quickTokens = [],
  tokenRange = [128, 1048576],
  batchRange = [1, 256],
  byteOptions = [],
  weightBytesPerParameter = 2,
  lab = null,
}) {
  const idPrefix = useId().replace(/:/g, '');
  const first = presets.find((p) => p.id === initialPreset) || presets[0];
  const [presetId, setPresetId] = useState(first.id);
  const [custom, setCustom] = useState({ layers: first.layers, qHeads: first.qHeads, kvHeads: first.kvHeads, headDim: first.headDim, billions: first.parameters / 1e9 });
  const [T, setT] = useState(initialTokens);
  const [B, setB] = useState(initialBatch);
  const [bytes, setBytes] = useState(initialBytes);
  const [subtract, setSubtract] = useState(false);

  const preset = presets.find((p) => p.id === presetId) || null;
  const m = preset
    ? { layers: preset.layers, qHeads: preset.qHeads, kvHeads: preset.kvHeads, headDim: preset.headDim, parameters: preset.parameters }
    : { layers: custom.layers, qHeads: custom.qHeads, kvHeads: custom.kvHeads, headDim: custom.headDim, parameters: custom.billions * 1e9 };

  // ---- the maths ----
  const perToken = 2 * m.layers * m.kvHeads * m.headDim * bytes;
  const kvBytes = perToken * T * B;
  const perTokenMha = 2 * m.layers * m.qHeads * m.headDim * bytes;
  const ratio = m.qHeads / m.kvHeads;
  const weights = m.parameters * weightBytesPerParameter;
  const kvGB = kvBytes / 1e9;

  const lines = gpus.map((g) => {
    const cap = g.bytes - (subtract ? weights : 0);
    const afterWeights = g.bytes - weights;
    const maxBatch = afterWeights > 0 ? Math.floor(afterWeights / (perToken * T)) : 0;
    return { ...g, capGB: Math.max(cap, 0) / 1e9, fitsBar: kvBytes <= cap, weightsFit: afterWeights > 0, maxBatch, afterGB: Math.max(afterWeights, 0) / 1e9 };
  });
  const fitting = lines.filter((l) => l.fitsBar);
  const notFitting = lines.filter((l) => !l.fitsBar);
  const crossed = lines.filter((l) => kvGB > l.capGB).sort((a, b) => a.capGB - b.capGB)[0] || null;

  // ---- axes ----
  const toX = (gb) => PAD.left + ((clamp(lg(Math.max(gb, 1e-9)), LO, HI) - LO) / (HI - LO)) * PLOT_W;
  const bottom = PAD.top + PLOT_H;
  const barY = PAD.top + 22;
  const barH = 34;
  const xEnd = toX(kvGB);
  const overflow = kvGB > 10 ** HI;
  const tiny = kvGB < 10 ** LO;
  const xCross = crossed ? toX(crossed.capGB) : null;
  const solidEnd = crossed ? Math.max(PAD.left, Math.min(xCross, xEnd)) : xEnd;
  const hatchId = `${idPrefix}-hatch`;
  const halo = { stroke: 'var(--cds-bg-primary)', strokeWidth: 3.5, paintOrder: 'stroke' };
  const labelRight = xEnd > PAD.left + PLOT_W * 0.72;

  const lineStyle = [
    { dash: undefined, w: 2.4 },
    { dash: '7 4', w: 2 },
    { dash: '2 4', w: 2.4 },
  ];
  const tickList = [-3, -2, -1, 0, 1, 2, 3, 4, 5];

  // ---- inputs ----
  const tLo = Math.log2(tokenRange[0]);
  const tHi = Math.log2(tokenRange[1]);
  const setPreset = (id) => {
    if (id === 'custom') {
      setCustom({ layers: m.layers, qHeads: m.qHeads, kvHeads: m.kvHeads, headDim: m.headDim, billions: m.parameters / 1e9 });
    }
    setPresetId(id);
  };
  const setCustomField = (key, raw, min) => {
    const v = Number(raw);
    if (!Number.isFinite(v)) return;
    setCustom((c) => ({ ...c, [key]: key === 'billions' ? Math.max(v, 0) : Math.max(Math.round(v), min) }));
  };
  const reset = () => {
    setPresetId(first.id);
    setT(initialTokens);
    setB(initialBatch);
    setBytes(initialBytes);
    setSubtract(false);
  };

  const idT = `${idPrefix}-t`;
  const idB = `${idPrefix}-b`;
  const idPreset = `${idPrefix}-preset`;
  const idSub = `${idPrefix}-sub`;
  const groupName = `${idPrefix}-bytes`;

  const labelFor = (l) => `${l.label}${subtract ? ' − weights' : ''}`;
  const noteStyle = { margin: '0.5rem 0 0', fontSize: '0.8rem', color: 'var(--cds-text-secondary)' };
  const cellL = { textAlign: 'left', padding: '2px 6px 2px 0', borderBottom: '1px solid var(--cds-border)' };
  const cellR = { textAlign: 'right', padding: '2px 0 2px 6px', borderBottom: '1px solid var(--cds-border)', fontFamily: mono };

  const verdict = `${fitting.length ? `Fits: ${fitting.map((l) => l.label).join(', ')}.` : 'Fits none of the three GPUs.'}${
    notFitting.length && fitting.length ? ` Does not fit: ${notFitting.map((l) => l.label).join(', ')}.` : ''
  }`;
  const twelve = lines[0];

  return (
    <div className="explorer-root">
      <div className="explorer-header">
        <span className="explorer-metric" aria-live="polite">
          KV cache {fmtGB(kvGB)} GB · {fitting.length ? `fits ${fitting.length} of ${lines.length}` : 'fits none'}
        </span>
        <div className="explorer-legend" aria-label="Plot legend">
          <span className="explorer-legend-item">
            <svg width="22" height="12" viewBox="0 0 22 12" aria-hidden="true">
              <rect x="1" y="1" width="20" height="10" fill="var(--cds-chart-categorical-2)" stroke="var(--cds-chart-categorical-1)" strokeWidth="1.2" />
            </svg>
            fits the first line
          </span>
          <span className="explorer-legend-item">
            <svg width="22" height="12" viewBox="0 0 22 12" aria-hidden="true">
              <defs>
                <pattern id={`${idPrefix}-lh`} patternUnits="userSpaceOnUse" width="4" height="4" patternTransform="rotate(45)">
                  <rect width="4" height="4" fill="var(--cds-bg-primary)" />
                  <line x1="0" y1="0" x2="0" y2="4" stroke="var(--cds-chart-categorical-1)" strokeWidth="1.6" />
                </pattern>
              </defs>
              <rect x="1" y="1" width="20" height="10" fill={`url(#${idPrefix}-lh)`} stroke="var(--cds-chart-categorical-1)" strokeWidth="1.2" />
            </svg>
            beyond a line: does not fit
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${VB_W} ${VB_H}`}
        role="img"
        aria-label={`Horizontal bar on a log axis from 0.001 to 100,000 GB: the KV cache is ${fmtGB(kvGB)} GB, ${fmtB(perToken)} bytes per token times ${group(T)} tokens times ${group(B)} sequences. Reference lines: ${lines.map((l) => `${l.label} at ${fmtGB(l.capGB)} GB`).join(', ')}${subtract ? ' (weights subtracted)' : ''}. ${verdict}`}
      >
        <defs>
          <pattern id={hatchId} patternUnits="userSpaceOnUse" width="6" height="6" patternTransform="rotate(45)">
            <rect width="6" height="6" fill="var(--cds-bg-primary)" />
            <line x1="0" y1="0" x2="0" y2="6" stroke="var(--cds-chart-categorical-1)" strokeWidth="2.2" />
          </pattern>
        </defs>

        {/* grid */}
        {tickList.map((e) => (
          <g key={e}>
            <line x1={toX(10 ** e)} y1={PAD.top} x2={toX(10 ** e)} y2={bottom} stroke="var(--cds-chart-grid)" strokeWidth="1" />
            <text x={toX(10 ** e)} y={bottom + 16} textAnchor={e === LO ? 'start' : e === HI ? 'end' : 'middle'} fontSize="11" fontFamily={mono} fill="var(--cds-text-secondary)">
              {e === 4 ? '' : e < 0 ? String(10 ** e) : group(10 ** e)}
            </text>
          </g>
        ))}
        <rect x={PAD.left} y={PAD.top} width={PLOT_W} height={PLOT_H} fill="none" stroke="var(--cds-chart-axis)" strokeWidth="1" />
        <text x={PAD.left + PLOT_W / 2} y={VB_H - 10} textAnchor="middle" fontSize="12" fontFamily={mono} fill="var(--cds-text-primary)">
          KV cache, GB (10^9 bytes), log scale
        </text>

        {/* the bar */}
        {!tiny && solidEnd > PAD.left && (
          <rect x={PAD.left} y={barY} width={solidEnd - PAD.left} height={barH} fill="var(--cds-chart-categorical-2)" stroke="var(--cds-chart-categorical-1)" strokeWidth="1.3" />
        )}
        {!tiny && crossed && xEnd > solidEnd && (
          <rect x={solidEnd} y={barY} width={xEnd - solidEnd} height={barH} fill={`url(#${hatchId})`} stroke="var(--cds-chart-categorical-1)" strokeWidth="1.3" />
        )}
        {tiny && <rect x={PAD.left} y={barY} width="3" height={barH} fill="var(--cds-chart-categorical-2)" stroke="var(--cds-chart-categorical-1)" strokeWidth="1.3" />}
        {overflow && (
          <text x={VB_W - PAD.right - 4} y={barY + barH + 14} textAnchor="end" fontSize="11" fontFamily={mono} fill="var(--cds-text-primary)">
            cut off at 100,000 GB →
          </text>
        )}
        <text
          x={labelRight ? xEnd - 8 : xEnd + 8}
          y={barY + barH / 2 + 4}
          textAnchor={labelRight ? 'end' : 'start'}
          fontSize="12"
          fontFamily={mono}
          fontWeight="600"
          fill="var(--cds-text-primary)"
          {...halo}
        >
          {tiny ? `< 0.001 GB (${fmtGB(kvGB)})` : `${fmtGB(kvGB)} GB`}
        </text>

        {/* the three GPU lines */}
        {lines.map((l, i) => {
          const x = toX(l.capGB);
          const atEdge = l.capGB <= 10 ** LO;
          const rowY = 14 + i * 14;
          const anchorEnd = x > PAD.left + PLOT_W * 0.7;
          return (
            <g key={l.id}>
              <line x1={x} y1={rowY - 6} x2={x} y2={bottom} stroke="var(--cds-chart-categorical-1)" strokeWidth={lineStyle[i % 3].w} strokeDasharray={lineStyle[i % 3].dash} />
              <text x={x + (anchorEnd ? -5 : 5)} y={rowY} textAnchor={anchorEnd ? 'end' : 'start'} fontSize="11.5" fontWeight="600" fill="var(--cds-text-primary)" {...halo}>
                {labelFor(l)}
                {atEdge ? ': weights alone exceed it' : ` ${fmtGB(l.capGB)} GB`}
              </text>
            </g>
          );
        })}
      </svg>

      <div className="explorer-controls">
        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={idPreset}>Model preset</label>
            <span className="explorer-metric">{preset ? (preset.runHere ? 'config copied from the named file' : 'published config, not run here') : 'custom shape'}</span>
          </div>
          <select id={idPreset} className="explorer-select" value={presetId} onChange={(e) => setPreset(e.target.value)}>
            {presets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
            <option value="custom">custom (type the numbers)</option>
          </select>
        </div>

        {!preset && (
          <div className="explorer-control">
            <div className="explorer-control-head">
              <span>Custom shape</span>
            </div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.6rem' }}>
              {[
                ['layers', 'Layers', 1],
                ['qHeads', 'Query heads', 1],
                ['kvHeads', 'Key-value heads', 1],
                ['headDim', 'Head size', 1],
                ['billions', 'Parameters (billions)', 0],
              ].map(([key, label, min]) => (
                <label key={key} style={{ display: 'flex', flexDirection: 'column', fontSize: '0.78rem', gap: '2px' }}>
                  {label}
                  <input
                    type="number"
                    min={min}
                    step={key === 'billions' ? 0.1 : 1}
                    value={custom[key]}
                    style={{ width: '7rem' }}
                    onChange={(e) => setCustomField(key, e.target.value, min)}
                  />
                </label>
              ))}
            </div>
          </div>
        )}

        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={idT}>Context length T (tokens per sequence)</label>
            <output htmlFor={idT}>{group(T)} tokens</output>
          </div>
          <input
            id={idT}
            type="range"
            min={tLo}
            max={tHi}
            step={0.05}
            value={clamp(Math.log2(T), tLo, tHi)}
            aria-valuetext={`${group(T)} tokens`}
            onChange={(e) => setT(Math.max(1, Math.round(2 ** Number(e.target.value))))}
          />
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', marginTop: '0.4rem' }}>
            {quickTokens.map((q) => (
              <button key={q} type="button" className="explorer-reset" aria-pressed={T === q} onClick={() => setT(q)}>
                {group(q)}
              </button>
            ))}
          </div>
        </div>

        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={idB}>Batch B (sequences at once)</label>
            <output htmlFor={idB}>{B}</output>
          </div>
          <input
            id={idB}
            type="range"
            min={batchRange[0]}
            max={batchRange[1]}
            step={1}
            value={B}
            aria-valuetext={`${B} sequences`}
            onChange={(e) => setB(Number(e.target.value))}
          />
        </div>

        <fieldset className="explorer-control" style={{ border: 'none', padding: 0, margin: 0 }}>
          <legend className="explorer-control-head" style={{ padding: 0 }}>
            Bytes per number in the cache (b)
          </legend>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem 1rem' }}>
            {byteOptions.map((o) => (
              <label key={o.value} style={{ fontSize: '0.8rem', display: 'inline-flex', alignItems: 'center', gap: '0.3rem' }}>
                <input type="radio" name={groupName} value={o.value} checked={bytes === o.value} onChange={() => setBytes(o.value)} />
                {o.label}
              </label>
            ))}
          </div>
          <p style={noteStyle}>Bytes per number only; quality is not modelled. The weights stay 16-bit.</p>
        </fieldset>

        <div className="explorer-control">
          <label htmlFor={idSub} style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem', fontSize: '0.85rem' }}>
            <input id={idSub} type="checkbox" checked={subtract} onChange={(e) => setSubtract(e.target.checked)} />
            Subtract the weights ({gibStr(weights)}) from each GPU line
          </label>
        </div>
      </div>

      <div className="explorer-inspector">
        <div className="explorer-inspector-head">
          <span style={{ fontFamily: mono, fontSize: '0.75rem', color: 'var(--cds-text-secondary)' }}>Readout</span>
          <button type="button" className="explorer-reset" onClick={reset}>
            Reset
          </button>
        </div>

        <div className="explorer-math" aria-live="polite">
          <div>
            <strong>{fmtB(perToken)} bytes per token.</strong> {group(T)} tokens × {group(B)} {B === 1 ? 'sequence' : 'sequences'} = <strong>{fmtGB(kvGB)} GB</strong> ({gibStr(kvBytes)}).{' '}
            {ratio > 1 ? (
              <>
                Without grouped-query attention: {ratio % 1 === 0 ? ratio : ratio.toFixed(1)} × more ({fmtB(perTokenMha)} bytes per token).
              </>
            ) : (
              <>This shape has no grouping: every query head keeps its own key and value.</>
            )}
          </div>
          <div style={{ color: 'var(--cds-text-secondary)' }}>
            {verdict}
            {subtract ? ' (weights subtracted from each line)' : ' (the cache alone against each line)'}
          </div>
          <div>
            Largest batch on the {twelve ? twelve.label : '12 GB'} line, after the weights:{' '}
            <strong>{twelve && twelve.weightsFit ? twelve.maxBatch : 'the weights alone do not fit'}</strong>.
          </div>
        </div>

        <p style={{ ...noteStyle, fontFamily: mono }}>
          KV bytes = 2 × {m.layers} × {m.kvHeads} × {m.headDim} × {fmtBytesNum(bytes)} × {group(T)} × {group(B)} = {fmtB(kvBytes)} B
        </p>
        <p style={{ ...noteStyle, fontFamily: mono, marginTop: '0.25rem' }}>
          2 × L × H_kv × d_head × b × T × B; weights = {group(m.parameters)} × {weightBytesPerParameter} = {fmtB(weights)} B
        </p>

        <table style={{ marginTop: '0.75rem', borderCollapse: 'collapse', fontSize: '0.78rem', width: '100%' }}>
          <caption style={{ textAlign: 'left', color: 'var(--cds-text-secondary)', paddingBottom: '0.25rem' }}>
            Largest batch at {group(T)} tokens, after the weights: floor((memory − weights) / (per-token bytes × T))
          </caption>
          <thead>
            <tr>
              <th scope="col" style={{ ...cellL, fontWeight: 600 }}>GPU</th>
              <th scope="col" style={{ ...cellR, fontFamily: 'inherit', fontWeight: 600 }}>Memory after weights</th>
              <th scope="col" style={{ ...cellR, fontFamily: 'inherit', fontWeight: 600 }}>Largest B</th>
            </tr>
          </thead>
          <tbody>
            {lines.map((l) => (
              <tr key={l.id}>
                <td style={cellL}>{l.label}</td>
                <td style={cellR}>{l.weightsFit ? `${fmtGB(l.afterGB)} GB` : 'weights do not fit'}</td>
                <td style={cellR}>{l.weightsFit ? l.maxBatch : 0}</td>
              </tr>
            ))}
          </tbody>
        </table>

        <ul style={{ ...noteStyle, paddingLeft: '1.1rem' }}>
          {lines.map((l, i) => (
            <li key={l.id}>
              <span style={{ fontFamily: mono }}>{['solid', 'dashed', 'dotted'][i % 3]} line</span>: {l.label} ({l.note})
            </li>
          ))}
        </ul>

        <p style={noteStyle}>
          {preset ? (
            <>
              <strong style={{ color: 'var(--cds-text-primary)' }}>{preset.label}</strong>: {preset.layers} layers, {preset.qHeads} query / {preset.kvHeads} key-value heads, head size {preset.headDim},{' '}
              {group(preset.parameters)} parameters. Source: {preset.source}.
            </>
          ) : (
            <>Custom shape: the numbers come from the fields above, not from a published configuration.</>
          )}
        </p>
        {lab && (
          <p style={noteStyle}>
            Caption: the explorer counts the 12 GB line in full and adds nothing for the driver. The lab found that the driver and context take {(lab.driverBytes / 1073741824).toFixed(2)} GiB on the RTX 3060, so it predicted{' '}
            {lab.predictedSequences} sequences of {group(lab.tokensPerSequence)} tokens and measured {lab.largestFit} fitting and {lab.firstFail} failing.
          </p>
        )}
      </div>
    </div>
  );
}
