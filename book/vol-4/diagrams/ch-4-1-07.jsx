// The measured roofline of the RTX 3060. Every point, roof and ridge comes from ch-4-1-07.props.json
// (data/make-props.py, from data/lab-4-1-roofline/roofline-points.csv, specs.csv, matmul.csv, bandwidth.csv).
import { C, mono, grp, logScale, Marker } from './kit.jsx';

export default function Ch4107Roofline({
  points = [],
  specPeakGFlops,
  specBandwidthGBs,
  specRidge,
  bandwidthGBs,
  bestFp32GFlops,
  bestFp16GFlops,
  ridgeMeasuredFp32,
  ridgeMeasuredFp16,
}) {
  const { edge, grid, accent, cat2, cat3, ink, quiet, bg } = C;

  const W = 760;
  const H = 612;
  const pad = { top: 56, right: 172, bottom: 84, left: 70 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;
  const xMin = 0.05;
  const xMax = 3000;
  const yMin = 10;
  const yMax = 40000;
  const X = logScale(xMin, xMax, pad.left, pad.left + plotW);
  const Y = logScale(yMin, yMax, pad.top + plotH, pad.top);
  const right = pad.left + plotW;
  const bottom = pad.top + plotH;
  const halo = { stroke: bg, strokeWidth: 3.5, paintOrder: 'stroke' };

  const ridgeSpec = specPeakGFlops / specBandwidthGBs;
  const ridge16 = bestFp16GFlops / bandwidthGBs;
  const ridge32 = bestFp32GFlops / bandwidthGBs;

  // ---- points by group ----
  const num = (label, re) => Number(label.match(re)[1]);
  const mm32 = points.filter((p) => p.group === 'matmul' && p.dtype === 'float32').map((p) => ({ ...p, n: num(p.label, /n=(\d+)/) }));
  const mm16 = points.filter((p) => p.group === 'matmul' && p.dtype === 'float16').map((p) => ({ ...p, n: num(p.label, /n=(\d+)/) }));
  const wb = points.filter((p) => p.group === 'weights_times_batch' && p.dtype === 'float16').map((p) => ({ ...p, b: num(p.label, /b=(\d+)/) }));
  const add = points.find((p) => p.group === 'elementwise');
  const gelu = points.filter((p) => p.label.startsWith('chain_mul_add_gelu'));
  const geluUn = gelu.find((p) => p.label.includes('unfused'));
  const geluFu = gelu.find((p) => p.label.includes('fused (torch.compile)'));
  const sm5 = points.find((p) => p.label.includes('5 separate ops'));
  const smC = points.find((p) => p.label.includes('5 ops, torch.compile'));
  const pct = (p) => `${Math.round(p.pctOfRoof)} %`;

  const px = (p) => X(p.intensity);
  const py = (p) => Y(p.gflops);
  const at = (arr, key, v) => arr.find((p) => p[key] === v);

  // ---- roofs ----
  const specPath = `M${X(xMin)} ${Y(specBandwidthGBs * xMin)}L${X(ridgeSpec)} ${Y(specPeakGFlops)}H${right}`;
  const measPath = `M${X(xMin)} ${Y(bandwidthGBs * xMin)}L${X(ridge16)} ${Y(bestFp16GFlops)}H${right}`;
  const fp32Line = `M${X(ridge32)} ${Y(bestFp32GFlops)}H${right}`;

  // ---- right margin labels, fanned out so they never overlap ----
  const entries = [
    { y: Y(bestFp16GFlops), lines: ['measured ceiling,', 'not a spec (best', 'float16, n = 8192: ' + pct(at(mm16, 'n', 8192)) + ')'], bold: true },
    { y: Y(specPeakGFlops), lines: ['spec fp32 peak', `${grp(specPeakGFlops, 1)} (dashed)`] },
    { y: Y(bestFp32GFlops), lines: ['best float32 matmul', `${grp(bestFp32GFlops, 1)} (thin line)`] },
  ];
  let prevBottom = -1e9;
  entries.forEach((e) => {
    const h = e.lines.length * 14;
    const top = Math.max(e.y - h / 2, prevBottom + 8);
    e.top = top;
    prevBottom = top + h;
  });

  const legend = [
    { shape: 'circle', filled: true, stroke: accent, text: 'matmul float32' },
    { shape: 'circle', filled: false, stroke: accent, text: 'matmul float16' },
    { shape: 'triangle', filled: true, stroke: cat2, text: 'weights × batch, float16' },
    { shape: 'square', filled: true, stroke: accent, text: 'vector add, 2^28 floats' },
    { shape: 'diamond', filled: true, stroke: accent, text: 'gelu chain: unfused, fused' },
    { shape: 'diamond', filled: false, stroke: accent, text: 'softmax: 5 ops, compiled' },
  ];
  const lx = pad.left + 8;
  const ly = pad.top + 8;

  const yTicks = [10, 100, 1000, 10000, 40000];
  const xTicks = [0.1, 1, 10, 100, 1000];
  const ridgeTicks = [
    { v: ridgeMeasuredFp32, h: 14, side: 'left', text: `${ridgeMeasuredFp32} fp32 measured` },
    { v: specRidge, h: 36, side: 'left', text: `${specRidge} fp32 spec` },
    { v: ridgeMeasuredFp16, h: 14, side: 'right', text: `${ridgeMeasuredFp16} fp16 measured` },
  ];

  const labelPt = (x, y, text, anchor = 'start', dx = 0, dy = 0) => (
    <text x={x + dx} y={y + dy} textAnchor={anchor} fontSize="11.5" fontFamily={mono} fill={ink} {...halo}>
      {text}
    </text>
  );

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`The measured roofline of the RTX 3060 on log-log axes, intensity from 0.05 to 3000 FLOP per byte and achieved GFLOP per second from 10 to 40,000. Dashed spec roof: ${specBandwidthGBs} GB per second up to ${grp(specPeakGFlops, 1)} GFLOP/s, ridge ${specRidge}. Solid measured roof: ${bandwidthGBs} GB per second up to ${grp(bestFp16GFlops, 1)} GFLOP/s, the best float16 matmul. Vector add reaches ${pct(add)} of its roof, the fused elementwise chain ${pct(geluFu)}, float32 matmul at n = 4096 ${pct(at(mm32, 'n', 4096))} of the spec peak, float16 at n = 8192 ${pct(at(mm16, 'n', 8192))}. Fusion moves the chain right along the memory roof`}
      fontSize="13"
    >
      <defs>
        <marker id="rl-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={ink} />
        </marker>
      </defs>

      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        The measured roofline of the RTX 3060
      </text>

      {/* grid */}
      {yTicks.map((v) => (
        <g key={v}>
          <line x1={pad.left} y1={Y(v)} x2={right} y2={Y(v)} stroke={grid} strokeWidth="1" />
          <text x={pad.left - 9} y={Y(v) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {grp(v)}
          </text>
        </g>
      ))}
      {xTicks.map((v) => (
        <g key={v}>
          <line x1={X(v)} y1={pad.top} x2={X(v)} y2={bottom} stroke={grid} strokeWidth="1" />
          <text x={X(v)} y={bottom + 18} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {grp(v, v < 1 ? 1 : 0)}
          </text>
        </g>
      ))}
      <rect x={pad.left} y={pad.top} width={plotW} height={plotH} fill="none" stroke={edge} strokeWidth="1.15" />
      <text x={pad.left + plotW / 2} y={bottom + 58} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
        arithmetic intensity, FLOP per byte (log scale)
      </text>
      <text x="16" y={pad.top + plotH / 2} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink} transform={`rotate(-90 16 ${pad.top + plotH / 2})`}>
        achieved GFLOP/s (log scale)
      </text>

      {/* ridge ticks on the x axis */}
      {ridgeTicks.map((t) => (
        <g key={t.text}>
          <line x1={X(t.v)} y1={bottom} x2={X(t.v)} y2={bottom - t.h} stroke={ink} strokeWidth="1.6" />
          <text
            x={X(t.v) + (t.side === 'left' ? -4 : 4)}
            y={bottom - t.h + 4}
            textAnchor={t.side === 'left' ? 'end' : 'start'}
            fontSize="11"
            fontFamily={mono}
            fill={ink}
          >
            {t.text}
          </text>
        </g>
      ))}

      {/* roofs */}
      <path d={specPath} fill="none" stroke={cat3} strokeWidth="2" strokeDasharray="7 4" />
      <path d={measPath} fill="none" stroke={ink} strokeWidth="2.4" />
      <path d={fp32Line} fill="none" stroke={ink} strokeWidth="1" />

      {/* right margin roof labels */}
      {entries.map((e) => (
        <g key={e.lines[0]}>
          <line x1={right + 3} y1={e.y} x2={right + 12} y2={e.top + (e.lines.length * 14) / 2 - 3} stroke={edge} strokeWidth="1" />
          {e.lines.map((t, i) => (
            <text key={t} x={right + 16} y={e.top + 11 + i * 14} fontSize="11.5" fontWeight={e.bold && i === 0 ? '600' : '400'} fill={ink}>
              {t}
            </text>
          ))}
        </g>
      ))}

      {/* fusion arrows */}
      <path
        d={`M${px(geluUn) - 8} ${py(geluUn) - 8}L${px(geluFu) - 9} ${py(geluFu) - 7}`}
        stroke={ink}
        strokeWidth="1.8"
        fill="none"
        markerEnd="url(#rl-arrow)"
      />

      {/* points */}
      {mm32.map((p) => <Marker key={`a${p.n}`} shape="circle" filled cx={px(p)} cy={py(p)} r={3.8} stroke={accent} sw={1.4} />)}
      {mm16.map((p) => <Marker key={`b${p.n}`} shape="circle" filled={false} cx={px(p)} cy={py(p)} r={3.8} stroke={accent} sw={1.5} />)}
      {wb.map((p) => <Marker key={`c${p.b}`} shape="triangle" filled cx={px(p)} cy={py(p)} r={3.8} stroke={cat2} sw={1.3} />)}
      <Marker shape="square" filled cx={px(add)} cy={py(add)} r={3.9} stroke={accent} sw={1.4} />
      <Marker shape="diamond" filled cx={px(geluUn)} cy={py(geluUn)} r={3.8} stroke={accent} sw={1.4} />
      <Marker shape="diamond" filled cx={px(geluFu)} cy={py(geluFu)} r={3.8} stroke={accent} sw={1.4} />
      <Marker shape="diamond" filled={false} cx={px(sm5)} cy={py(sm5)} r={3.8} stroke={accent} sw={1.5} />
      <Marker shape="diamond" filled={false} cx={px(smC)} cy={py(smC)} r={3.8} stroke={accent} sw={1.5} />

      {/* direct labels */}
      {labelPt(px(add), py(add), `vector add: ${pct(add)} of roof`, 'start', 12, 5)}
      {labelPt(px(geluFu), py(geluFu), `fused chain: ${pct(geluFu)}`, 'start', 14, 36)}
      <text x={px(geluUn) - 14} y={py(geluUn) - 22} textAnchor="end" fontSize="11" fill={ink} {...halo}>
        fusion moves right
      </text>
      <text x={px(geluUn) - 14} y={py(geluUn) - 9} textAnchor="end" fontSize="11" fill={ink} {...halo}>
        along the roof
      </text>
      {[1, 64].map((b) => {
        const p = at(wb, 'b', b);
        return (
          <g key={`bl${b}`}>
            {b === 1 ? labelPt(px(p), py(p), 'b=1', 'start', 10, 6) : labelPt(px(p), py(p), `b=${b}`, 'end', -8, -6)}
          </g>
        );
      })}
      {(() => {
        const p = at(wb, 'b', 512);
        return (
          <g>
            <line x1={px(p)} y1={py(p) - 6} x2={px(p)} y2={Y(bestFp16GFlops) - 4} stroke={ink} strokeWidth="1" />
            <text x={px(p)} y={Y(bestFp16GFlops) - 8} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink} {...halo}>
              b=512
            </text>
          </g>
        );
      })()}
      {[64, 256, 8192].map((n) => {
        const p = at(mm32, 'n', n);
        const where = n === 64 ? ['start', 8, 14] : n === 256 ? ['end', -8, 14] : ['middle', 0, 18];
        return <g key={`nl${n}`}>{labelPt(px(p), py(p), `n=${n}`, where[0], where[1], where[2])}</g>;
      })}
      {(() => {
        const p = at(mm32, 'n', 4096);
        const ty = Y(1500);
        return (
          <g>
            <path d={`M${px(p)} ${py(p) + 7}V${ty - 14}`} stroke={ink} strokeWidth="1" fill="none" strokeDasharray="2 2" />
            <text x={px(p) + 6} y={ty} textAnchor="end" fontSize="11.5" fill={ink} {...halo}>
              n=4096: {pct(p)} of spec peak
            </text>
          </g>
        );
      })()}

      {/* legend */}
      <rect x={lx - 4} y={ly - 4} width="214" height={legend.length * 16 + 2 * 16 + 8} rx="4" fill={bg} stroke={grid} strokeWidth="1" />
      {legend.map((l, i) => (
        <g key={l.text}>
          <Marker shape={l.shape} filled={l.filled} cx={lx + 8} cy={ly + 8 + i * 16} r={3.6} stroke={l.stroke} sw={1.4} />
          <text x={lx + 24} y={ly + 12 + i * 16} fontSize="11.5" fill={ink}>
            {l.text}
          </text>
        </g>
      ))}
      <line x1={lx} y1={ly + 8 + 6 * 16} x2={lx + 16} y2={ly + 8 + 6 * 16} stroke={cat3} strokeWidth="2" strokeDasharray="5 3" />
      <text x={lx + 24} y={ly + 12 + 6 * 16} fontSize="11.5" fill={ink}>
        spec roof: {specBandwidthGBs} GB/s
      </text>
      <line x1={lx} y1={ly + 8 + 7 * 16} x2={lx + 16} y2={ly + 8 + 7 * 16} stroke={ink} strokeWidth="2.4" />
      <text x={lx + 24} y={ly + 12 + 7 * 16} fontSize="11.5" fill={ink}>
        measured roof: {bandwidthGBs} GB/s
      </text>

      <text x="20" y={H - 10} fontSize="11.5" fill={quiet}>
        RTX 3060, Lab 4.1. Percentages: achieved / roof. Intensities of matmul are the best case (each matrix crosses the bus once).
      </text>
    </svg>
  );
}
