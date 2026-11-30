// Measured training speed by device (log axis). Rows, values and the FLOP count come from
// ch-3-3-06.props.json (data/make-props.py, from tokens-per-second.csv and tokens-per-second-cuda.csv);
// none is typed here.
import { C, grp, logScale } from './kit.jsx';

export default function Ch3306TokensPerSecond({ rows = [], flopsPerToken = 0 }) {
  const title = `Measured training speed in tokens per second on a log axis, by device, fastest first: ${rows.map((r) => `${r.label} ${grp(r.tokensPerS)}`).join('; ')}.`;
  if (!rows.length) return null;
  const lo = 5000, hi = 500000;
  const x0 = 290, x1 = 575;
  const X = logScale(lo, hi, x0, x1);
  const top = 92, rowH = 40, barH = 22;
  const axisY = top + rows.length * rowH;
  const ticks = [5000, 10000, 20000, 50000, 100000, 200000, 500000];
  const labelled = new Set([5000, 10000, 50000, 100000, 500000]);
  // tone per device group; the first bar (the one that trained the reference run) gets the accent
  const tone = { 'RTX 3060 GPU': C.cat2, 'Apple M1 GPU': C.cat3, CPU: C.cat4 };
  const fill = (r, i) => (i === 0 ? C.accent : tone[r.group]);
  const legend = [
    { c: C.accent, t: 'trained the reference run' },
    { c: C.cat2, t: 'RTX 3060' },
    { c: C.cat3, t: 'Apple M1 GPU' },
    { c: C.cat4, t: 'CPU' },
  ];
  let lx = 15;

  return (
    <svg viewBox="0 0 760 458" role="img" aria-label={title} fontSize="12">
      <title>{title}</title>

      <text x="15" y="24" fontSize="15" fontWeight="600" fill={C.ink}>Training speed on each device: tokens per second</text>
      {legend.map((l) => {
        const x = lx;
        lx += 36 + l.t.length * 6.6;
        return (
          <g key={l.t}>
            <rect x={x} y="40" width="16" height="12" fill={l.c} stroke={C.edge} strokeWidth="0.8" />
            <text x={x + 22} y="50.5" fontSize="12" fill={C.ink}>{l.t}</text>
          </g>
        );
      })}

      {ticks.map((v) => (
        <g key={v}>
          <line x1={X(v)} y1={top - 8} x2={X(v)} y2={axisY} stroke={C.grid} strokeWidth="1" />
          {labelled.has(v) && (
            <text x={X(v)} y={axisY + 17} textAnchor="middle" fontSize="11.5" fill={C.quiet}>{grp(v)}</text>
          )}
        </g>
      ))}
      <line x1={x0} y1={top - 8} x2={x0} y2={axisY} stroke={C.edge} strokeWidth="1.2" />
      <line x1={x0} y1={axisY} x2={x1} y2={axisY} stroke={C.edge} strokeWidth="1.2" />
      <text x={(x0 + x1) / 2} y={axisY + 38} textAnchor="middle" fontSize="12.5" fill={C.ink}>tokens per second (log scale)</text>

      {rows.map((r, i) => {
        const cy = top + i * rowH + rowH / 2;
        const xe = X(r.tokensPerS);
        return (
          <g key={r.label}>
            <text x={x0 - 10} y={cy + 4} textAnchor="end" fontSize="12" fontWeight={i === 0 ? 700 : 400} fill={C.ink}>{r.label}</text>
            <rect x={x0} y={cy - barH / 2} width={xe - x0} height={barH} fill={fill(r, i)} stroke={C.edge} strokeWidth="0.8" />
            <text x={xe + 8} y={cy + 4} fontSize="12.5" fill={C.ink}>
              <tspan fontWeight="700">{grp(r.tokensPerS)}</tspan>
              <tspan dx="8" fontSize="12" fill={C.quiet}>{`${grp(r.gflops)} GFLOP/s`}</tspan>
            </text>
          </g>
        );
      })}

      <text x="15" y={axisY + 62} fontSize="11.5" fill={C.quiet}>GFLOP/s is an estimate: 6 × matmul weights + 12 · L · d · T operations per token</text>
      <text x="15" y={axisY + 77} fontSize="11.5" fill={C.quiet}>{`= ${grp(flopsPerToken)}; the Mac was running other jobs (load column in the CSV)`}</text>
    </svg>
  );
}
