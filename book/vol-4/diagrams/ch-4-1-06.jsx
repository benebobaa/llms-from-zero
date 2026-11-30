// Worked intensities against the ridge. FLOP and byte counts per element are the chapter's table
// (conventions, not measurements); the ridge and matmul sizes come from ch-4-1-06.props.json.
import { C, mono, grp, logScale, Marker } from './kit.jsx';

export default function Ch4106WorkedIntensities({ ridge, peakGFlops, bandwidthGBs, matmulSizes = [] }) {
  const { edge, grid, accent, ink, quiet, bg, tint } = C;

  const axL = 222;
  const axR = 740;
  const X = logScale(0.05, 2000, axL, axR);
  const top = 70;
  const axisY = 432;

  // [label, flop, bytes, marker, filled]
  const rows = [
    { name: 'vector add', flop: 1, bytes: 12, shape: 'circle', filled: true },
    { name: 'scale (y = 2x)', flop: 1, bytes: 8, shape: 'circle', filled: true },
    { name: 'gelu chain, 3 kernels', flop: 10, bytes: 24, shape: 'circle', filled: true },
    { name: 'gelu chain, fused', flop: 10, bytes: 8, shape: 'diamond', filled: true },
    { name: 'softmax, 5 ops', flop: 5, bytes: 32, shape: 'circle', filled: true },
    { name: 'softmax, fused', flop: 5, bytes: 8, shape: 'diamond', filled: true },
    { name: 'any elementwise op, upper bound', flop: 30, bytes: 8, shape: 'diamond', filled: false },
  ];
  const rowY = (i) => 100 + i * 34;
  const mmY = 360;
  const fmtI = (v) => (v < 1 ? v.toFixed(3) : v < 10 ? v.toFixed(2) : v.toFixed(1));

  const mm = matmulSizes.map((n) => ({ n, I: n / 6 }));
  const above = [true, false, true, false, true];
  const anchor = ['middle', 'end', 'start', 'middle', 'middle'];

  return (
    <svg
      viewBox="0 0 760 520"
      role="img"
      aria-label={`Worked arithmetic intensities in FLOP per byte on a log axis from 0.05 to 2000, against the ridge at ${ridge} (${grp(peakGFlops)} over ${bandwidthGBs}). Vector add 0.083, scale 0.125, GELU chain 0.417 unfused and 1.25 fused, softmax 0.156 in five operations and 0.625 fused, and an upper bound of 3.75 for any elementwise operation all sit far left of the ridge in the memory-bound band. Only matrix multiply moves right as n grows: n over 6, crossing the ridge near n of 212`}
      fontSize="13"
    >
      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        Elementwise operations sit far left of the ridge
      </text>

      {/* bands */}
      <rect x={axL} y={top} width={X(ridge) - axL} height={axisY - top} fill={tint} />
      <rect x={X(ridge)} y={top} width={axR - X(ridge)} height={axisY - top} fill={bg} />
      <text x={axL + 8} y={top + 14} fontSize="11.5" fontWeight="600" fill={ink}>
        memory-bound
      </text>
      <text x={axR - 8} y={top + 14} textAnchor="end" fontSize="11.5" fontWeight="600" fill={ink}>
        compute-bound
      </text>
      <rect x={axL} y={top} width={axR - axL} height={axisY - top} fill="none" stroke={edge} strokeWidth="1.15" />

      {/* decade grid + ticks */}
      {[0.1, 1, 10, 100, 1000].map((v) => (
        <g key={v}>
          <line x1={X(v)} y1={top} x2={X(v)} y2={axisY} stroke={grid} strokeWidth="1" />
          <text x={X(v)} y={axisY + 18} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {v}
          </text>
        </g>
      ))}
      <text x={(axL + axR) / 2} y={axisY + 40} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
        arithmetic intensity, FLOP per byte (log scale)
      </text>

      {/* ridge */}
      <line x1={X(ridge)} y1={top - 8} x2={X(ridge)} y2={axisY} stroke={ink} strokeWidth="1.5" strokeDasharray="6 4" />
      <text x={X(ridge)} y={top - 14} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        ridge {ridge} ({grp(Math.floor(peakGFlops))} / {bandwidthGBs})
      </text>

      {/* elementwise rows */}
      {rows.map((r, i) => {
        const v = r.flop / r.bytes;
        const y = rowY(i);
        return (
          <g key={r.name}>
            <text x="20" y={y + 4} fontSize="12" fill={ink}>
              {r.name}
            </text>
            <line x1="20" y1={y + 11} x2={axL - 8} y2={y + 11} stroke={grid} strokeWidth="1" />
            <Marker shape={r.shape} filled={r.filled} cx={X(v)} cy={y} r={4.6} stroke={accent} sw={1.6} />
            <text x={X(v) + 12} y={y + 4} fontSize="11.5" fontFamily={mono} fill={ink}>
              {fmtI(v)} ({r.flop} / {r.bytes})
            </text>
          </g>
        );
      })}

      {/* matmul row */}
      <text x="20" y={mmY + 4} fontSize="12" fontWeight="600" fill={ink}>
        matmul float32, n × n
      </text>
      <text x="20" y={mmY + 22} fontSize="11.5" fill={quiet}>
        intensity = n / 6
      </text>
      <path d={mm.map((p, i) => `${i === 0 ? 'M' : 'L'}${X(p.I).toFixed(1)} ${mmY}`).join(' ')} stroke={accent} strokeWidth="2" fill="none" />
      {mm.map((p, i) => (
        <g key={p.n}>
          <Marker shape="square" filled cx={X(p.I)} cy={mmY} r={4.4} stroke={accent} sw={1.5} />
          <text
            x={X(p.I) + (anchor[i] === 'end' ? 6 : anchor[i] === 'start' ? -6 : 0)}
            y={above[i] ? mmY - 12 : mmY + 22}
            textAnchor={anchor[i]}
            fontSize="11.5"
            fontFamily={mono}
            fill={ink}
          >
            {p.n}: {fmtI(p.I)}
          </text>
        </g>
      ))}
      <text x={X(ridge) - 8} y={mmY + 60} textAnchor="end" fontSize="11.5" fill={quiet}>
        crosses the ridge at n = {Math.round(6 * ridge)}
      </text>

      {/* legend */}
      <g transform="translate(20, 400)">
        <Marker shape="circle" filled cx={5} cy={4} r={4} stroke={accent} />
        <text x="16" y="8" fontSize="11.5" fill={quiet}>
          unfused
        </text>
        <Marker shape="diamond" filled cx={86} cy={4} r={4} stroke={accent} />
        <text x="97" y="8" fontSize="11.5" fill={quiet}>
          fused
        </text>
        <Marker shape="diamond" filled={false} cx={150} cy={4} r={4} stroke={accent} />
        <text x="161" y="8" fontSize="11.5" fill={quiet}>
          bound
        </text>
      </g>

      <text x="20" y="488" fontSize="11.5" fill={quiet}>
        FLOP counts of gelu and softmax: each add, multiply, exp, erf, max counts 1 (a convention).
      </text>
      <text x="20" y="506" fontSize="11.5" fill={quiet}>
        Matmul assumes each matrix crosses the bus once (best case), so n / 6 is an upper bound.
      </text>
    </svg>
  );
}
