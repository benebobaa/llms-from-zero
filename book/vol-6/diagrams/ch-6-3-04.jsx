// Ch 6.3, part 2: the outlier problem. Left: max|w| / std of all 196 linear matrices (weight-scan.csv). Right: the output
// error of int4 for two matrices (quant-error.csv). Numbers come from ch-6-3-04.props.json (data/make-props.py).
import { C, linScale, halo } from './kit.jsx';

export default function Ch6304OutlierProblem({ ratios = [], median, min, max, above30, typical, largest, schemes = [] }) {
  const { edge, grid, accent, cat2, cat3, ink, quiet, bg } = C;
  const W = 760;
  const H = 436;

  // left panel
  const lx0 = 56;
  const lx1 = 372;
  const top = 96;
  const bot = 336;
  const Y = linScale(0, 110, bot, top);
  const X = (i) => lx0 + 8 + (i / (ratios.length - 1)) * (lx1 - lx0 - 16);
  const ti = ratios.findIndex((v) => v === typical.ratio);
  const tIdx = ti + Math.floor(ratios.filter((v) => v === typical.ratio).length / 2);
  const f1 = (v) => Number(v).toFixed(1);

  // right panel
  const rx0 = 452;
  const rx1 = 744;
  const Y2 = linScale(0, 110, bot, top);
  const groupW = (rx1 - rx0) / schemes.length;
  const bw = 31;

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`The outlier problem. Left: max |w| divided by the standard deviation for each of the ${ratios.length} linear weight matrices of the serving model, sorted from ${f1(min)} to ${f1(max)}; the median is ${f1(median)} and ${above30} matrices are above 30. A typical matrix, ${typical.name}, has ${f1(typical.ratio)}; the largest, ${largest.name}, has ${f1(largest.ratio)} (largest weight ${largest.maxAbs}, standard deviation ${largest.std}). Right: the output error of int4 for those two matrices with ${schemes.join(', ')}: the typical matrix loses ${typical.errors.join(', ')} percent, the largest-ratio matrix ${largest.errors.join(', ')} percent. With one scale the step is bigger than almost every weight and ${Math.round(largest.errors[0])} percent of the output is lost`}
      fontSize="13"
    >
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        The biggest weight sets the step: one outlier ruins int4 with one scale
      </text>

      {/* left: strip chart */}
      <text x="20" y="54" fontSize="12.5" fontWeight="600" fill={ink}>max |w| / std, one dot per matrix</text>
      <text x="20" y="70" fontSize="11.5" fill={quiet}>{`${ratios.length} linear matrices, sorted by the ratio`}</text>
      {[0, 20, 40, 60, 80, 100].map((v) => (
        <g key={v}>
          <line x1={lx0} y1={Y(v)} x2={lx1} y2={Y(v)} stroke={grid} strokeWidth="1" />
          <text x={lx0 - 6} y={Y(v) + 4} textAnchor="end" fontSize="11.5" fill={quiet}>{v}</text>
        </g>
      ))}
      <line x1={lx0} y1={top} x2={lx0} y2={bot} stroke={edge} strokeWidth="1.15" />
      <line x1={lx0} y1={bot} x2={lx1} y2={bot} stroke={edge} strokeWidth="1.15" />
      {ratios.map((v, i) => (
        <circle key={i} cx={X(i)} cy={Y(v)} r="2.3" fill={cat3} stroke={ink} strokeWidth="0.5" />
      ))}
      {/* reference lines */}
      <line x1={lx0} y1={Y(median)} x2={lx1} y2={Y(median)} stroke={ink} strokeWidth="1.3" strokeDasharray="6 3" />
      <text x={lx1 - 4} y={Y(median) + 15} textAnchor="end" fontSize="11.5" fill={ink} {...halo}>{`median ${f1(median)}`}</text>
      <line x1={lx0} y1={Y(30)} x2={lx1} y2={Y(30)} stroke={ink} strokeWidth="1.3" strokeDasharray="2 3" />
      <text x={lx0 + 6} y={Y(30) - 6} fontSize="11.5" fill={ink} {...halo}>{`30: ${above30} matrices above`}</text>
      {/* highlighted dots */}
      <circle cx={X(tIdx)} cy={Y(typical.ratio)} r="5.4" fill={bg} stroke={ink} strokeWidth="1.8" />
      <circle cx={X(ratios.length - 1)} cy={Y(largest.ratio)} r="5.4" fill={accent} stroke={ink} strokeWidth="1.8" />
      <circle cx={X(0)} cy={Y(min)} r="4.4" fill={bg} stroke={ink} strokeWidth="1.4" />
      <text x={X(0) + 8} y={Y(min) - 9} fontSize="11.5" fill={ink} {...halo}>{`min ${f1(min)}`}</text>
      <line x1={X(tIdx)} y1={Y(typical.ratio) - 6} x2={X(tIdx)} y2={Y(55)} stroke={ink} strokeWidth="1" />
      <text x={X(tIdx)} y={Y(55) - 18} textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>typical:</text>
      <text x={X(tIdx)} y={Y(55) - 4} textAnchor="middle" fontSize="11.5" fill={ink}>{`${typical.name}, ${f1(typical.ratio)}`}</text>
      <text x={X(ratios.length - 1) - 10} y={Y(largest.ratio) - 1} textAnchor="end" fontSize="11.5" fontWeight="700" fill={ink}>{`largest: ${largest.name}, ${f1(largest.ratio)}`}</text>
      <text x={X(ratios.length - 1) - 10} y={Y(largest.ratio) + 14} textAnchor="end" fontSize="11.5" fill={ink}>{`(largest weight ${largest.maxAbs.toFixed(2)}, std ${largest.std.toFixed(3)})`}</text>
      <text x={(lx0 + lx1) / 2} y={bot + 22} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>matrices, smallest ratio first</text>

      {/* right: grouped bars */}
      <text x={rx0 - 40} y="54" fontSize="12.5" fontWeight="600" fill={ink}>output error of int4 (%)</text>
      <text x={rx0 - 40} y="70" fontSize="11.5" fill={quiet}>W x for 64 random vectors, symmetric int4</text>
      {[0, 25, 50, 75, 100].map((v) => (
        <g key={v}>
          <line x1={rx0} y1={Y2(v)} x2={rx1} y2={Y2(v)} stroke={grid} strokeWidth="1" />
          <text x={rx0 - 6} y={Y2(v) + 4} textAnchor="end" fontSize="11.5" fill={quiet}>{v}</text>
        </g>
      ))}
      <line x1={rx0} y1={top} x2={rx0} y2={bot} stroke={edge} strokeWidth="1.15" />
      <line x1={rx0} y1={bot} x2={rx1} y2={bot} stroke={edge} strokeWidth="1.15" />
      {schemes.map((sc, gi) => {
        const cx = rx0 + groupW * gi + groupW / 2;
        return (
          <g key={sc}>
            {[
              { v: typical.errors[gi], fill: cat3, dx: -bw - 1 },
              { v: largest.errors[gi], fill: accent, dx: 1 },
            ].map((b, k) => (
              <g key={k}>
                <rect x={cx + b.dx} y={Y2(b.v)} width={bw} height={bot - Y2(b.v)} fill={b.fill} stroke={ink} strokeWidth="1.2" />
                <text x={cx + b.dx + bw / 2} y={Y2(b.v) - 5} textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>{b.v.toFixed(2)}</text>
              </g>
            ))}
            <text x={cx} y={bot + 18} textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>{sc}</text>
          </g>
        );
      })}
      {/* bracket on the one-scale bars */}
      <path d={`M${rx0 + 6} ${Y2(largest.errors[0]) - 18} V${Y2(largest.errors[0]) - 24} H${rx0 + groupW - 6} V${Y2(largest.errors[0]) - 18}`} fill="none" stroke={ink} strokeWidth="1.3" />
      <text x={rx0 + groupW + 4} y={Y2(largest.errors[0]) - 28} fontSize="11.5" fill={ink}>step bigger than almost</text>
      <text x={rx0 + groupW + 4} y={Y2(largest.errors[0]) - 14} fontSize="11.5" fill={ink}>{`every weight: ${Math.round(largest.errors[0])} % of`}</text>
      <text x={rx0 + groupW + 4} y={Y2(largest.errors[0]) + 0} fontSize="11.5" fill={ink}>the output is lost</text>
      {/* legend */}
      <rect x={rx0 - 40} y={bot + 36} width="14" height="12" fill={cat3} stroke={ink} strokeWidth="1.1" />
      <text x={rx0 - 20} y={bot + 46} fontSize="11.5" fill={ink}>{`typical matrix (ratio ${f1(typical.ratio)})`}</text>
      <rect x={rx0 + 150} y={bot + 36} width="14" height="12" fill={accent} stroke={ink} strokeWidth="1.1" />
      <text x={rx0 + 170} y={bot + 46} fontSize="11.5" fill={ink}>{`largest ratio (${f1(largest.ratio)})`}</text>

      <text x="20" y={H - 30} fontSize="11.5" fill={quiet}>RTX 3060 machine for the file read; the error is arithmetic on the tensors, W x for 64 random Gaussian</text>
      <text x="20" y={H - 14} fontSize="11.5" fill={quiet}>vectors; symmetric int4; Lab 6.3</text>
    </svg>
  );
}
