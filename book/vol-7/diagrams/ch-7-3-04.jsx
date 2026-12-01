// Ch 7.3, part 3: the bootstrap. Left: the 70 real results of Qwen2.5-1.5B-Instruct (16-bit) and three illustrative
// resamples. Right: the distribution of resampled accuracies. Numbers come from ch-7-3-04.props.json
// (data/make-props.py, from mc-per-item.csv and mc-accuracy.csv); the histogram shape is the exact binomial
// distribution of "draw n with replacement from a set with p right", computed here from n and p.
import { C, grp, pct1, ArrowDefs, halo } from './kit.jsx';

export default function Ch7304Bootstrap({ right = [], resamples = [], items, correct, accuracy, lo, hi, formulaHalf, draws }) {
  const { edge, grid, accent, cat4, ink, quiet, bg, tint, surface } = C;
  const n = items;
  const p = accuracy;

  // squares: two rows of 35
  const sq = 8;
  const pitch = 9.2;
  const squares = (flags, x0, y0, key) =>
    flags.map((ok, i) => (
      <rect
        key={`${key}-${i}`}
        x={x0 + (i % 35) * pitch}
        y={y0 + Math.floor(i / 35) * 10.5}
        width={sq}
        height={sq}
        fill={ok ? accent : bg}
        stroke={accent}
        strokeWidth="1"
      />
    ));
  const wrong = n - correct;

  // exact binomial pmf for k = 0..n
  const pmf = [];
  let logC = 0;
  for (let k = 0; k <= n; k += 1) {
    if (k > 0) logC += Math.log(n - k + 1) - Math.log(k);
    pmf.push(Math.exp(logC + k * Math.log(p) + (n - k) * Math.log(1 - p)));
  }
  const kMin = 60;
  const pmax = Math.max(...pmf);
  const x0 = 400;
  const x1 = 725;
  const ax = (a) => x0 + ((a - 85) / 15) * (x1 - x0);
  const base = 290;
  const barH = 150;
  const bw = ((x1 - x0) / 15) * (100 / n) - 1.5;
  const loP = lo * 100;
  const hiP = hi * 100;
  const estP = p * 100;

  const resCounts = resamples.map((r) => r.filter(Boolean).length);

  return (
    <svg
      viewBox="0 0 760 424"
      role="img"
      aria-label={`The bootstrap: redraw the sample from itself many times and the spread of the results is the error bar. Left: the ${n} results of Qwen2.5-1.5B-Instruct in 16 bits, ${correct} right and ${wrong} wrong; drawing ${n} with replacement gives resamples, three illustrative ones with ${resCounts.join(', ')} right. Right: the accuracies of ${grp(draws)} resamples form a histogram skewed to the left because the accuracy is near the ceiling; the 2.5th and 97.5th percentiles are ${pct1(lo)} percent and ${pct1(hi)} percent around the point estimate ${pct1(p)} percent, the 95 percent interval. The textbook formula gives plus or minus ${(formulaHalf * 100).toFixed(1)} points; the bootstrap gives minus ${((p - lo) * 100).toFixed(1)} and plus ${((hi - p) * 100).toFixed(1)} points, lopsided near the ceiling`}
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="24" fontSize="15" fontWeight="600" fill={ink}>
        Redraw the sample from itself; the spread of the results is the error bar
      </text>

      {/* left: the data */}
      <text x="20" y="50" fontSize="12.5" fontWeight="600" fill={ink}>{`the ${n} results (Qwen2.5-1.5B-Instruct, 16-bit)`}</text>
      {squares(right, 20, 60, 'o')}
      <rect x="20" y="88" width={sq} height={sq} fill={accent} stroke={accent} />
      <text x="34" y="96" fontSize="11.5" fill={ink}>{`right (${correct})`}</text>
      <rect x="110" y="88" width={sq} height={sq} fill={bg} stroke={accent} />
      <text x="124" y="96" fontSize="11.5" fill={ink}>{`wrong (${wrong})`}</text>

      <path d="M180 106V132" stroke={edge} strokeWidth="1.5" fill="none" markerEnd="url(#arrow)" />
      <text x="192" y="124" fontSize="12" fontWeight="600" fill={ink}>{`draw ${n} with replacement`}</text>

      <text x="20" y="152" fontSize="12.5" fontWeight="600" fill={ink}>illustrative resamples (three draws)</text>
      {resamples.map((r, i) => {
        const g = 162 + i * 52;
        return (
          <g key={i}>
            <text x="20" y={g + 10} fontSize="11.5" fill={ink}>{`resample ${i + 1}: ${resCounts[i]} of ${n} right`}</text>
            {squares(r, 20, g + 16, `r${i}`)}
          </g>
        );
      })}

      <path d="M352 236H392" stroke={edge} strokeWidth="1.5" fill="none" markerEnd="url(#arrow)" />

      {/* right: histogram */}
      <text x={x0} y="50" fontSize="12.5" fontWeight="600" fill={ink}>{`accuracy of ${grp(draws)} resamples`}</text>
      <text x={(ax(loP) + ax(hiP)) / 2} y="70" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        {`the 95 % interval [${pct1(lo)} %, ${pct1(hi)} %]`}
      </text>
      <line x1={ax(loP)} y1="77" x2={ax(hiP)} y2="77" stroke={ink} strokeWidth="1.6" />
      <line x1={ax(loP)} y1="72" x2={ax(loP)} y2="82" stroke={ink} strokeWidth="1.6" />
      <line x1={ax(hiP)} y1="72" x2={ax(hiP)} y2="82" stroke={ink} strokeWidth="1.6" />

      {[85, 90, 95, 100].map((t) => (
        <g key={t}>
          <line x1={ax(t)} y1="100" x2={ax(t)} y2={base} stroke={grid} strokeWidth="1" />
          <text x={ax(t)} y={base + 17} textAnchor="middle" fontSize="11.5" fill={quiet}>{`${t} %`}</text>
        </g>
      ))}
      {pmf.map((v, k) => {
        if (k < kMin) return null;
        const a = (k / n) * 100;
        const h = (v / pmax) * barH;
        const inside = a >= loP - 0.02 && a <= hiP + 0.02;
        return (
          <rect key={k} x={ax(a) - bw / 2} y={base - h} width={bw} height={h} fill={inside ? cat4 : bg} stroke={ink} strokeWidth="1.2" />
        );
      })}
      <line x1={x0} y1={base} x2={x1 + 16} y2={base} stroke={edge} strokeWidth="1.15" />

      <line x1={ax(loP)} y1="96" x2={ax(loP)} y2={base} stroke={ink} strokeWidth="1.6" strokeDasharray="5 3" />
      <line x1={ax(hiP)} y1="96" x2={ax(hiP)} y2={base} stroke={ink} strokeWidth="1.6" strokeDasharray="5 3" />
      <line x1={ax(estP)} y1="96" x2={ax(estP)} y2={base} stroke={accent} strokeWidth="2.2" />
      <text x={ax(loP)} y="108" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink} {...halo}>{`${pct1(lo)} %`}</text>
      <text x={ax(hiP)} y="108" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink} {...halo}>{`${pct1(hi)} %`}</text>
      <text x={ax(estP)} y="94" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink} {...halo}>{`point estimate ${pct1(p)} %`}</text>

      <text x={(x0 + x1) / 2} y={base + 38} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>accuracy of one resample</text>
      <text x="20" y={base + 56} fontSize="11.5" fill={quiet}>shape: exact distribution of a resampled accuracy (binomial), schematic of the draws;</text>
      <text x="20" y={base + 70} fontSize="11.5" fill={quiet}>shaded bars: inside the 95 % interval; dashed lines: 2.5th and 97.5th percentile</text>

      {/* bottom strip */}
      <rect x="20" y="374" width="720" height="40" rx="8" fill={surface} stroke={edge} strokeWidth="1.2" />
      <text x="32" y="391" fontSize="12" fill={ink}>
        {`formula 1.96 x sqrt(p (1 - p) / n) = +-${(formulaHalf * 100).toFixed(1)} points; bootstrap: -${((p - lo) * 100).toFixed(1)} / +${((hi - p) * 100).toFixed(1)} points`}
      </text>
      <text x="32" y="407" fontSize="12" fill={ink}>(lopsided near the ceiling: a symmetric formula cannot say so)</text>
    </svg>
  );
}
