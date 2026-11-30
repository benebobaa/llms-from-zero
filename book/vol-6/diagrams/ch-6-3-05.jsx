// Ch 6.3, part 3: perplexity of every scheme, log axis. Simulated rows (round every linear weight, keep running in 16
// bits) are dashed and light; measured rows (bitsandbytes) are solid and dark. Numbers come from ch-6-3-05.props.json
// (data/make-props.py, from scheme-perplexity.csv and formats.csv).
import { C, grp, logScale, HatchDef, halo } from './kit.jsx';

export default function Ch6305Perplexity({ simulated = [], measured = [], vocab, tokens, windows, window: win }) {
  const { edge, grid, cat2, ink, quiet, bg, tint } = C;
  const W = 760;
  const x0 = 168;
  const x1 = 712;
  const X = logScale(10, 1e7, x0, x1);
  const rowH = 27;
  const top1 = 100;
  const top2 = top1 + simulated.length * rowH + 62;
  const bot = top2 + measured.length * rowH + 4;
  const H = bot + 96;
  const fmtPpl = (v) => (v >= 1000 ? grp(v, 0) : v.toFixed(v === Math.round(v) ? 0 : 3));
  const pct = (p) => (p === 0.05 ? '+0.05 %' : `+${p.toFixed(1)} %`);
  const guessX = X(vocab);
  const ticks = [10, 100, 1000, 1e4, 1e5, 1e6, 1e7];

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`Perplexity of each quantization scheme on WikiText-2, on a log axis from 10 to 10 million. Simulated, rounding every linear weight and running in 16 bits: ${simulated.map((r) => `${r.label} ${fmtPpl(r.ppl)}${r.pct === null ? '' : `, ${pct(r.pct)} against 16 bits`}`).join('; ')}. The one-scale int4 model is broken: its perplexity is worse than guessing uniformly among the ${grp(vocab)} tokens, the dashed line. Measured with bitsandbytes: ${measured.map((r) => `${r.label} ${fmtPpl(r.ppl)}${r.pct === null ? ' (a different model)' : `, ${pct(r.pct)}`}`).join('; ')}`}
      fontSize="13"
    >
      <defs>
        <HatchDef id="c63-05-hatch" size={5} width={1.1} />
      </defs>
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Perplexity of each scheme: int4 with one scale is off the chart
      </text>

      {/* gridlines + axis */}
      {ticks.map((v) => (
        <g key={v}>
          <line x1={X(v)} y1={top1 - 24} x2={X(v)} y2={bot} stroke={grid} strokeWidth="1" />
          <text x={X(v)} y={bot + 16} textAnchor="middle" fontSize="11.5" fill={quiet}>{grp(v)}</text>
        </g>
      ))}
      <line x1={x0} y1={top1 - 24} x2={x0} y2={bot} stroke={edge} strokeWidth="1.15" />
      <line x1={x0} y1={bot} x2={x1} y2={bot} stroke={edge} strokeWidth="1.15" />
      <text x={(x0 + x1) / 2} y={bot + 34} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>perplexity (log axis, lower is better)</text>

      {/* guess line */}
      <line x1={guessX} y1={top1 - 24} x2={guessX} y2={bot} stroke={ink} strokeWidth="1.5" strokeDasharray="6 3" />
      <text x={guessX - 6} y={top1 - 28} textAnchor="end" fontSize="11.5" fontWeight="700" fill={ink}>{`guessing uniformly among the ${grp(vocab)} tokens`}</text>

      {/* simulated block */}
      <text x="20" y={top1 - 36} fontSize="12.5" fontWeight="700" fill={ink}>simulated</text>
      <text x="20" y={top1 - 22} fontSize="11.5" fill={quiet}>every linear weight rounded, run in 16 bits</text>
      {simulated.map((r, i) => {
        const y = top1 + i * rowH;
        const broken = r.ppl > vocab;
        return (
          <g key={r.label}>
            <text x={x0 - 8} y={y + 16} textAnchor="end" fontSize="12" fill={ink}>{r.label}</text>
            <rect x={x0} y={y + 3} width={Math.max(X(r.ppl) - x0, 1.5)} height="18" fill={broken ? 'url(#c63-05-hatch)' : tint} stroke={ink} strokeWidth="1.2" strokeDasharray="4 2.5" />
            {broken ? (
              <g>
                <text x={guessX + 8} y={y + 16} fontSize="11.5" fontWeight="700" fill={ink} {...halo}>{`${fmtPpl(r.ppl)}: the model is broken`}</text>
              </g>
            ) : (
              <text x={X(r.ppl) + 6} y={y + 16} fontSize="11.5" fill={ink}>
                <tspan fontWeight="700">{fmtPpl(r.ppl)}</tspan>
                {r.pct !== null && <tspan fill={quiet} dx="9">{pct(r.pct)}</tspan>}
              </text>
            )}
          </g>
        );
      })}

      {/* measured block */}
      <text x="20" y={top2 - 18} fontSize="12.5" fontWeight="700" fill={ink}>measured</text>
      <text x="20" y={top2 - 4} fontSize="11.5" fill={quiet}>bitsandbytes, real smaller weights</text>
      {measured.map((r, i) => {
        const y = top2 + i * rowH;
        return (
          <g key={r.label}>
            <text x={x0 - 8} y={y + 16} textAnchor="end" fontSize="12" fill={ink}>{r.label}</text>
            <rect x={x0} y={y + 3} width={Math.max(X(r.ppl) - x0, 1.5)} height="18" fill={cat2} stroke={ink} strokeWidth="1.5" />
            <text x={Math.max(X(r.ppl), x0) + 6} y={y + 16} fontSize="11.5" fill={ink}>
              <tspan fontWeight="700">{fmtPpl(r.ppl)}</tspan>
              <tspan fill={quiet} dx="9">{r.pct === null ? 'a different model (7.6 B); below the axis start' : pct(r.pct)}</tspan>
            </text>
          </g>
        );
      })}
      <text x="20" y={bot + 56} fontSize="11.5" fill={quiet}>percent: against the 16-bit original, 10.884</text>
      <text x="20" y={bot + 74} fontSize="11.5" fill={quiet}>{`WikiText-2 raw test, ${windows} windows of ${grp(win)} tokens = ${grp(tokens)} scored tokens; simulated rows round every linear weight and keep`}</text>
      <text x="20" y={bot + 88} fontSize="11.5" fill={quiet}>running in 16 bits; measured rows are bitsandbytes; Lab 6.3</text>
    </svg>
  );
}
