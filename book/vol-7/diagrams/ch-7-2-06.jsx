// Ch 7.2, part 5: where one request's GPU time goes, for five measured request shapes, and what one token of each kind costs.
// Every number comes from ch-7-2-06.props.json (data/make-props.py, from data/lab-7-2-cost/token-cost-coefficients.csv,
// token-cost-fit.csv, prefill-ignored.csv, concurrency-power.csv and assumptions-and-prices.csv). Bar lengths are arithmetic:
// a x n_in, b x n_out and d x n_out x (n_in + n_out / 2) / 1000 per request.
import { C, grp, pct1, linScale, HatchDef } from './kit.jsx';

export default function Ch7206Tokens({ coef, shapes = [], times, measuredRps = [], measuredTimes, outputTokens = [], alone, prices = {}, priceRatio, priceUrl, priceDate }) {
  const { edge, accent, cat3, ink, quiet, bg } = C;
  const bx = 196;
  const X = linScale(0, 200, bx, bx + 320);
  const rowTop = 80;
  const rowH = 34;
  const rowY = (i) => rowTop + i * rowH;
  const nm = (s) => `${grp(s.nIn)} in / ${grp(s.nOut)} out`;
  const mid0 = rowY(0) + 12;
  const mid1 = rowY(1) + 12;
  const bracketX = 540;
  const price = (k) => `${k} ${grp(prices[k].in, prices[k].in < 1 ? 2 : 0)} and ${grp(prices[k].out, prices[k].out < 1 ? 2 : 0)}`;

  return (
    <svg
      viewBox="0 0 760 580"
      role="img"
      aria-label={`Where one request's GPU time goes, from the fit of Lab 7.2 on an RTX 3060 (arithmetic: ${coef.a} ms per input token, ${coef.b} ms per output token, ${coef.d} ms per thousand cached tokens read). ${shapes.map((s) => `${nm(s)}: ${s.total.toFixed(1)} ms, ${pct1(s.promptShare)} percent prompt`).join('; ')}. The 1,024 in shape needs ${times} times the GPU time of the 128 in shape at the same 128 out; measured, the server finished ${measuredRps[1]} requests per second against ${measuredRps[0]}, ${measuredTimes} times fewer. Prefill is one big step that reads the weights once for thousands of tokens; decode is one step per token that reads the weights once for one token per user. On a busy server an input token costs ${coef.a.toFixed(3)} ms and ${coef.aMj.toFixed(1)} mJ, an output token at context ${outputTokens[0].context} costs ${outputTokens[0].ms.toFixed(3)} ms, ${outputTokens[0].times} times an input token, and at context ${grp(outputTokens[1].context)} ${outputTokens[1].ms.toFixed(3)} ms, ${outputTokens[1].times} times. One user alone: ${alone.ms} ms per output token, ${alone.times} times an input token. Quoted price list: output is ${priceRatio} times input in every row shown.`}
      fontSize="13"
    >
      <HatchDef id="cache72" size={5} width={1} />
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        A long prompt costs prefill time, a long answer costs decode time
      </text>

      {/* legend */}
      <g fontSize="11.5" fill={ink}>
        <rect x="20" y="40" width="16" height="12" fill={accent} />
        <text x="42" y="51">prompt: a x n_in</text>
        <rect x="170" y="40" width="16" height="12" fill={cat3} stroke={edge} strokeWidth="0.8" />
        <text x="192" y="51">output tokens: b x n_out</text>
        <rect x="360" y="40" width="16" height="12" fill="url(#cache72)" stroke={edge} strokeWidth="0.8" />
        <text x="382" y="51">reading the cache: d x n_out x (n_in + n_out/2)</text>
      </g>
      <text x="20" y="70" fontSize="11.5" fill={quiet}>
        {`GPU milliseconds per request (arithmetic from the fit: a ${coef.a} ms, b ${coef.b} ms, d ${coef.d} ms per thousand cached tokens)`}
      </text>

      {/* bars */}
      {shapes.map((s, i) => {
        const y = rowY(i) + 8;
        const xs = [0, s.prompt, s.prompt + s.output, s.total].map((v) => X(v));
        return (
          <g key={nm(s)}>
            <text x="20" y={y + 10} fontSize="13" fontWeight="700" fill={ink}>
              {nm(s)}
            </text>
            <text x="20" y={y + 24} fontSize="11.5" fill={quiet}>
              {`${s.total.toFixed(1)} ms, ${pct1(s.promptShare)} % prompt`}
            </text>
            <rect x={xs[0]} y={y} width={Math.max(xs[1] - xs[0], 1)} height="20" fill={accent} />
            <rect x={xs[1]} y={y} width={xs[2] - xs[1]} height="20" fill={cat3} />
            <rect x={xs[2]} y={y} width={xs[3] - xs[2]} height="20" fill="url(#cache72)" />
            <rect x={xs[0]} y={y} width={xs[3] - xs[0]} height="20" fill="none" stroke={ink} strokeWidth="1.2" />
          </g>
        );
      })}
      <line x1={bx} y1={rowTop - 2} x2={bx} y2={rowY(5) - 2} stroke={edge} strokeWidth="1.2" />

      {/* bracket between the two 128-out bars */}
      <g stroke={ink} strokeWidth="1.4" fill="none">
        <path d={`M${X(shapes[0].total) + 8} ${mid0} H${bracketX} V${mid1} H${X(shapes[1].total) + 8}`} strokeDasharray="3 3" />
      </g>
      <text x={bracketX + 10} y={mid0 + 12} fontSize="12.5" fontWeight="700" fill={ink}>
        {`${times} x the GPU time`}
      </text>
      <text x={bracketX + 10} y={mid0 + 28} fontSize="11.5" fill={quiet}>
        arithmetic, same 128 out
      </text>
      <rect x={bracketX + 6} y={mid0 + 38} width="190" height="62" rx="8" fill={bg} stroke={ink} strokeWidth="1.9" />
      <text x={bracketX + 16} y={mid0 + 56} fontSize="12" fontWeight="700" fill={ink}>
        measured:
      </text>
      <text x={bracketX + 16} y={mid0 + 72} fontSize="12" fill={ink}>
        {`${measuredRps[0]} vs ${measuredRps[1]} requests/s`}
      </text>
      <text x={bracketX + 16} y={mid0 + 86} fontSize="12" fontWeight="700" fill={ink}>
        {`= ${measuredTimes} x fewer`}
      </text>

      {/* two-phase sketch */}
      <text x="20" y="276" fontSize="12.5" fontWeight="700" fill={ink}>
        the two phases (schematic)
      </text>
      <g>
        <rect x="20" y="286" width="350" height="68" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
        <text x="32" y="304" fontSize="13" fontWeight="700" fill={ink}>
          prefill: one big step
        </text>
        <rect x="32" y="314" width="326" height="8" fill={cat3} />
        <text x="32" y="344" fontSize="11.5" fill={ink}>
          weights read once, thousands of tokens
        </text>
        {Array.from({ length: 24 }, (_, k) => (
          <rect key={k} x={32 + k * 13.6} y="324" width="10" height="5" fill={accent} />
        ))}
        <rect x="390" y="286" width="350" height="68" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
        <text x="402" y="304" fontSize="13" fontWeight="700" fill={ink}>
          decode: one step per token
        </text>
        {Array.from({ length: 8 }, (_, k) => (
          <g key={k}>
            <rect x={402 + k * 40.5} y="311" width="34" height="5" fill={cat3} />
            <rect x={402 + k * 40.5 + 10} y="318" width="5" height="5" fill={accent} />
            <rect x={402 + k * 40.5 + 18} y="318" width="5" height="5" fill={accent} />
          </g>
        ))}
        <text x="402" y="344" fontSize="11.5" fill={ink}>
          weights read once, one token per user
        </text>
      </g>

      {/* cost of one token */}
      <text x="20" y="376" fontSize="12.5" fontWeight="700" fill={ink}>
        cost of one token on a busy server (measured fit)
      </text>
      {[
        { t: 'input token', l: [`${coef.a.toFixed(3)} ms, ${coef.aMj.toFixed(1)} mJ`], dash: false },
        { t: `output token, context ${outputTokens[0].context}`, l: [`${outputTokens[0].ms.toFixed(3)} ms`, `= ${outputTokens[0].times} x input`], dash: false },
        { t: `output, context ${grp(outputTokens[1].context)}`, l: [`${outputTokens[1].ms.toFixed(3)} ms`, `= ${outputTokens[1].times} x input`], dash: false },
        { t: 'one user alone', l: [`${alone.ms} ms per output token`, `= ${alone.times} x an input token`], dash: false },
      ].map((b, i) => (
        <g key={b.t}>
          <rect x={20 + i * 182} y="384" width="172" height="64" rx="8" fill={bg} stroke={ink} strokeWidth="1.9" />
          <text x={20 + i * 182 + 10} y="403" fontSize="12.5" fontWeight="700" fill={ink}>
            {b.t}
          </text>
          {b.l.map((t, k) => (
            <text key={k} x={20 + i * 182 + 10} y={421 + k * 15} fontSize="12" fill={ink}>
              {t}
            </text>
          ))}
        </g>
      ))}
      <text x="20" y="464" fontSize="11.5" fill={quiet}>
        {`Measured fit of seven saturated runs (arithmetic from the coefficients); one user alone from the 1-user closed loop, ${alone.tokPerS} tokens/s.`}
      </text>

      {/* quoted price list */}
      <rect x="20" y="478" width="720" height="84" rx="8" fill={C.tint} stroke={edge} strokeWidth="1.4" strokeDasharray="1.5 3" />
      <text x="32" y="498" fontSize="12.5" fontWeight="700" fill={ink}>
        {`quoted price list, ${priceDate}`}
      </text>
      <text x="32" y="515" fontSize="11.5" fill={ink}>
        {priceUrl}
      </text>
      <text x="32" y="533" fontSize="12" fill={ink}>
        {`output = ${priceRatio} x input in every row shown (dollars per million tokens, input and output):`}
      </text>
      <text x="32" y="550" fontSize="11.5" fill={ink}>
        {`${price('Opus 5.5')}; ${price('Sonnet 5.5')}; Haiku 5.5 ${grp(prices['Haiku 5.5 (prompts up to 100,000 tokens)'].in, 2)} and ${grp(prices['Haiku 5.5 (prompts up to 100,000 tokens)'].out, 2)}`}
      </text>
    </svg>
  );
}
