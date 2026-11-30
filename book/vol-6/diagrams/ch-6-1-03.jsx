// Recompute vs cache. The timelines are schematic (a 4-token prompt, steps 0 to 5); the right panel is measured and
// comes from ch-6-1-03.props.json (data/make-props.py, from data/lab-6-1-kvcache/time-per-token.csv).
import { C, mono, grp, Pill } from './kit.jsx';

export default function Ch6103RecomputeVsCache({ measured }) {
  const { edge, grid, accent, cat4, ink, quiet, bg, surface } = C;
  const m = measured;

  const prompt = 4;
  const steps = [0, 1, 2, 3, 4, 5];
  const x0 = 150;
  const pitch = 62;
  const cw = 6;
  const cp = 7;
  const ch = 16;

  const cellsX = (i) => x0 + i * pitch;

  const noCacheRow = (y) =>
    steps.map((i) => {
      const n = prompt + i;
      return (
        <g key={`n${i}`}>
          {Array.from({ length: n }, (_, k) => (
            <rect key={k} x={cellsX(i) + k * cp} y={y} width={cw} height={ch} fill={accent} />
          ))}
          <text x={cellsX(i)} y={y + 36} fontSize="12.5" fontFamily={mono} fontWeight="600" fill={ink}>
            {n}
          </text>
        </g>
      );
    });

  const cacheRow = (y) =>
    steps.map((i) => {
      const n = prompt + i;
      const cached = i === 0 ? 0 : n - 1;
      const fresh = i === 0 ? prompt : 1;
      return (
        <g key={`c${i}`}>
          {Array.from({ length: cached }, (_, k) => (
            <rect key={`g${k}`} x={cellsX(i) + k * cp} y={y} width={cw} height={ch} fill={cat4} stroke={edge} strokeWidth="0.6" strokeDasharray="1.5 1" />
          ))}
          {Array.from({ length: fresh }, (_, k) => (
            <rect key={`f${k}`} x={cellsX(i) + (cached + k) * cp} y={y} width={cw} height={ch} fill={accent} />
          ))}
          <text x={cellsX(i)} y={y + 36} fontSize="12.5" fontFamily={mono} fontWeight="600" fill={ink}>
            {fresh}
          </text>
        </g>
      );
    });

  const stepLabels = (y) =>
    steps.map((i) => (
      <text key={`s${i}`} x={cellsX(i)} y={y} fontSize="11.5" fill={quiet}>
        {`step ${i}`}
      </text>
    ));

  const px = 548;

  return (
    <svg
      viewBox="0 0 760 372"
      role="img"
      aria-label={`Recompute against cache, schematic with a 4-token prompt and steps 0 to 5. Without a cache step i processes 4 plus i positions: 4, 5, 6, 7, 8, 9. With a cache step 0 is the prefill of 4 positions and every later step processes one new position and only reads the cached keys and values: 4, 1, 1, 1, 1, 1. Measured in Lab 6.1 for a ${m.promptTokens}-token prompt and ${m.newTokens} new tokens: ${grp(m.positionsNoCache)} positions without a cache, ${m.positionsCache} with one, ${m.positionsRatio} times fewer, but the time is ${m.totalNoCacheS} s against ${m.totalCacheS} s, ${m.speedup} times faster, because a decode step has a floor of about ${Math.round(m.decodeMedianMs)} ms`}
      fontSize="13"
    >
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Without a cache every step redoes the past; with one it does a single position
      </text>

      {/* no cache */}
      <text x="20" y="58" fontSize="13" fontWeight="600" fill={ink}>
        No cache
      </text>
      <text x="92" y="58" fontSize="12" fill={quiet}>
        each step feeds the whole sequence again
      </text>
      {stepLabels(82)}
      <text x="20" y="104" fontSize="12" fill={quiet}>
        tokens in step
      </text>
      {noCacheRow(92)}
      <text x="20" y="128" fontSize="11.5" fill={quiet}>
        positions processed
      </text>

      <line x1="20" y1="170" x2="524" y2="170" stroke={grid} strokeWidth="1" />

      {/* with cache */}
      <text x="20" y="198" fontSize="13" fontWeight="600" fill={ink}>
        With a cache
      </text>
      <text x="116" y="198" fontSize="12" fill={quiet}>
        one prefill, then one new token per step
      </text>
      {stepLabels(222)}
      {cacheRow(232)}
      <text x="20" y="244" fontSize="12" fill={quiet}>
        tokens in step
      </text>
      <text x="20" y="268" fontSize="11.5" fill={quiet}>
        positions processed
      </text>
      <Pill x={cellsX(0) - 2} y={282} w={60} h={20} text="prefill" size={11} />

      {/* legend */}
      <rect x="20" y="334" width="10" height="14" fill={accent} />
      <text x="36" y="345" fontSize="11.5" fill={quiet}>
        computed in this step
      </text>
      <rect x="180" y="334" width="10" height="14" fill={cat4} stroke={edge} strokeWidth="0.6" strokeDasharray="1.5 1" />
      <text x="196" y="345" fontSize="11.5" fill={quiet}>
        cached K, V: only read
      </text>
      <text x="348" y="345" fontSize="11.5" fill={quiet}>
        schematic: a 4-token prompt
      </text>

      {/* measured panel */}
      <rect x={px - 12} y="44" width="204" height="296" rx="10" fill={surface} stroke={edge} strokeWidth="1.25" />
      <text x={px} y="68" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        MEASURED
      </text>
      <text x={px} y="88" fontSize="12" fill={ink}>
        {`prompt ${m.promptTokens}, ${m.newTokens} new tokens`}
      </text>
      <text x={px} y="116" fontSize="12" fontWeight="600" fill={ink}>
        positions processed
      </text>
      <text x={px} y="134" fontSize="12.5" fontFamily={mono} fill={ink}>
        {`no cache ${grp(m.positionsNoCache)}`}
      </text>
      <text x={px} y="152" fontSize="12.5" fontFamily={mono} fill={ink}>
        {`cache    ${grp(m.positionsCache)}`}
      </text>
      <text x={px} y="172" fontSize="13" fontWeight="600" fill={ink}>
        {`${m.positionsRatio} × fewer`}
      </text>
      <line x1={px} y1="186" x2={px + 180} y2="186" stroke={grid} strokeWidth="1" />
      <text x={px} y="208" fontSize="12" fontWeight="600" fill={ink}>
        time for all tokens
      </text>
      <text x={px} y="226" fontSize="12.5" fontFamily={mono} fill={ink}>
        {`no cache ${m.totalNoCacheS.toFixed(2)} s`}
      </text>
      <text x={px} y="244" fontSize="12.5" fontFamily={mono} fill={ink}>
        {`cache    ${m.totalCacheS.toFixed(2)} s`}
      </text>
      <text x={px} y="264" fontSize="13" fontWeight="600" fill={ink}>
        {`only ${m.speedup.toFixed(1)} × faster`}
      </text>
      <text x={px} y="286" fontSize="11.5" fill={quiet}>
        {`a decode step has a floor of`}
      </text>
      <text x={px} y="301" fontSize="11.5" fill={quiet}>
        {`about ${Math.round(m.decodeMedianMs)} ms (next diagram)`}
      </text>
      <text x={px} y="323" fontSize="11.5" fill={quiet}>
        RTX 3060, float16; Lab 6.1
      </text>
    </svg>
  );
}
