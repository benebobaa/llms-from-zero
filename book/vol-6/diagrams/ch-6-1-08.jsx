// CHART: where the 12 GB go. Every number comes from ch-6-1-08.props.json (data/make-props.py, from
// data/lab-6-1-kvcache/oom.csv, data/lab-4-1-roofline/specs.csv and data/models.json; RTX 3060, float16).
import { C, mono, grp, linScale, halo } from './kit.jsx';

export default function Ch6108WhereTheMemoryGoes({
  vramBytes,
  weightsBytes,
  freeBytes,
  driverBytes,
  seqBytes,
  predictedMaxSequences,
  arithmeticFitSequences,
  measured = [],
  scoreBytesPerToken,
  scoreFreeBytes,
  predictedScoreBreakTokens,
  scoreMeasured = [],
}) {
  const { edge, grid, accent, cat2, cat4, ink, quiet, bg, tint, surface } = C;
  const gib = (b) => (b / 1073741824).toFixed(2);
  const x0 = 20;
  const x1 = 740;

  // ---- bar 1: the whole memory ----
  const B = linScale(0, vramBytes, x0, x1);
  const barY = 62;
  const barH = 48;
  const xW = B(weightsBytes);
  const xD = B(weightsBytes + driverBytes);

  // ---- ruler of 4,096-token sequences ----
  const r0 = 190;
  const seqMax = 86;
  const S = linScale(0, seqMax, x0, x1);
  const bandY = r0 + 36;
  const bandH = 18;
  const fitOk = measured.filter((m) => m.fits);
  const fitBad = measured.filter((m) => !m.fits);

  // ---- ruler of score-table tokens ----
  const r1 = 350;
  const tokMax = 34000;
  const T = linScale(0, tokMax, x0, x1);
  const bandY2 = r1 + 34;
  const okTok = scoreMeasured.filter((m) => m.fits).slice(-1)[0];
  const badTok = scoreMeasured.filter((m) => !m.fits)[0];

  const hatchSquare = (cx, cy) => <rect x={cx - 6} y={cy - 6} width="12" height="12" fill="url(#hatch)" stroke={ink} strokeWidth="1.3" />;
  const dot = (cx, cy) => <circle cx={cx} cy={cy} r="6" fill={accent} stroke={accent} strokeWidth="1.3" />;
  const leader = (x, y0, y1) => <path d={`M${x} ${y0}V${y1 - 12}`} fill="none" stroke={edge} strokeWidth="1" />;

  return (
    <svg
      viewBox="0 0 760 520"
      role="img"
      aria-label={`Where the 3060's ${grp(vramBytes)} bytes go. Weights ${grp(weightsBytes)} bytes (${gib(weightsBytes)} GiB), the driver and context ${grp(driverBytes)} bytes (${gib(driverBytes)} GiB, by subtraction), free after loading ${grp(freeBytes)} bytes (${gib(freeBytes)} GiB). The free memory measured in sequences of 4,096 tokens, each ${grp(seqBytes)} bytes: ${arithmeticFitSequences} fit by arithmetic, ${fitOk.map((m) => m.batch).join(' and ')} fit when measured, the predicted maximum is ${predictedMaxSequences}, and ${fitBad.map((m) => m.batch).join(' and ')} raised OutOfMemoryError. A prompt of L tokens scored at every position needs L times ${grp(scoreBytesPerToken)} bytes: ${grp(okTok.tokens)} tokens (${gib(okTok.bytes)} GiB) fit, the predicted break is ${grp(predictedScoreBreakTokens)} tokens, and ${grp(badTok.tokens)} tokens (${gib(badTok.bytes)} GiB) raised OutOfMemoryError`}
      fontSize="13"
    >
      <defs>
        <pattern id="hatch" patternUnits="userSpaceOnUse" width="5" height="5" patternTransform="rotate(45)">
          <rect width="5" height="5" fill={bg} />
          <line x1="0" y1="0" x2="0" y2="5" stroke={ink} strokeWidth="2" />
        </pattern>
      </defs>

      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Where the 12 GB go, and how many sequences fit in what is left
      </text>

      {/* bar 1 */}
      <text x={x0} y={barY - 8} fontSize="12" fontWeight="600" fill={ink}>
        {`RTX 3060 memory: ${grp(vramBytes)} B (measured with the driver)`}
      </text>
      <rect x={x0} y={barY} width={xW - x0} height={barH} fill={cat2} stroke={ink} strokeWidth="1.2" />
      <rect x={xW} y={barY} width={xD - xW} height={barH} fill={cat4} stroke={ink} strokeWidth="1.2" />
      <rect x={xD} y={barY} width={x1 - xD} height={barH} fill={bg} stroke={ink} strokeWidth="1.2" />
      <text x={x0 + 10} y={barY + 21} fontSize="12.5" fontWeight="600" fill={bg}>
        weights
      </text>
      <text x={x0 + 10} y={barY + 38} fontSize="11.5" fill={bg}>
        {`${grp(weightsBytes)} B (${gib(weightsBytes)} GiB)`}
      </text>
      <text x={(xD + x1) / 2} y={barY + 21} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
        free after loading
      </text>
      <text x={(xD + x1) / 2} y={barY + 38} textAnchor="middle" fontSize="11.5" fill={ink}>
        {`${grp(freeBytes)} B (${gib(freeBytes)} GiB)`}
      </text>
      <path d={`M${(xW + xD) / 2} ${barY + barH}V${barY + barH + 18}`} fill="none" stroke={edge} strokeWidth="1" />
      <text x={(xW + xD) / 2 - 6} y={barY + barH + 32} fontSize="11.5" fill={ink}>
        {`driver and context, by subtraction: ${grp(driverBytes)} B (${gib(driverBytes)} GiB)`}
      </text>

      {/* ruler 1 */}
      <text x={x0} y={r0} fontSize="12.5" fontWeight="600" fill={ink}>
        {`The free memory as a ruler of sequences of 4,096 tokens (each ${grp(seqBytes)} B = ${Math.round(seqBytes / 1048576)} MiB)`}
      </text>
      <text x={x0} y={r0 + 22} fontSize="11.5" fill={ink}>
        {`1 sequence = ${Math.round(seqBytes / 1048576)} MiB`}
      </text>
      <text x={S(predictedMaxSequences) - 8} y={r0 + 22} textAnchor="end" fontSize="11.5" fontWeight="600" fill={ink}>
        {`predicted maximum: ${grp(freeBytes)} / ${grp(seqBytes)} = ${predictedMaxSequences}`}
      </text>
      <rect x={x0} y={bandY} width={S(predictedMaxSequences) - x0} height={bandH} fill={tint} stroke={edge} strokeWidth="1.1" />
      <rect x={S(predictedMaxSequences)} y={bandY} width={x1 - S(predictedMaxSequences)} height={bandH} fill={bg} stroke={edge} strokeWidth="1.1" strokeDasharray="3 3" />
      <text x={x0 + 120} y={bandY + 13} fontSize="11.5" fill={quiet}>
        {`free memory, ${gib(freeBytes)} GiB`}
      </text>
      {[0, 10, 20, 30, 40, 50, 60, 70, 80].map((v) => (
        <g key={v}>
          <line x1={S(v)} y1={bandY + bandH} x2={S(v)} y2={bandY + bandH + 5} stroke={edge} strokeWidth="1" />
          <text x={S(v)} y={bandY + bandH + 18} textAnchor="middle" fontSize="11" fontFamily={mono} fill={quiet}>
            {v}
          </text>
        </g>
      ))}
      <line x1={S(predictedMaxSequences)} y1={r0 + 28} x2={S(predictedMaxSequences)} y2={bandY + bandH + 5} stroke={ink} strokeWidth="1.6" strokeDasharray="5 3" />
      <line x1={S(1)} y1={bandY} x2={S(1)} y2={bandY + bandH} stroke={ink} strokeWidth="1.6" />
      {/* 64: fits by arithmetic */}
      <path d={`M${S(arithmeticFitSequences)} ${bandY + 3}l6 6l-6 6l-6 -6z`} fill={bg} stroke={ink} strokeWidth="1.5" />
      {fitOk.map((m) => (
        <g key={m.batch}>{dot(S(m.batch), bandY + 9)}</g>
      ))}
      {fitBad.map((m) => (
        <g key={m.batch}>{hatchSquare(S(m.batch), bandY + 9)}</g>
      ))}
      {leader(S(arithmeticFitSequences), bandY + bandH + 22, r0 + 106)}
      <text x={S(arithmeticFitSequences) + 14} y={r0 + 106} textAnchor="end" fontSize="11.5" fill={ink}>
        {`${arithmeticFitSequences} sequences = ${gib(arithmeticFitSequences * seqBytes)} GiB: fits by arithmetic (formula)`}
      </text>
      {fitOk.map((m) => (
        <g key={`l${m.batch}`}>{leader(S(m.batch), bandY + bandH + 22, r0 + 124)}</g>
      ))}
      <text x={S(fitOk[fitOk.length - 1].batch) + 14} y={r0 + 124} textAnchor="end" fontSize="11.5" fill={ink}>
        {`${fitOk.map((m) => m.batch).join(' and ')} sequences: measured, fits`}
      </text>
      {fitBad.map((m) => (
        <g key={`b${m.batch}`}>{leader(S(m.batch), bandY + bandH + 22, r0 + 142)}</g>
      ))}
      <text x={x1} y={r0 + 142} textAnchor="end" fontSize="11.5" fontWeight="600" fill={ink}>
        {`${fitBad.map((m) => m.batch).join(' and ')} sequences: measured, OutOfMemoryError`}
      </text>

      {/* ruler 2: the score table */}
      <text x={x0} y={r1} fontSize="12.5" fontWeight="600" fill={ink}>
        {`A prompt of L tokens scored at every position needs L × ${grp(scoreBytesPerToken)} B`}
      </text>
      <text x={T(predictedScoreBreakTokens) - 8} y={r1 + 22} textAnchor="end" fontSize="11.5" fontWeight="600" fill={ink}>
        {`predicted break: ${grp(predictedScoreBreakTokens)} tokens`}
      </text>
      <rect x={x0} y={bandY2} width={T(predictedScoreBreakTokens) - x0} height={bandH} fill={tint} stroke={edge} strokeWidth="1.1" />
      <rect x={T(predictedScoreBreakTokens)} y={bandY2} width={x1 - T(predictedScoreBreakTokens)} height={bandH} fill={bg} stroke={edge} strokeWidth="1.1" strokeDasharray="3 3" />
      <text x={x0 + 10} y={bandY2 + 13} fontSize="11.5" fill={quiet}>
        {`free: ${grp(scoreFreeBytes)} B`}
      </text>
      {[0, 10000, 20000, 30000].map((v) => (
        <g key={v}>
          <line x1={T(v)} y1={bandY2 + bandH} x2={T(v)} y2={bandY2 + bandH + 5} stroke={edge} strokeWidth="1" />
          <text x={T(v)} y={bandY2 + bandH + 18} textAnchor="middle" fontSize="11" fontFamily={mono} fill={quiet}>
            {grp(v)}
          </text>
        </g>
      ))}
      <line x1={T(predictedScoreBreakTokens)} y1={r1 + 28} x2={T(predictedScoreBreakTokens)} y2={bandY2 + bandH + 5} stroke={ink} strokeWidth="1.6" strokeDasharray="5 3" />
      {dot(T(okTok.tokens), bandY2 + 9)}
      {hatchSquare(T(badTok.tokens), bandY2 + 9)}
      {leader(T(okTok.tokens), bandY2 + bandH + 22, r1 + 106)}
      <text x={T(okTok.tokens) - 6} y={r1 + 106} fontSize="11.5" fill={ink}>
        {`${grp(okTok.tokens)} tokens: ${gib(okTok.bytes)} GiB, measured, fits`}
      </text>
      {leader(T(badTok.tokens), bandY2 + bandH + 22, r1 + 124)}
      <text x={x1} y={r1 + 124} textAnchor="end" fontSize="11.5" fontWeight="600" fill={ink}>
        {`${grp(badTok.tokens)} tokens: ${gib(badTok.bytes)} GiB, measured, OutOfMemoryError`}
      </text>

      {/* legend */}
      <g transform="translate(20, 488)">
        {dot(6, 0)}
        <text x="18" y="4" fontSize="11.5" fill={quiet}>
          measured: fits
        </text>
        {hatchSquare(130, 0)}
        <text x="142" y="4" fontSize="11.5" fill={quiet}>
          measured: OutOfMemoryError
        </text>
        <path d="M312 -6l6 6l-6 6l-6 -6z" fill={bg} stroke={ink} strokeWidth="1.5" />
        <text x="326" y="4" fontSize="11.5" fill={quiet}>
          formula, not run
        </text>
        <text x="440" y="4" fontSize="11.5" fill={quiet}>
          RTX 3060 12 GB, float16; failure playground 7c, Lab 6.1
        </text>
      </g>
    </svg>
  );
}
