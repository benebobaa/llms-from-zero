// Ch 7.3, part 4: the regression check. A margin fixed before the run turns a paired interval into one of three
// verdicts. The three generic rows are an illustration (placed in multiples of the margin, no numbers printed); the
// two highlighted cases are measured. Numbers come from ch-7-3-06.props.json (data/make-props.py, from
// compare-fp16-nf4.csv and perplexity.csv).
import { C, grp, pct1, signed4, linScale, Card, ArrowDefs, Marker, halo } from './kit.jsx';

export default function Ch7306Regression({ bpbDelta, bpbLo, bpbHi, bpbMargin, stories, items, differ, accLo, accHi, accMargin, upperLost }) {
  const { edge, grid, accent, ink, quiet, bg, surface, tint } = C;
  const m = bpbMargin;
  const X = linScale(-0.01, 0.03, 170, 570);
  const X2 = linScale(0, 0.06, 170, 570);
  const rows = [
    { y: 214, lab: 'illustration: inside the band', lo: 0.12, hi: 0.78, v: ['pass: a loss larger', 'than m is ruled out'] },
    { y: 276, lab: "illustration: straddles the band's end", lo: 0.55, hi: 1.7, v: ['inconclusive:', 'measure more'] },
    { y: 338, lab: 'illustration: beyond the band', lo: 1.4, hi: 2.4, v: ['regression: stop'] },
  ];
  const my = 418;
  const bandTop = 186;
  const bandBot = 466;
  const axisY = 466;
  const f4 = (v) => signed4(v);
  const m1 = ['measured: 4-bit vs', `16-bit on ${grp(stories)}`, `stories: ${f4(bpbDelta)}`, `[${f4(bpbLo)},`, `${f4(bpbHi)}]`];

  const qy = 556;
  const bandQ = (accMargin * 100).toFixed(0);

  const Whisker = ({ y, lo, hi, est, bold, mark = true }) => (
    <g>
      <line x1={lo} y1={y} x2={hi} y2={y} stroke={ink} strokeWidth={bold ? 2.4 : 2} />
      <line x1={lo} y1={y - 6} x2={lo} y2={y + 6} stroke={ink} strokeWidth={bold ? 2.4 : 2} />
      <line x1={hi} y1={y - 6} x2={hi} y2={y + 6} stroke={ink} strokeWidth={bold ? 2.4 : 2} />
      {mark && <Marker shape="circle" filled cx={est} cy={y} r={bold ? 4.8 : 4} stroke={ink} sw={1.5} />}
    </g>
  );

  return (
    <svg
      viewBox="0 0 760 648"
      role="img"
      aria-label={`The regression check: a rule fixed in advance turns an interval into one of three verdicts. A baseline build and a candidate build are compared on the same items, format and decoding, paired by item or by story. The difference candidate minus baseline is drawn in bits per byte, lower is better, with the margin m of ${m} bits per byte as a shaded band from 0 to ${m}. Three illustrative intervals: one inside the band gives pass, a loss larger than m is ruled out; one straddling the band's end is inconclusive, measure more; one beyond the band is a regression, stop. Measured: 4-bit against 16-bit on ${grp(stories)} stories is ${f4(bpbDelta)} with interval ${f4(bpbLo)} to ${f4(bpbHi)}, entirely beyond the margin ${m}, a regression. On the questions, ${differ} of ${items} items differ, so the paired interval has width 0 and is degenerate; the upper end of the exact 95 percent interval for the share of items lost is ${pct1(upperLost)} percent, above the ${bandQ} percent margin, so the verdict is inconclusive`}
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="24" fontSize="15" fontWeight="600" fill={ink}>
        A margin fixed before the run turns an interval into a verdict
      </text>

      {/* top */}
      <Card x={20} y={38} w={150} h={34} lines={['baseline build']} size={12.5} />
      <Card x={20} y={82} w={150} h={34} lines={['candidate build']} size={12.5} />
      <path d="M170 55L206 70" stroke={edge} strokeWidth="1.5" fill="none" markerEnd="url(#arrow)" />
      <path d="M170 99L206 86" stroke={edge} strokeWidth="1.5" fill="none" markerEnd="url(#arrow)" />
      <Card x={210} y={38} w={530} h={78} lines={['same items, same format, same decoding,', 'paired by item (or by story)']} size={12.5} fill={surface} />

      <text x="20" y="144" fontSize="12.5" fontWeight="600" fill={ink}>the difference candidate - baseline, in bits per byte (lower is better)</text>
      <text x={X(0)} y="168" fontSize="11.5" fontWeight="600" fill={ink}>{`margin m = ${m} bits per byte, chosen before the run`}</text>

      {/* band and axis */}
      <rect x={X(0)} y={bandTop} width={X(m) - X(0)} height={bandBot - bandTop} fill={tint} />
      {[-0.01, 0, 0.01, 0.02, 0.03].map((t) => (
        <g key={t}>
          <line x1={X(t)} y1={bandTop} x2={X(t)} y2={bandBot} stroke={grid} strokeWidth="1" />
          <text x={X(t)} y={axisY + 17} textAnchor="middle" fontSize="11.5" fill={quiet}>{t === 0 ? '0' : `${t > 0 ? '+' : '-'}${Math.abs(t).toFixed(2)}`}</text>
        </g>
      ))}
      <line x1={X(-0.01)} y1={axisY} x2={X(0.03)} y2={axisY} stroke={edge} strokeWidth="1.15" />
      <line x1={X(0)} y1={bandTop} x2={X(0)} y2={bandBot} stroke={ink} strokeWidth="1.4" />
      <line x1={X(m)} y1={bandTop} x2={X(m)} y2={bandBot} stroke={ink} strokeWidth="1.4" strokeDasharray="5 3" />
      <text x={X(-0.01)} y={axisY + 34} fontSize="11.5" fill={quiet}>candidate better</text>
      <text x={X(0.03)} y={axisY + 34} textAnchor="end" fontSize="11.5" fill={quiet}>candidate worse</text>

      {/* illustration rows */}
      {rows.map((r, i) => (
        <g key={i}>
          <text x="20" y={r.y - 20} fontSize="11.5" fill={quiet}>{r.lab}</text>
          <Whisker y={r.y} lo={X(r.lo * m)} hi={X(r.hi * m)} est={X(((r.lo + r.hi) / 2) * m)} mark={false} />
          {r.v.map((t, k) => (
            <text key={k} x="590" y={r.y - (r.v.length - 1) * 7 + 4 + k * 15} fontSize="12" fontWeight={k === 0 ? 700 : 400} fill={ink}>{t}</text>
          ))}
        </g>
      ))}

      {/* measured: bits per byte */}
      <rect x="14" y={my - 38} width="732" height="80" rx="8" fill="none" stroke={ink} strokeWidth="1.9" />
      {m1.map((t, k) => (
        <text key={k} x="24" y={my - 21 + k * 14} fontSize="11.5" fontWeight="700" fill={ink}>{t}</text>
      ))}
      <Whisker y={my + 4} lo={X(bpbLo)} hi={X(bpbHi)} est={X(bpbDelta)} bold />
      <text x={X(bpbDelta) - 14} y={my + 8} textAnchor="end" fontSize="11.5" fill={ink} {...halo}>beyond m</text>
      <text x="590" y={my - 6} fontSize="12" fontWeight="700" fill={ink}>regression</text>
      <text x="590" y={my + 9} fontSize="12" fill={ink}>{`(margin ${m})`}</text>

      {/* measured: questions */}
      <text x="20" y="512" fontSize="12.5" fontWeight="600" fill={ink}>the same check on the questions: the share of items the candidate loses</text>
      <rect x="14" y="520" width="732" height="86" rx="8" fill="none" stroke={ink} strokeWidth="1.9" />
      {[`measured: ${differ} of ${items}`, 'items differ; interval', `[${pct1(accLo)}, ${pct1(accHi)}], width 0`, '(degenerate)'].map((t, k) => (
        <text key={k} x="24" y={541 + k * 14} fontSize="11.5" fontWeight="700" fill={ink}>{t}</text>
      ))}
      <rect x={X2(0)} y={qy - 12} width={X2(accMargin) - X2(0)} height="24" fill={tint} />
      <line x1={X2(0)} y1={qy} x2={X2(0.06)} y2={qy} stroke={edge} strokeWidth="1.15" />
      {[0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06].map((t) => (
        <g key={t}>
          <line x1={X2(t)} y1={qy - 4} x2={X2(t)} y2={qy + 4} stroke={edge} strokeWidth="1.15" />
          <text x={X2(t)} y={qy + 21} textAnchor="middle" fontSize="11.5" fill={quiet}>{`${Math.round(t * 100)} %`}</text>
        </g>
      ))}
      <line x1={X2(accMargin)} y1={qy - 14} x2={X2(accMargin)} y2={qy + 12} stroke={ink} strokeWidth="1.4" strokeDasharray="5 3" />
      <Marker shape="circle" filled cx={X2(0)} cy={qy} r={4.8} stroke={ink} sw={1.5} />
      <line x1={X2(0) + 6} y1={qy} x2={X2(upperLost) - 7} y2={qy} stroke={ink} strokeWidth="1.8" strokeDasharray="5 3.5" />
      <Marker shape="diamond" filled={false} cx={X2(upperLost)} cy={qy} r={4.6} stroke={ink} sw={2} />
      <text x={X2(upperLost)} y={qy - 16} textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>{`95 % interval end ${pct1(upperLost)} %`}</text>
      <text x={X2(accMargin) + 6} y={qy - 16} fontSize="11.5" fill={ink}>{`margin ${bandQ} %`}</text>
      <text x="590" y={qy - 6} fontSize="12" fontWeight="700" fill={ink}>inconclusive:</text>
      <text x="590" y={qy + 9} fontSize="12" fill={ink}>{`${pct1(upperLost)} % > ${bandQ} % margin`}</text>

      <text x="20" y="632" fontSize="11.5" fill={quiet}>paired bootstrap over stories (or items); the three generic rows are an illustration; Lab 7.3 section 5</text>
    </svg>
  );
}
