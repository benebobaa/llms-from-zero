// Ch 7.3 at a glance (concept map). Numbers come from ch-7-3-01.props.json (data/make-props.py, from
// compare-fp16-nf4.csv and serving-alerts.csv).
import { C, grp, pct1, signed4, Card, ArrowDefs } from './kit.jsx';

export default function Ch7301AtAGlance({ bpbDelta, bpbLo, bpbHi, bothRight, items, differ, users64, ttft64, kv64, users32, ttft32 }) {
  const { edge, accent, ink, bg, surface, tint } = C;
  const bpb = `${signed4(bpbDelta)} bits per byte [${signed4(bpbLo)}, ${signed4(bpbHi)}]`;
  const l1 = `4-bit vs 16-bit: ${bpb}; ${bothRight} of ${items} questions both right, ${differ} differ`;
  const l2 = `TTFT p95 ${grp(ttft64, 1)} ms at ${users64} users, ${grp(ttft32, 1)} ms at ${users32}; cache ${pct1(kv64)} % used at ${users64} users`;

  const lx = 36;
  const lw = 280;
  const boxes = [
    ['held-out perplexity and bits', 'per byte (part 1)'],
    ['multiple choice by', 'log-likelihood (part 2)'],
    ['bootstrap intervals (part 3)'],
    ['paired comparison and', 'regression check (part 4)'],
  ];
  const by = (i) => 58 + i * 62;
  const cx = 545;

  return (
    <svg
      viewBox="0 0 760 500"
      role="img"
      aria-label={`Chapter 7.3 at a glance. The model is measured on held-out data: perplexity and bits per byte, multiple choice by log-likelihood, bootstrap intervals, a paired comparison and regression check; a dashed contamination check asks whether the test was in the training data and feeds the first two. The server is measured separately: time to first token, time per output token and errors are what the user feels; waiting requests, cache usage and preemptions are what warns you. Both feed one decision, ship or stop, with three outcomes: pass, inconclusive so measure more, regression so stop. Measured: ${l1}. ${l2}`}
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Quality is measured on held-out data with an error bar; health is measured separately
      </text>

      <text x={lx} y="50" fontSize="12.5" fontWeight="600" fill={ink}>The model</text>
      {boxes.map((l, i) => (
        <g key={i}>
          <Card x={lx} y={by(i)} w={lw} h={50} lines={l} size={12} />
          <line x1={lx + lw} y1={by(i) + 25} x2="332" y2={by(i) + 25} stroke={edge} strokeWidth="1.4" />
        </g>
      ))}
      <line x1="332" y1={by(0) + 25} x2="332" y2="294" stroke={edge} strokeWidth="1.4" />
      <path d="M332 294H476" stroke={edge} strokeWidth="1.5" fill="none" markerEnd="url(#arrow)" />

      <Card x={lx} y="318" w={lw} h={62} lines={['contamination: was the test in the', 'training data? (part 5)']} size={12} dash="5 3" fill={tint} stroke={ink} />
      <path d={`M${lx} 349H22V${by(0) + 25}H${lx - 1}`} fill="none" stroke={ink} strokeWidth="1.4" strokeDasharray="5 3" markerEnd="url(#arrow-dark)" />
      <path d={`M22 ${by(1) + 25}H${lx - 1}`} fill="none" stroke={ink} strokeWidth="1.4" strokeDasharray="5 3" markerEnd="url(#arrow-dark)" />

      <text x="450" y="50" fontSize="12.5" fontWeight="600" fill={ink}>The server</text>
      <Card x="450" y="58" w="290" h="62" lines={['TTFT, TPOT, errors:', 'what the user feels (part 6)']} size={12} />
      <Card x="450" y="132" w="290" h="62" lines={['waiting requests, cache usage,', 'preemptions: what warns you (part 6)']} size={12} />
      <path d="M740 89H752V294H615" fill="none" stroke={edge} strokeWidth="1.4" markerEnd="url(#arrow)" />
      <line x1="740" y1="163" x2="752" y2="163" stroke={edge} strokeWidth="1.4" />

      <polygon points={`${cx},252 ${cx + 68},294 ${cx},336 ${cx - 68},294`} fill={accent} stroke={accent} strokeWidth="1.5" />
      <text x={cx} y="299" textAnchor="middle" fontSize="13.5" fontWeight="700" fill={bg}>ship or stop?</text>

      <path d={`M${cx} 336V354H410V372`} fill="none" stroke={edge} strokeWidth="1.4" markerEnd="url(#arrow)" />
      <path d={`M${cx} 336V372`} fill="none" stroke={edge} strokeWidth="1.4" markerEnd="url(#arrow)" />
      <path d={`M${cx} 354H680V372`} fill="none" stroke={edge} strokeWidth="1.4" markerEnd="url(#arrow)" />
      <Card x="350" y="374" w="120" h="46" lines={['pass']} title size={12.5} fill={surface} />
      <Card x="485" y="374" w="120" h="46" lines={['inconclusive:', 'measure more']} size={12} fill={surface} />
      <Card x="620" y="374" w="120" h="46" lines={['regression: stop']} title size={12.5} fill={surface} stroke={accent} sw={2} />

      <text x="20" y="432" fontSize="12.5" fontWeight="600" fill={ink}>measured in Lab 7.3 (RTX 3060)</text>
      <rect x="20" y="440" width="720" height="48" rx="8" fill={surface} stroke={edge} strokeWidth="1.2" />
      <text x="32" y="459" fontSize="12" fill={ink}>
        {l1}
      </text>
      <text x="32" y="478" fontSize="12" fill={ink}>
        {l2}
      </text>
    </svg>
  );
}
