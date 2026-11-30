// Ch 6.3 at a glance (concept map). The measured strips read ch-6-3-01.props.json (data/make-props.py, from the
// Lab 6.3 CSVs; RTX 3060, float16).
import { C, TextBox, ArrowDefs } from './kit.jsx';

export default function Ch6301AtAGlance({ bandwidthGBs, weightsGB16, ceilingMs, weightsGB4, ppl16, ppl4, graph16, graph4, eager16, eager4, alpha, bestGraphSpeedup, eagerSpeedupMin, eagerSpeedupMax }) {
  const { edge, accent, ink, quiet, bg, surface, tint } = C;
  const W = 760;
  const H = 498;
  const f2 = (v) => Number(v).toFixed(2);
  const f3 = (v) => Number(v).toFixed(3);

  const bx = 262; // branch column
  const bw = 150;
  const gap = 10;
  const small = (i) => bx + i * (bw + gap);

  const q = [
    { lines: ['scale + rounding', '(part 1)'] },
    { lines: ['one scale or one per', 'group (part 2)'] },
    { lines: ['weights only vs weights', '+ activations; outliers', '(part 4)'] },
  ];
  const s = [
    { lines: ['draft k tokens, verify', 'in one pass (part 7)'] },
    { lines: ['acceptance rate alpha,', 'tokens per round E', '(part 7)'] },
  ];

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`Ch 6.3 at a glance. One decode step reads all the weights: ${f2(weightsGB16)} GB divided by ${bandwidthGBs} GB/s is ${f2(ceilingMs)} ms (Ch 6.1). Decode is bytes divided by bandwidth, so there are two levers. Quantization means fewer bytes per weight: scale and rounding (part 1), one scale or one per group (part 2), weights only against weights and activations and the outliers (part 4); measured, 4-bit weights are ${f2(weightsGB4)} GB instead of ${f2(weightsGB16)} GB, perplexity ${f3(ppl4)} against ${f3(ppl16)}, ${f2(graph4)} ms against ${f2(graph16)} ms from a graph, and ${f2(eager4)} ms against ${f2(eager16)} ms in the hand loop (parts 5 and 6). Speculative decoding means more tokens per read: draft k tokens and verify them in one pass, the acceptance rate alpha and the tokens per round E (part 7); measured, alpha is about ${alpha.toFixed(2)}, the best average speed-up is ${bestGraphSpeedup.toFixed(2)} times from CUDA graphs and ${eagerSpeedupMin.toFixed(2)} to ${eagerSpeedupMax.toFixed(2)} times in the eager loop (part 8). Both pay off only while the step is memory-bound: quantization needs a kernel that reads the packed bytes, speculation needs a verification pass that costs about one step`}
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Decode is bytes divided by bandwidth: two levers
      </text>

      {/* centre-left: the step */}
      <rect x="20" y="168" width="196" height="132" rx="8" fill={surface} stroke={accent} strokeWidth="1.9" />
      <text x="32" y="190" fontSize="13.5" fontWeight="700" fill={ink}>One decode step</text>
      <text x="32" y="208" fontSize="12" fill={ink}>reads all the weights:</text>
      <text x="32" y="232" fontSize="13" fontWeight="700" fill={ink}>{`${f2(weightsGB16)} GB / ${bandwidthGBs} GB/s`}</text>
      <text x="32" y="252" fontSize="13" fontWeight="700" fill={ink}>{`= ${f2(ceilingMs)} ms`}</text>
      <text x="32" y="276" fontSize="11.5" fill={quiet}>the ceiling of Ch 6.1</text>

      {/* branches */}
      <path d="M216 234 H238 V57 H258" fill="none" stroke={edge} strokeWidth="1.5" markerEnd="url(#arrow)" />
      <path d="M238 234 V271 H258" fill="none" stroke={edge} strokeWidth="1.5" markerEnd="url(#arrow)" />

      <rect x={bx} y="42" width="478" height="30" rx="15" fill={accent} />
      <text x={bx + 239} y="62" textAnchor="middle" fontSize="13.5" fontWeight="700" fill={bg}>Quantization: fewer bytes per weight</text>
      {q.map((b, i) => (
        <TextBox key={i} x={small(i)} y={82} w={bw} h={62} lines={b.lines} size={12} rx={6} />
      ))}
      <rect x={bx} y="154" width="478" height="62" rx="6" fill={tint} stroke={ink} strokeWidth="1.3" />
      <text x={bx + 10} y="172" fontSize="12" fontWeight="700" fill={ink}>measured (parts 5 and 6)</text>
      <text x={bx + 10} y="189" fontSize="12" fill={ink}>{`4-bit: ${f2(weightsGB4)} GB instead of ${f2(weightsGB16)} GB; perplexity ${f3(ppl4)} vs ${f3(ppl16)};`}</text>
      <text x={bx + 10} y="205" fontSize="12" fill={ink}>{`${f2(graph4)} ms vs ${f2(graph16)} ms from a graph; hand loop ${f2(eager4)} ms vs ${f2(eager16)} ms`}</text>

      <rect x={bx} y="256" width="478" height="30" rx="15" fill={accent} />
      <text x={bx + 239} y="276" textAnchor="middle" fontSize="13.5" fontWeight="700" fill={bg}>Speculative decoding: more tokens per read</text>
      {s.map((b, i) => (
        <TextBox key={i} x={bx + i * 244} y={296} w={234} h={50} lines={b.lines.length === 3 ? [b.lines[0], `${b.lines[1]} ${b.lines[2]}`] : [b.lines[0], b.lines[1]]} size={12} rx={6} />
      ))}
      <rect x={bx} y="356" width="478" height="62" rx="6" fill={tint} stroke={ink} strokeWidth="1.3" />
      <text x={bx + 10} y="374" fontSize="12" fontWeight="700" fill={ink}>measured (part 8)</text>
      <text x={bx + 10} y="391" fontSize="12" fill={ink}>{`alpha about ${alpha.toFixed(2)}; ${bestGraphSpeedup.toFixed(2)} x best average (from CUDA graphs);`}</text>
      <text x={bx + 10} y="407" fontSize="12" fill={ink}>{`eager loop ${eagerSpeedupMin.toFixed(2)} to ${eagerSpeedupMax.toFixed(2)} x: slower than plain decoding`}</text>

      {/* shared band */}
      <rect x="20" y="436" width="720" height="46" rx="8" fill={bg} stroke={ink} strokeWidth="1.4" strokeDasharray="5 3" />
      <text x="380" y="455" textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>Both pay off only while the step is memory-bound</text>
      <text x="380" y="472" textAnchor="middle" fontSize="11.5" fill={ink}>quantization needs a kernel that reads the packed bytes; speculation needs a verification pass that costs one step</text>
    </svg>
  );
}
