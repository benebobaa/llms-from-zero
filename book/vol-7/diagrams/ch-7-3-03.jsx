// Ch 7.3, part 2: scoring the options of one question by log-likelihood. The item and the three accuracies come from
// ch-7-3-03.props.json (data/make-props.py, from items.csv and mc-accuracy.csv). The worked example is arithmetic on
// made-up log-probabilities and says so; token counts per option are schematic.
import { C, mono, pct1, Card, ArrowDefs } from './kit.jsx';

export default function Ch7303LogLikelihood({ itemId, question, options = [], rules, items }) {
  const { edge, accent, ink, quiet, bg, surface } = C;
  const rowY = (i) => 132 + i * 50;
  const colX = (i) => 346 + i * 98;
  const heads = [['sum'], ['per token', '= sum / tokens'], ['per byte', '= sum / bytes']];
  const cells = ['Σ log p', 'Σ ÷ n tokens', 'Σ ÷ n bytes'];
  const nTok = (o) => (o.split(' ').pop().length > 6 ? 3 : 2); // schematic
  const r = (k) => `${rules[k].correct} right (${pct1(rules[k].accuracy)} %)`;
  const measured = `sum ${r('sum')}, per token ${rules.token.correct} (${pct1(rules.token.accuracy)} %), per byte ${rules.byte.correct} (${pct1(rules.byte.accuracy)} %)`;

  return (
    <svg
      viewBox="0 0 760 514"
      role="img"
      aria-label={`Scoring four options by log-likelihood: one forward pass per option; the model's answer is the option with the best length-normalised sum of log-probabilities. The prompt is "Question: ${question} Answer:" (item ${itemId}) and the options are ${options.join(', ')}. For each option the model reads prompt plus option and the log-probabilities of the option's own tokens are added into a sum, divided by the tokens into a per-token mean, or divided by the bytes into a per-byte score; the argmax is the answer. A worked example with made-up numbers: option A has 2 tokens at minus 1.5 each, sum minus 3.0, mean minus 1.5; option B has 6 tokens at minus 0.8, sum minus 4.8, mean minus 0.8; the sum picks A and the mean picks B. Measured on the same model and the same ${items} questions: ${measured}`}
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="24" fontSize="15" fontWeight="600" fill={ink}>
        One forward pass per option; the best length-normalised score is the answer
      </text>

      {/* prompt */}
      <rect x="20" y="38" width="440" height="50" rx="8" fill={surface} stroke={edge} strokeWidth="1.3" />
      <text x="32" y="59" fontSize="12" fontFamily={mono} fill={ink}>{`Question: ${question}`}</text>
      <text x="32" y="77" fontSize="12" fontFamily={mono} fill={ink}>Answer:</text>
      <text x="474" y="67" fontSize="11.5" fill={quiet}>{`the prompt (real item ${itemId})`}</text>

      {/* headers */}
      <text x="176" y="108" fontSize="12" fontWeight="600" fill={ink}>prompt + option, as tokens</text>
      <text x="176" y="122" fontSize="11.5" fill={quiet}>(schematic: token counts not exact)</text>
      {heads.map((h, i) => (
        <g key={i}>
          <text x={colX(i) + 45} y={h.length === 1 ? 122 : 108} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>{h[0]}</text>
          {h[1] && <text x={colX(i) + 45} y="122" textAnchor="middle" fontSize="11.5" fill={quiet}>{h[1]}</text>}
        </g>
      ))}

      {/* rows */}
      {options.map((o, i) => {
        const y = rowY(i);
        const nt = nTok(o);
        return (
          <g key={i}>
            <text x="20" y={y + 18} fontSize="11.5" fontFamily={mono} fill={ink}>{`prompt + \` ${o}\``}</text>
            <rect x="176" y={y + 3} width="50" height="22" rx="4" fill={surface} stroke={edge} strokeWidth="1.1" />
            <text x="201" y={y + 18} textAnchor="middle" fontSize="11.5" fill={quiet}>prompt</text>
            {Array.from({ length: nt }).map((_, k) => (
              <g key={k}>
                <rect x={230 + k * 37} y={y + 3} width="34" height="22" rx="4" fill={bg} stroke={ink} strokeWidth="1.3" />
                <text x={230 + k * 37 + 17} y={y + 38} textAnchor="middle" fontSize="11.5" fill={ink}>log p</text>
              </g>
            ))}
            {cells.map((c, k) => (
              <g key={k}>
                <rect x={colX(k)} y={y + 4} width="90" height="26" rx="5" fill={bg} stroke={edge} strokeWidth="1.2" />
                <text x={colX(k) + 45} y={y + 21} textAnchor="middle" fontSize="11.5" fill={ink}>{c}</text>
              </g>
            ))}
            <line x1="632" y1={y + 17} x2="650" y2={y + 17} stroke={edge} strokeWidth="1.3" />
          </g>
        );
      })}
      <line x1="650" y1={rowY(0) + 17} x2="650" y2={rowY(3) + 17} stroke={edge} strokeWidth="1.4" />
      <path d={`M650 ${(rowY(0) + rowY(3)) / 2 + 17}H657`} stroke={edge} strokeWidth="1.5" fill="none" markerEnd="url(#arrow)" />
      <Card x={658} y={(rowY(0) + rowY(3)) / 2 - 8} w={92} h={50} lines={['argmax', '= the model’s', 'answer']} size={11.5} stroke={accent} sw={1.9} fill={surface} />

      {/* worked example */}
      <rect x="20" y="346" width="720" height="96" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" strokeDasharray="5 3" />
      <text x="32" y="366" fontSize="12.5" fontWeight="700" fill={ink}>illustration, made-up log-probabilities</text>
      <text x="32" y="390" fontSize="12" fill={ink}><tspan fontWeight="700">A: </tspan>2 tokens at -1.5 each, sum -3.0, mean -1.5</text>
      <text x="32" y="412" fontSize="12" fill={ink}><tspan fontWeight="700">B: </tspan>6 tokens at -0.8 each, sum -4.8, mean -0.8</text>
      <text x="420" y="390" fontSize="12" fontWeight="700" fill={ink}>Sum picks A (-3.0 is above -4.8).</text>
      <text x="420" y="412" fontSize="12" fontWeight="700" fill={ink}>Mean picks B (-0.8 is above -1.5).</text>
      <text x="32" y="432" fontSize="11.5" fill={quiet}>a longer option is penalised for being long, not for being wrong</text>

      {/* measured */}
      <text x="20" y="466" fontSize="12.5" fontWeight="600" fill={ink}>{`measured: same model (Qwen2.5-1.5B-Instruct, 16-bit), same ${items} questions`}</text>
      <rect x="20" y="474" width="720" height="30" rx="8" fill={surface} stroke={edge} strokeWidth="1.2" />
      <text x="32" y="494" fontSize="12" fill={ink}>{measured}</text>
    </svg>
  );
}
