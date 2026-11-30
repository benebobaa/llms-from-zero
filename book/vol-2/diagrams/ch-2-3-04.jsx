export default function Ch2304LossToPerplexity() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const left = 56;
  const right = 704;
  const w = right - left;
  const toX = (loss) => left + (loss / 11) * w;

  const yTop = 128;
  const yBot = 218;

  const points = [
    { loss: 0.347, lossStr: '0.347', ppl: '1.41', anchor: 'start', dx: 0 },
    { loss: 2.0, lossStr: '2.0', ppl: '7.4', anchor: 'middle', dx: 0 },
    { loss: 3.0, lossStr: '3.0', ppl: '20.1', anchor: 'middle', dx: 0 },
    { loss: 10.825, lossStr: '10.825', ppl: '50,257', anchor: 'end', dx: 0 },
  ];

  const ticks = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

  return (
    <svg
      viewBox="0 0 760 296"
      role="img"
      aria-label="From loss to perplexity: two aligned horizontal number lines. The top line shows average loss (natural log) from 0 to 11, with training moving left, marking 0.347 (our example if ' time' was true), 2.0, 3.0, and 10.825 (untrained model, uniform over GPT-2's 50,257 tokens, log 50,257). Directly beneath each mark, the bottom line shows perplexity e^loss (effective choices): 1.41, 7.4, 20.1, and 50,257. Compare perplexities only between models sharing a tokenizer."
      fontSize="13"
    >
      <defs>
        <marker
          id="c2304-arrow"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        From loss to perplexity: every drop of 1 in loss divides effective choices by e ≈ 2.72
      </text>

      {/* Training direction arrow along top */}
      <line x1={toX(9.2)} y1="62" x2={toX(3.8)} y2="62" stroke={accent} strokeWidth="2" markerEnd="url(#c2304-arrow)" />
      <text x={toX(6.5)} y="54" textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
        training moves this way
      </text>

      {/* Top line label */}
      <text x={left} y={yTop - 22} fontSize="12" fontWeight="700" fill={ink}>
        average loss (natural log)
      </text>

      {/* Top number line */}
      <line x1={left} y1={yTop} x2={right} y2={yTop} stroke={edge} strokeWidth="1.8" />
      {ticks.map((t) => (
        <g key={`top-${t}`}>
          <line x1={toX(t)} y1={yTop - 5} x2={toX(t)} y2={yTop + 5} stroke={edge} strokeWidth="1.1" />
          <text x={toX(t)} y={yTop - 10} textAnchor="middle" fontSize="10" fontFamily={mono} fill={quiet}>
            {t}
          </text>
        </g>
      ))}

      {/* Bottom line label */}
      <text x={left} y={yBot - 14} fontSize="12" fontWeight="700" fill={ink}>
        perplexity = e^loss · effective choices
      </text>

      {/* Bottom number line */}
      <line x1={left} y1={yBot} x2={right} y2={yBot} stroke={edge} strokeWidth="1.8" />

      {/* Vertical connectors + marked points */}
      {points.map((pt, i) => {
        const x = toX(pt.loss);
        const hot = i === 0 || i === 3;
        return (
          <g key={`pt-${pt.loss}`}>
            <line
              x1={x}
              y1={yTop + 6}
              x2={x}
              y2={yBot - 6}
              stroke={hot ? accent : cat2}
              strokeWidth={hot ? 1.6 : 1.2}
              strokeDasharray="3 3"
            />
            <circle cx={x} cy={yTop} r={hot ? 5.5 : 4.5} fill={hot ? accent : cat2} stroke={bg} strokeWidth="1.5" />
            <circle cx={x} cy={yBot} r={hot ? 5.5 : 4.5} fill={hot ? accent : cat2} stroke={bg} strokeWidth="1.5" />

            {/* Loss value just below top dot */}
            <text
              x={x + (i === 0 ? 4 : i === 3 ? -4 : 0)}
              y={yTop + 21}
              textAnchor={pt.anchor}
              fontSize="12"
              fontFamily={mono}
              fontWeight="700"
              fill={ink}
            >
              {pt.lossStr}
            </text>

            {/* Perplexity value below bottom dot */}
            <text
              x={x + (i === 0 ? 4 : i === 3 ? -4 : 0)}
              y={yBot + 22}
              textAnchor={pt.anchor}
              fontSize="12.5"
              fontFamily={mono}
              fontWeight="700"
              fill={ink}
            >
              {pt.ppl}
            </text>
          </g>
        );
      })}

      {/* Special annotations for 0.347 and 10.825 */}
      <line x1={toX(0.347)} y1={yTop - 7} x2={toX(0.347)} y2={88} stroke={accent} strokeWidth="1.2" />
      <text x={toX(0.347)} y="82" textAnchor="start" fontSize="11" fontWeight="600" fill={ink}>
        our example if &quot; time&quot; was true
      </text>

      <line x1={toX(10.825)} y1={yTop - 7} x2={toX(10.825)} y2={88} stroke={accent} strokeWidth="1.2" />
      <text x={toX(10.825)} y="74" textAnchor="end" fontSize="11" fontWeight="600" fill={ink}>
        untrained model, uniform over
      </text>
      <text x={toX(10.825)} y="88" textAnchor="end" fontSize="11" fill={quiet}>
        GPT-2&apos;s 50,257 tokens (log 50,257)
      </text>

      {/* Footer note */}
      <text x="20" y="280" fontSize="11.5" fill={quiet}>
        compare perplexities only between models sharing a tokenizer
      </text>
    </svg>
  );
}
