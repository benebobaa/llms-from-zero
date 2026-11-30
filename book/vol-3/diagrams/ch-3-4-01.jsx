// Ch 3.4 at a glance. Every number comes from ch-3-4-01.props.json (data/make-props.py, from the Lab 3.3 config and the
// Lab 3.4 CSVs); none is typed here.
import { C, halo, wrap, Lines } from './kit-3-4.jsx';

export default function Ch3401AtAGlance({ model, attention, repeat, probe, lens, ablation }) {
  const { edge, accent, ink, quiet, bg, surface, border } = C;

  const boxes = [
    {
      title: 'attention patterns',
      question: '"where does each head look?"',
      number: `${attention.prevOver} of ${attention.nHeads} heads have previous-token score >\u00a00.2`,
      warning: 'one story is an anecdote',
    },
    {
      title: 'repeated random tokens',
      question: '"does it copy [A][B] ... [A] -> [B]?"',
      number: `second copy ${repeat.second} vs first copy ${repeat.first}`,
      warning: `needs a control: fresh second half ${repeat.controlSecond} vs ${repeat.controlFirst}`,
    },
    {
      title: 'linear probes',
      question: '"which layer holds a property?"',
      number: `inside a quote: ${probe.embedding} at the embedding -> ${probe.block4} after block 4`,
      warning: `shuffled labels ${probe.shuffled}; probes can fit anything`,
    },
    {
      title: 'logit lens',
      question: '"what would the model predict if it stopped here?"',
      number: `lens loss ${lens.block1} after block 1 -> ${lens.block4} after block 4`,
      warning: 'a reading, not an explanation',
    },
  ];

  const bw = 171;
  const gap = 12;
  const bx = (i) => 20 + i * (bw + gap);
  const by = 150;
  const bh = 232;
  const cx = (i) => bx(i) + bw / 2;
  const busTop = 127;
  const busBottom = 404;

  return (
    <svg
      viewBox="0 0 760 508"
      role="img"
      aria-label={`Ch 3.4 at a glance. The trained TinyGPT of Ch 3.3 (${model.layers} layers by ${model.heads} heads, d = ${model.d}, ${model.params} weights, validation loss ${model.valLoss}) is examined with four instruments: attention patterns (${attention.prevOver} of ${attention.nHeads} heads have a previous-token score above 0.2; one story is an anecdote), a repeated-random-token test (second copy ${repeat.second} against first copy ${repeat.first}; the control with a fresh second half gives ${repeat.controlSecond} against ${repeat.controlFirst}), linear probes (inside a quote: ${probe.embedding} at the embedding to ${probe.block4} after block 4; shuffled labels give ${probe.shuffled}) and the logit lens (lens loss ${lens.block1} after block 1 to ${lens.block4} after block 4). A fifth box, ablation, removes a head and measures the loss (${ablation.head}: ${ablation.delta}) and tests the story each instrument tells. Every number is measured on this one model.`}
      fontSize="13"
    >
      <title>Ch 3.4 at a glance: four instruments and the ablation that tests them</title>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Four instruments for looking inside one model, and one test for their stories
      </text>

      {/* the model */}
      <rect x="70" y="46" width="620" height="58" rx="10" fill={surface} stroke={edge} strokeWidth="1.5" />
      <text x="380" y="70" textAnchor="middle" fontSize="14" fontWeight="700" fill={ink}>
        TinyGPT (Ch 3.3)
      </text>
      <text x="380" y="91" textAnchor="middle" fontSize="13" fill={ink}>
        {`${model.layers} layers × ${model.heads} heads, d = ${model.d}, ${model.params} weights, validation loss ${model.valLoss}`}
      </text>

      {/* model -> instruments */}
      <g stroke={edge} strokeWidth="1.4" fill="none">
        <line x1="380" y1="104" x2="380" y2={busTop} />
        <line x1={cx(0)} y1={busTop} x2={cx(3)} y2={busTop} />
        {boxes.map((_, i) => (
          <line key={i} x1={cx(i)} y1={busTop} x2={cx(i)} y2={by} />
        ))}
      </g>

      {/* instruments */}
      {boxes.map((b, i) => {
        const t = wrap(b.title, 19);
        const q = wrap(b.question, 24);
        const n = wrap(b.number, 23);
        const w = wrap(b.warning, 22);
        const qy = by + 62;
        const ny = qy + q.length * 15 + 14;
        return (
          <g key={b.title}>
            <rect x={bx(i)} y={by} width={bw} height={bh} rx="9" fill={bg} stroke={edge} strokeWidth="1.4" />
            <Lines x={bx(i) + 12} y={by + 24} lines={t} lh={16} size="14" weight="700" fill={ink} />
            <Lines x={bx(i) + 12} y={qy} lines={q} fill={quiet} style="italic" size="12" />
            <Lines x={bx(i) + 12} y={ny} lines={n} fill={ink} weight="600" size="12.5" />
            <rect
              x={bx(i) + 8}
              y={by + bh - 62}
              width={bw - 16}
              height="54"
              rx="6"
              fill={surface}
              stroke={C.cat3}
              strokeWidth="1.1"
              strokeDasharray="4 3"
            />
            <Lines x={bx(i) + 16} y={by + bh - 43} lines={w} fill={quiet} size="12" />
          </g>
        );
      })}

      {/* ablation: the intervention */}
      <g stroke={accent} strokeWidth="1.6" fill="none" strokeDasharray="6 3.5">
        {boxes.map((_, i) => (
          <line key={i} x1={cx(i)} y1={by + bh} x2={cx(i)} y2={busBottom} />
        ))}
        <line x1={cx(0)} y1={busBottom} x2={cx(3)} y2={busBottom} />
        <line x1="380" y1={busBottom} x2="380" y2="426" />
      </g>
      <text x="392" y="418" fontSize="12" fontStyle="italic" fill={ink} style={halo}>
        the intervention that tests the story
      </text>
      <rect x="150" y="426" width="460" height="52" rx="9" fill={accent} stroke={accent} strokeWidth="1.5" />
      <text x="380" y="448" textAnchor="middle" fontSize="14" fontWeight="700" fill={bg}>
        ablation: remove a head, measure the loss
      </text>
      <text x="380" y="467" textAnchor="middle" fontSize="13" fill={bg}>
        {`(${ablation.head}: ${ablation.delta})`}
      </text>

      <text x="20" y="498" fontSize="12" fill={quiet}>
        every number: this one model
      </text>
    </svg>
  );
}
