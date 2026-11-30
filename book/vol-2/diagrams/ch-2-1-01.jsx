export default function Ch2101AtAGlance() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // Pipeline boxes, left to right. Lines are separate <text> rows so nothing overflows a box.
  const boxY = 58;
  const boxH = 78;
  const boxes = [
    { x: 20, w: 84, lines: ['text'], bold: true },
    { x: 122, w: 150, lines: ['UTF-8 bytes', '(256 possible values)'], note: ['nothing is ever unknown'] },
    {
      x: 290,
      w: 176,
      lines: ['byte-pair merges', '(most frequent pair first)'],
      note: ['vocabulary size = 256 +', 'merges + 1 special token'],
      hot: true,
    },
    { x: 484, w: 146, lines: ['token IDs', '(lab: 757 entries,', 'GPT-2: 50,257)'], note: ['frozen with the model'] },
  ];
  const mid = (b) => b.x + b.w / 2;
  const mergesBox = boxes[2];

  const consequences = [
    { x: 20, title: 'Sequence length', lines: ['more merges, shorter sequences,', 'bigger vocabulary'] },
    { x: 264, title: 'Language', lines: ['the same content costs 2.06× the', 'tokens in Indonesian under GPT-2'] },
    { x: 508, title: 'Quirks', lines: ['letters, digits and spaces are', 'cut at token boundaries'] },
  ];
  const consY = 256;
  const consH = 84;
  const tieY = 190; // where the thin lines end, just under the pipeline notes

  return (
    <svg
      viewBox="0 0 760 360"
      role="img"
      aria-label="Chapter 2.1 at a glance: text becomes UTF-8 bytes, byte-pair merges join the most frequent pairs, and the result is token IDs (the lab has 757 entries, GPT-2 has 50,257), which Chapter 2.2 turns into vectors. Three consequences: sequence length comes from the merges, language cost comes from the merges and the training text (2.06 times the tokens for Indonesian under GPT-2), and quirks come from how IDs cut letters, digits and spaces"
      fontSize="13"
    >
      <defs>
        <marker
          id="glance-arrow"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
      </defs>

      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        Ch 2.1 at a glance: from text to integer IDs
      </text>

      {/* Arrows between pipeline boxes */}
      <g fill="none" stroke={edge} strokeWidth="1.4">
        <path d="M104 97H120" markerEnd="url(#glance-arrow)" />
        <path d="M272 97H288" markerEnd="url(#glance-arrow)" />
        <path d="M466 97H482" markerEnd="url(#glance-arrow)" />
        <path d="M630 97H646" markerEnd="url(#glance-arrow)" />
      </g>

      {/* Pipeline boxes */}
      {boxes.map((b) => {
        const n = b.lines.length;
        const y0 = boxY + boxH / 2 - ((n - 1) * 17) / 2 + 4.5;
        return (
          <g key={b.x}>
            <rect
              x={b.x}
              y={boxY}
              width={b.w}
              height={boxH}
              rx="8"
              fill={b.hot ? accent : surface}
              fillOpacity={b.hot ? 0.09 : 1}
              stroke={b.hot ? accent : edge}
              strokeWidth={b.hot ? 1.8 : 1.25}
            />
            {b.lines.map((line, i) => (
              <text
                key={line}
                x={mid(b)}
                y={y0 + i * 17}
                textAnchor="middle"
                fontSize={b.bold || i === 0 ? 13.5 : 11.5}
                fontWeight={b.bold || i === 0 ? 600 : 400}
                fill={b.bold || i === 0 ? ink : quiet}
              >
                {line}
              </text>
            ))}
            {b.note &&
              b.note.map((line, i) => (
                <text
                  key={line}
                  x={mid(b)}
                  y={boxY + boxH + 20 + i * 15}
                  textAnchor="middle"
                  fontSize="11.5"
                  fontStyle="italic"
                  fill={quiet}
                >
                  {line}
                </text>
              ))}
          </g>
        );
      })}

      {/* Next chapter: dashed box */}
      <rect
        x="648"
        y={boxY}
        width="92"
        height={boxH}
        rx="8"
        fill={bg}
        stroke={edge}
        strokeWidth="1.25"
        strokeDasharray="5 3"
      />
      <text x="694" y={boxY + 34} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        Ch 2.2:
      </text>
      <text x="694" y={boxY + 52} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        ID → vector
      </text>

      {/* Where each consequence comes from: thin lines up to the pipeline note */}
      <g fill="none" stroke={edge} strokeWidth="1.2">
        <path d={`M${consequences[0].x + 116} ${consY}V222H${mid(mergesBox) - 26}V${tieY}`} />
        <path d={`M${consequences[1].x + 116} ${consY}V${tieY}`} />
        <path d={`M${consequences[2].x + 92} ${consY}V${tieY}`} />
      </g>
      <g fill={edge}>
        <circle cx={mid(mergesBox) - 26} cy={tieY} r="3" />
        <circle cx={consequences[1].x + 116} cy={tieY} r="3" />
        <circle cx={consequences[2].x + 92} cy={tieY} r="3" />
      </g>
      <text x={consequences[1].x + 124} y="226" fontSize="11.5" fill={quiet}>
        and the training text
      </text>

      <text x="20" y="244" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={ink}>
        CONSEQUENCES
      </text>

      {/* Consequence boxes */}
      {consequences.map((c) => (
        <g key={c.title}>
          <rect x={c.x} y={consY} width="232" height={consH} rx="8" fill={bg} stroke={edge} strokeWidth="1.25" />
          <text x={c.x + 14} y={consY + 26} fontSize="13.5" fontWeight="600" fill={ink}>
            {c.title}
          </text>
          {c.lines.map((line, i) => (
            <text key={line} x={c.x + 14} y={consY + 48 + i * 17} fontSize="11.5" fill={quiet}>
              {line}
            </text>
          ))}
        </g>
      ))}
    </svg>
  );
}
