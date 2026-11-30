export default function Ch2201AtAGlance() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const top = 84;
  const h = 64;
  const mid = top + h / 2;
  // x, width, title, sub line, emphasised
  const boxes = [
    { x: 20, w: 112, a: 'token ID', b: '2576 = " girl"', mono: true },
    { x: 176, w: 116, a: 'embedding table', b: 'E [V, d]', hot: true },
    { x: 316, w: 76, a: 'vector', b: '[d]' },
    { x: 416, w: 84, a: 'layers', b: '(Ch 1.3)' },
    { x: 524, w: 76, a: 'logits', b: '[V]' },
    { x: 624, w: 116, a: 'softmax and loss', b: '(Ch 2.3)' },
  ];

  return (
    <svg
      viewBox="0 0 760 262"
      role="img"
      aria-label="Concept map of Ch 2.2: a token ID looks up a row of the embedding table E with shape V by d, giving a vector of length d, which goes through the layers of Ch 1.3 to logits of length V, then softmax and loss of Ch 2.3; a dashed backprop arrow returns from the loss to the table, which is learned like any weight and only the rows read in a step get a gradient; similar tokens get close vectors, and each token has one row whatever the context"
      fontSize="13"
    >
      <defs>
        <marker id="glance-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
        <marker id="glance-arrow-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Ch 2.2 at a glance: a token ID becomes a learned row of numbers
      </text>

      {/* Forward arrows */}
      <g fill="none" stroke={edge} strokeWidth="1.35">
        <path d="M132 116H174" markerEnd="url(#glance-arrow)" />
        <path d="M292 116H314" markerEnd="url(#glance-arrow)" />
        <path d="M392 116H414" markerEnd="url(#glance-arrow)" />
        <path d="M500 116H522" markerEnd="url(#glance-arrow)" />
        <path d="M600 116H622" markerEnd="url(#glance-arrow)" />
      </g>
      <text x="153" y="76" textAnchor="middle" fontSize="11.5" fontStyle="italic" fill={quiet}>
        lookup a row
      </text>

      {boxes.map((b) => (
        <g key={b.a}>
          <rect
            x={b.x}
            y={top}
            width={b.w}
            height={h}
            rx="8"
            fill={b.hot ? accent : surface}
            fillOpacity={b.hot ? 0.09 : 1}
            stroke={b.hot ? accent : edge}
            strokeWidth={b.hot ? 1.9 : 1.25}
          />
          <text x={b.x + b.w / 2} y={mid - 4} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
            {b.a}
          </text>
          <text
            x={b.x + b.w / 2}
            y={mid + 16}
            textAnchor="middle"
            fontSize="12"
            fontFamily={b.mono || b.hot || b.b.startsWith('[') ? mono : undefined}
            fill={quiet}
          >
            {b.b}
          </text>
        </g>
      ))}
      <text x="76" y="166" textAnchor="middle" fontSize="11.5" fill={quiet}>
        an index
      </text>

      {/* Backprop: loss back to the table, over the top */}
      <path
        d="M682 84V54H234V82"
        fill="none"
        stroke={accent}
        strokeWidth="1.5"
        strokeDasharray="6 4"
        markerEnd="url(#glance-arrow-dark)"
      />
      <rect x="432" y="45" width="68" height="18" fill={bg} />
      <text x="466" y="58" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        backprop
      </text>

      {/* Bracket under the table */}
      <path d="M176 160V168H292V160" fill="none" stroke={edge} strokeWidth="1.25" />
      <path d="M234 168V178" fill="none" stroke={edge} strokeWidth="1.25" />
      <g fontSize="11.5" fill={ink} textAnchor="middle">
        <text x="234" y="194">learned like any weight:</text>
        <text x="234" y="210">only the rows read in a step</text>
        <text x="234" y="226">get a gradient</text>
      </g>

      {/* Notes hanging off the vector */}
      <path d="M354 148V192M354 192H374M354 228H374" fill="none" stroke={edge} strokeWidth="1.1" strokeDasharray="3 3" />
      <g>
        <rect x="376" y="176" width="364" height="32" rx="6" fill={bg} stroke={edge} strokeWidth="1.1" />
        <text x="388" y="196" fontSize="11.5" fill={ink}>
          similar tokens → close vectors (cosine, PCA map)
        </text>
        <rect x="376" y="214" width="364" height="32" rx="6" fill={bg} stroke={edge} strokeWidth="1.1" />
        <text x="388" y="234" fontSize="11.5" fill={ink}>
          one row per token, whatever the context (Vol 3 adds context)
        </text>
      </g>
    </svg>
  );
}
