export default function Ch0101AtAGlance() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const tint = 'var(--cds-chart-reference-tint)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const cards = [
    {
      x: 20,
      y: 56,
      title: 'Text becomes numbers',
      sub: 'tokens, embeddings',
      vol: 'Vol 2',
      volW: 54,
    },
    {
      x: 492,
      y: 56,
      title: 'A transformer reads the context',
      sub: 'attention',
      vol: 'Vol 3',
      volW: 54,
    },
    {
      x: 20,
      y: 192,
      title: 'Learned from data',
      sub: 'loss, gradients, training',
      vol: 'Vol 1 · 5',
      volW: 78,
    },
    {
      x: 492,
      y: 192,
      title: 'Runs on GPUs',
      sub: 'matrix multiplies, memory',
      vol: 'Vol 4 · 6 · 7',
      volW: 102,
    },
  ];

  return (
    <svg
      viewBox="0 0 760 304"
      role="img"
      aria-label="At a glance: a large language model predicts the next token using four core ideas across volumes 1 to 7"
      fontSize="13"
    >
      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        At a glance: four ideas behind every next-token prediction
      </text>

      <g stroke={edge} strokeWidth="1.25" fill="none">
        <line x1="286" y1="146" x2="268" y2="118" />
        <line x1="474" y1="146" x2="492" y2="118" />
        <line x1="286" y1="186" x2="268" y2="216" />
        <line x1="474" y1="186" x2="492" y2="216" />
      </g>

      <g>
        <rect
          x="286"
          y="128"
          width="188"
          height="76"
          rx="10"
          fill={accent}
          fillOpacity="0.1"
          stroke={accent}
          strokeWidth="2"
        />
        <text
          x="380"
          y="160"
          textAnchor="middle"
          fontSize="14"
          fontWeight="600"
          fill={ink}
        >
          A large language model
        </text>
        <text
          x="380"
          y="182"
          textAnchor="middle"
          fontSize="11.5"
          fill={quiet}
        >
          predicts the next token
        </text>
      </g>

      {cards.map((c) => (
        <g key={c.title}>
          <rect
            x={c.x}
            y={c.y}
            width="248"
            height="92"
            rx="8"
            fill="none"
            stroke={edge}
            strokeWidth="1.25"
          />
          <text
            x={c.x + 14}
            y={c.y + 26}
            fontSize="13"
            fontWeight="600"
            fill={ink}
          >
            {c.title}
          </text>
          <text
            x={c.x + 14}
            y={c.y + 46}
            fontSize="11.5"
            fill={quiet}
          >
            {c.sub}
          </text>
          <rect
            x={c.x + 14}
            y={c.y + 58}
            width={c.volW}
            height="22"
            rx="4"
            fill={tint}
            stroke={edge}
            strokeWidth="0.9"
          />
          <text
            x={c.x + 14 + c.volW / 2}
            y={c.y + 73}
            textAnchor="middle"
            fontSize="11.5"
            fontFamily={mono}
            fill={ink}
          >
            {c.vol}
          </text>
        </g>
      ))}
    </svg>
  );
}
