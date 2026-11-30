export default function Ch1101AtAGlance() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const cards = [
    {
      x: 20,
      y: 58,
      title: 'Weighted sum',
      sub: 'z = w1·x1 + w2·x2 + b',
      isMono: true,
    },
    {
      x: 494,
      y: 58,
      title: 'Sigmoid',
      sub: 'squashes z into 0 … 1',
      isMono: false,
    },
    {
      x: 20,
      y: 184,
      title: 'A loss',
      sub: 'scores how wrong it is',
      isMono: false,
    },
    {
      x: 494,
      y: 184,
      title: 'Learning',
      sub: 'nudge every weight downhill',
      isMono: false,
    },
  ];

  return (
    <svg
      viewBox="0 0 760 284"
      role="img"
      aria-label="Chapter 1.1 at a glance: one neuron computes a weighted sum, applies sigmoid, measures error with a loss, and learns by nudging weights downhill"
      fontSize="13"
    >
      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        At a glance: one neuron predicts, scores itself and learns
      </text>

      <g stroke={edge} strokeWidth="1.25" fill="none">
        <line x1="292" y1="140" x2="266" y2="112" />
        <line x1="468" y1="140" x2="494" y2="112" />
        <line x1="292" y1="180" x2="266" y2="208" />
        <line x1="468" y1="180" x2="494" y2="208" />
      </g>

      <g>
        <rect
          x="292"
          y="122"
          width="176"
          height="74"
          rx="10"
          fill={accent}
          fillOpacity="0.1"
          stroke={accent}
          strokeWidth="2"
        />
        <text
          x="380"
          y="154"
          textAnchor="middle"
          fontSize="14"
          fontWeight="600"
          fill={ink}
        >
          One neuron
        </text>
        <text x="380" y="176" textAnchor="middle" fontSize="11.5" fill={quiet}>
          inputs → probability
        </text>
      </g>

      {cards.map((c) => (
        <g key={c.title}>
          <rect
            x={c.x}
            y={c.y}
            width="246"
            height="76"
            rx="8"
            fill="none"
            stroke={edge}
            strokeWidth="1.25"
          />
          <text
            x={c.x + 16}
            y={c.y + 30}
            fontSize="13.5"
            fontWeight="600"
            fill={ink}
          >
            {c.title}
          </text>
          <text
            x={c.x + 16}
            y={c.y + 54}
            fontSize="12"
            fontFamily={c.isMono ? mono : undefined}
            fill={quiet}
          >
            {c.sub}
          </text>
        </g>
      ))}
    </svg>
  );
}
