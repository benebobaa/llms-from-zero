export default function Ch1201AtAGlance() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const cards = [
    {
      x: 20,
      y: 58,
      title: 'The derivative',
      sub: 'a local slope: rise over run',
      isMono: false,
    },
    {
      x: 494,
      y: 58,
      title: 'The chain rule',
      sub: 'multiply slopes along a path',
      isMono: false,
    },
    {
      x: 20,
      y: 184,
      title: 'A computational graph',
      sub: 'forward once, then backward once',
      isMono: false,
    },
    {
      x: 494,
      y: 184,
      title: 'Gradients add',
      sub: 'a value used twice: += each branch',
      isMono: false,
    },
  ];

  return (
    <svg
      viewBox="0 0 760 284"
      role="img"
      aria-label="Chapter 1.2 at a glance: backpropagation combines the derivative as a local slope, the chain rule that multiplies slopes along a path, a computational graph run forward once and backward once, and the rule that gradients add where a value is used twice"
      fontSize="13"
    >
      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        At a glance: every weight's slope from one backward pass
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
          y="150"
          textAnchor="middle"
          fontSize="14"
          fontWeight="600"
          fill={ink}
        >
          Backpropagation
        </text>
        <text x="380" y="170" textAnchor="middle" fontSize="11.5" fill={quiet}>
          all gradients, one pass
        </text>
        <text x="380" y="186" textAnchor="middle" fontSize="11.5" fill={quiet}>
          checked by nudging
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
