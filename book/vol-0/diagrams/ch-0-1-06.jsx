export default function Ch0106BookRoad() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const row1 = [
    { x: 24, w: 126, num: 'Vol 0', title: 'The map', accented: true },
    { x: 192, w: 162, num: 'Vol 1', title: 'Neural networks', accented: false },
    { x: 374, w: 162, num: 'Vol 2', title: 'Language as numbers', accented: false },
    { x: 556, w: 162, num: 'Vol 3', title: 'The transformer', accented: false },
  ];

  const row2 = [
    { x: 38, w: 146, num: 'Vol 4', title: 'Why GPUs', accented: true },
    { x: 240, w: 148, num: 'Vol 5', title: 'Training', accented: false },
    { x: 406, w: 148, num: 'Vol 6', title: 'Inference', accented: false },
    { x: 572, w: 148, num: 'Vol 7', title: 'Serving', accented: false },
  ];

  const drawStation = (s, y) => (
    <g key={s.num}>
      <rect
        x={s.x}
        y={y}
        width={s.w}
        height="64"
        rx="8"
        fill={s.accented ? accent : bg}
        fillOpacity={s.accented ? 0.1 : 1}
        stroke={s.accented ? accent : edge}
        strokeWidth={s.accented ? 1.75 : 1.25}
      />
      <text
        x={s.x + s.w / 2}
        y={y + 25}
        textAnchor="middle"
        fontSize="11.5"
        fontFamily={mono}
        fontWeight="600"
        fill={quiet}
      >
        {s.num}
      </text>
      <text
        x={s.x + s.w / 2}
        y={y + 47}
        textAnchor="middle"
        fontSize="12.5"
        fontWeight="600"
        fill={ink}
      >
        {s.title}
      </text>
    </g>
  );

  return (
    <svg
      viewBox="0 0 760 308"
      role="img"
      aria-label="The road through this book: eight volumes from Vol 0 The map through The Model (Vol 1 to 3), The Machine (Vol 4), and At Scale (Vol 5 to 7)"
      fontSize="13"
    >
      <defs>
        <marker
          id="road-arrow"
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

      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        The road through this book
      </text>

      {/* Band 1: THE MODEL */}
      <rect
        x="176"
        y="50"
        width="560"
        height="108"
        rx="10"
        fill={surface}
        stroke={edge}
        strokeWidth="1.15"
        strokeDasharray="4 3"
      />
      <text
        x="192"
        y="70"
        fontSize="11.5"
        fontFamily={mono}
        fontWeight="600"
        letterSpacing="0.08em"
        fill={quiet}
      >
        THE MODEL
      </text>

      {/* Band 2: THE MACHINE */}
      <rect
        x="24"
        y="186"
        width="174"
        height="108"
        rx="10"
        fill={surface}
        stroke={accent}
        strokeWidth="1.25"
        strokeDasharray="4 3"
      />
      <text
        x="38"
        y="206"
        fontSize="11.5"
        fontFamily={mono}
        fontWeight="600"
        letterSpacing="0.08em"
        fill={ink}
      >
        THE MACHINE
      </text>

      {/* Band 3: AT SCALE */}
      <rect
        x="224"
        y="186"
        width="512"
        height="108"
        rx="10"
        fill={surface}
        stroke={edge}
        strokeWidth="1.15"
        strokeDasharray="4 3"
      />
      <text
        x="240"
        y="206"
        fontSize="11.5"
        fontFamily={mono}
        fontWeight="600"
        letterSpacing="0.08em"
        fill={quiet}
      >
        AT SCALE
      </text>

      {/* Path arrows connecting stations Vol 0 -> Vol 7 */}
      <g fill="none" stroke={accent} strokeWidth="1.5">
        <path d="M150 114H190" markerEnd="url(#road-arrow)" />
        <path d="M354 114H372" markerEnd="url(#road-arrow)" />
        <path d="M536 114H554" markerEnd="url(#road-arrow)" />
        {/* Step down from Vol 3 to Vol 4 */}
        <path d="M637 146V172H111V216" markerEnd="url(#road-arrow)" />
        <path d="M184 250H238" markerEnd="url(#road-arrow)" />
        <path d="M388 250H404" markerEnd="url(#road-arrow)" />
        <path d="M554 250H570" markerEnd="url(#road-arrow)" />
      </g>

      {/* Station boxes */}
      {row1.map((s) => drawStation(s, 82))}
      {row2.map((s) => drawStation(s, 218))}
    </svg>
  );
}
