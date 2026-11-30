export default function Lab1101WhatYouWillBuild() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const border = 'var(--cds-border)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const playgrounds = [
    { x: 36, tag: '7a', title: 'over-confident neuron', sub: 'huge weights crash log(0)' },
    { x: 270, tag: '7b', title: 'impatient learner', sub: 'big lr bounces or freezes' },
    { x: 504, tag: '7c', title: 'a pattern no line can draw', sub: 'XOR-like data stays at 0.693' },
  ];

  return (
    <svg
      viewBox="0 0 760 314"
      role="img"
      aria-label="What you will build in Lab 1.1: start from 20 students, build a neuron with hand-set weights, score with a loss, run the learning loop for a loss curve and boundary line, and debug three failure playgrounds 7a, 7b, and 7c"
      fontSize="13"
    >
      <defs>
        <marker
          id="lab1-arrow"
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
        What you will build in Lab 1.1
      </text>

      {/* Pipeline connectors */}
      <g fill="none" stroke={edge} strokeWidth="1.35">
        <path d="M142 100H164" markerEnd="url(#lab1-arrow)" />
        <path d="M302 100H324" markerEnd="url(#lab1-arrow)" />
        <path d="M428 100H450" markerEnd="url(#lab1-arrow)" />
        <path d="M582 100H604" markerEnd="url(#lab1-arrow)" />
        {/* Down arrow from learning loop into failure playgrounds */}
        <path d="M516 146V174" markerEnd="url(#lab1-arrow)" strokeDasharray="4 3" />
      </g>

      {/* Stage 1: 20 students (with table icon) */}
      <g>
        <rect x="20" y="54" width="122" height="92" rx="8" fill={surface} stroke={edge} strokeWidth="1.25" />
        {/* Tiny table icon */}
        <rect x="57" y="66" width="48" height="28" rx="3" fill={bg} stroke={edge} strokeWidth="1.1" />
        <line x1="57" y1="75" x2="105" y2="75" stroke={edge} strokeWidth="1" />
        <line x1="57" y1="84" x2="105" y2="84" stroke={border} strokeWidth="1" />
        <line x1="73" y1="66" x2="73" y2="94" stroke={border} strokeWidth="1" />
        <line x1="89" y1="66" x2="89" y2="94" stroke={border} strokeWidth="1" />
        <text x="81" y="116" textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
          20 students
        </text>
        <text x="81" y="134" textAnchor="middle" fontSize="11.5" fill={quiet}>
          studied, slept
        </text>
      </g>

      {/* Stage 2: Neuron with hand-set weights */}
      <g>
        <rect x="166" y="54" width="136" height="92" rx="8" fill={bg} stroke={edge} strokeWidth="1.25" />
        <text x="234" y="84" textAnchor="middle" fontSize="13" fontWeight="600" fill={ink}>
          Neuron
        </text>
        <text x="234" y="106" textAnchor="middle" fontSize="11.5" fill={quiet}>
          hand-set weights
        </text>
        <text x="234" y="126" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          (w1, w2, b)
        </text>
      </g>

      {/* Stage 3: Loss */}
      <g>
        <rect x="326" y="54" width="102" height="92" rx="8" fill={bg} stroke={edge} strokeWidth="1.25" />
        <text x="377" y="92" textAnchor="middle" fontSize="13" fontWeight="600" fill={ink}>
          Loss
        </text>
        <text x="377" y="114" textAnchor="middle" fontSize="11.5" fill={quiet}>
          how wrong
        </text>
      </g>

      {/* Stage 4: Learning loop */}
      <g>
        <rect
          x="452"
          y="54"
          width="130"
          height="92"
          rx="8"
          fill={accent}
          fillOpacity="0.1"
          stroke={accent}
          strokeWidth="1.75"
        />
        <text x="517" y="88" textAnchor="middle" fontSize="13" fontWeight="600" fill={ink}>
          Learning loop
        </text>
        <text x="517" y="110" textAnchor="middle" fontSize="11.5" fill={quiet}>
          nudge weights
        </text>
        <text x="517" y="128" textAnchor="middle" fontSize="11.5" fill={quiet}>
          downhill
        </text>
      </g>

      {/* Stage 5: Two results */}
      <g>
        <rect
          x="606"
          y="54"
          width="134"
          height="92"
          rx="8"
          fill={bg}
          stroke={accent}
          strokeWidth="1.75"
        />
        <text x="673" y="82" textAnchor="middle" fontSize="13" fontWeight="600" fill={ink}>
          Two results
        </text>
        <text x="622" y="108" fontSize="11.5" fill={quiet}>
          • loss curve
        </text>
        <text x="622" y="128" fontSize="11.5" fill={quiet}>
          • boundary line
        </text>
      </g>

      {/* Bottom band: Three failure playgrounds */}
      <rect
        x="20"
        y="176"
        width="720"
        height="120"
        rx="10"
        fill={surface}
        stroke={accent}
        strokeWidth="1.25"
        strokeDasharray="4 3"
      />
      <text
        x="36"
        y="198"
        fontSize="11.5"
        fontFamily={mono}
        fontWeight="600"
        letterSpacing="0.06em"
        fill={ink}
      >
        THREE FAILURE PLAYGROUNDS (SYMPTOM → DIAGNOSE → FIX)
      </text>

      {playgrounds.map((p) => (
        <g key={p.tag}>
          <rect x={p.x} y="212" width="220" height="68" rx="8" fill={bg} stroke={edge} strokeWidth="1.2" />
          <text x={p.x + 12} y="236" fontSize="12" fontWeight="600" fill={ink}>
            {p.tag} · {p.title}
          </text>
          <text x={p.x + 12} y="258" fontSize="11.5" fill={quiet}>
            {p.sub}
          </text>
        </g>
      ))}
    </svg>
  );
}
