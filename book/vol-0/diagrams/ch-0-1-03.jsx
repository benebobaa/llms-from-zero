export default function Ch0103TwoLives() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const border = 'var(--cds-border)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const trainSteps = [
    { y: 84, label: 'data batch', accented: false },
    { y: 128, label: 'forward pass', accented: false },
    { y: 172, label: 'loss', accented: false },
    { y: 216, label: 'backward pass (gradients)', accented: false },
    { y: 260, label: 'update weights', accented: true },
  ];

  return (
    <svg
      viewBox="0 0 760 368"
      role="img"
      aria-label="Two lives of a model: training loops over data batches to produce trained weights, which inference loads to run prefill and decode replies"
      fontSize="13"
    >
      <defs>
        <marker
          id="lives-arrow"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
        <marker
          id="lives-arrow-dark"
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
        Two lives of a model: training and inference
      </text>

      {/* Left panel: TRAINING */}
      <rect
        x="20"
        y="48"
        width="302"
        height="262"
        rx="10"
        fill={surface}
        stroke={edge}
        strokeWidth="1.25"
      />
      <text
        x="36"
        y="70"
        fontSize="12"
        fontFamily={mono}
        fontWeight="600"
        letterSpacing="0.06em"
        fill={ink}
      >
        TRAINING
      </text>

      {/* Training arrows */}
      <g fill="none" stroke={edge} strokeWidth="1.3">
        <path d="M148 114V126" markerEnd="url(#lives-arrow)" />
        <path d="M148 158V170" markerEnd="url(#lives-arrow)" />
        <path d="M148 202V214" markerEnd="url(#lives-arrow)" />
        <path d="M148 246V258" markerEnd="url(#lives-arrow)" />
        {/* Loop back from update weights to forward pass */}
        <path
          d="M256 275H296V143H258"
          stroke={accent}
          strokeWidth="1.5"
          markerEnd="url(#lives-arrow-dark)"
        />
      </g>
      <text
        x="286"
        y="212"
        textAnchor="middle"
        fontSize="11.5"
        fill={quiet}
        transform="rotate(-90 286 212)"
      >
        repeat
      </text>

      {trainSteps.map((s) => (
        <g key={s.label}>
          <rect
            x="40"
            y={s.y}
            width="216"
            height="30"
            rx="6"
            fill={s.accented ? accent : bg}
            fillOpacity={s.accented ? 0.1 : 1}
            stroke={s.accented ? accent : edge}
            strokeWidth={s.accented ? 1.75 : 1.15}
          />
          <text
            x="148"
            y={s.y + 19.5}
            textAnchor="middle"
            fontSize="12.5"
            fontWeight={s.accented ? '600' : '500'}
            fill={ink}
          >
            {s.label}
          </text>
        </g>
      ))}

      {/* Training caption */}
      <text x="24" y="332" fontSize="11.5" fill={quiet}>
        trillions of tokens · weeks
      </text>
      <text x="24" y="350" fontSize="11.5" fill={quiet}>
        thousands of GPUs (for frontier models)
      </text>

      {/* Center: Trained weights file icon & connectors */}
      <g fill="none" stroke={accent} strokeWidth="1.6">
        <path d="M322 178H368" markerEnd="url(#lives-arrow-dark)" />
        <path d="M424 178H468" markerEnd="url(#lives-arrow-dark)" />
      </g>

      {/* File icon */}
      <g>
        <path
          d="M372 146H408L420 158V208H372Z"
          fill={bg}
          stroke={accent}
          strokeWidth="1.75"
          strokeLinejoin="round"
        />
        <path
          d="M408 146V158H420"
          fill={surface}
          stroke={accent}
          strokeWidth="1.4"
          strokeLinejoin="round"
        />
        <line x1="380" y1="168" x2="412" y2="168" stroke={border} strokeWidth="1.5" />
        <line x1="380" y1="178" x2="408" y2="178" stroke={edge} strokeWidth="1.5" />
        <line x1="380" y1="188" x2="412" y2="188" stroke={border} strokeWidth="1.5" />
        <line x1="380" y1="198" x2="402" y2="198" stroke={edge} strokeWidth="1.5" />
      </g>
      <text
        x="396"
        y="228"
        textAnchor="middle"
        fontSize="12.5"
        fontWeight="600"
        fill={ink}
      >
        trained weights
      </text>
      <text
        x="396"
        y="246"
        textAnchor="middle"
        fontSize="11.5"
        fill={quiet}
      >
        (a file of numbers)
      </text>

      {/* Right panel: INFERENCE */}
      <rect
        x="472"
        y="48"
        width="268"
        height="262"
        rx="10"
        fill={surface}
        stroke={edge}
        strokeWidth="1.25"
      />
      <text
        x="488"
        y="70"
        fontSize="12"
        fontFamily={mono}
        fontWeight="600"
        letterSpacing="0.06em"
        fill={ink}
      >
        INFERENCE
      </text>

      {/* Inference arrows */}
      <g fill="none" stroke={edge} strokeWidth="1.3">
        <path d="M598 118V134" markerEnd="url(#lives-arrow)" />
        <path d="M598 182V198" markerEnd="url(#lives-arrow)" />
        <path d="M598 246V262" markerEnd="url(#lives-arrow)" />
        {/* Self-loop on decode loop */}
        <path
          d="M704 234H726V210H706"
          stroke={accent}
          strokeWidth="1.5"
          markerEnd="url(#lives-arrow-dark)"
        />
      </g>

      {/* Prompt */}
      <rect x="492" y="84" width="212" height="34" rx="6" fill={bg} stroke={edge} strokeWidth="1.15" />
      <text x="598" y="106" textAnchor="middle" fontSize="13" fontWeight="500" fill={ink}>
        prompt
      </text>

      {/* Prefill */}
      <rect
        x="492"
        y="136"
        width="212"
        height="46"
        rx="6"
        fill={accent}
        fillOpacity="0.08"
        stroke={accent}
        strokeWidth="1.6"
      />
      <text x="598" y="156" textAnchor="middle" fontSize="13" fontWeight="600" fill={ink}>
        prefill
      </text>
      <text x="598" y="174" textAnchor="middle" fontSize="11.5" fill={quiet}>
        the whole prompt in one pass
      </text>

      {/* Decode loop */}
      <rect
        x="492"
        y="200"
        width="212"
        height="46"
        rx="6"
        fill={accent}
        fillOpacity="0.12"
        stroke={accent}
        strokeWidth="1.75"
      />
      <text x="598" y="220" textAnchor="middle" fontSize="13" fontWeight="600" fill={ink}>
        decode loop
      </text>
      <text x="598" y="238" textAnchor="middle" fontSize="11.5" fill={quiet}>
        one token per step
      </text>

      {/* Reply */}
      <rect x="492" y="264" width="212" height="34" rx="6" fill={bg} stroke={accent} strokeWidth="1.5" />
      <text x="598" y="286" textAnchor="middle" fontSize="13" fontWeight="600" fill={ink}>
        reply
      </text>

      {/* Inference caption */}
      <text x="476" y="332" fontSize="11.5" fill={quiet}>
        milliseconds per token
      </text>
      <text x="476" y="350" fontSize="11.5" fill={quiet}>
        one or a few GPUs
      </text>
    </svg>
  );
}
