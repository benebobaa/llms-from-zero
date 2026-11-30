export default function Ch1105LearningLoop() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  return (
    <svg
      viewBox="0 0 760 364"
      role="img"
      aria-label="The learning loop as a four-step cycle: 1 Predict on every student, 2 Score the loss, 3 Measure the slope by nudging each weight by plus or minus h, 4 Step weights downhill, then repeat"
      fontSize="13"
    >
      <defs>
        <marker
          id="loop-arrow"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6.5"
          markerHeight="6.5"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
      </defs>

      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        The learning loop: four steps, repeated
      </text>

      {/* Cycle arrows */}
      <g fill="none" stroke={accent} strokeWidth="1.6">
        {/* 1 -> 2 */}
        <path d="M332 98H426" markerEnd="url(#loop-arrow)" />
        {/* 2 -> 3 */}
        <path d="M584 142V186" markerEnd="url(#loop-arrow)" />
        {/* 3 -> 4 */}
        <path d="M428 234H334" markerEnd="url(#loop-arrow)" />
        {/* 4 -> 1 */}
        <path d="M176 188V144" markerEnd="url(#loop-arrow)" />
      </g>
      <text x="190" y="170" fontSize="11.5" fill={quiet}>
        repeat
      </text>

      {/* Step 1: Predict */}
      <g>
        <rect x="24" y="54" width="308" height="88" rx="10" fill={bg} stroke={edge} strokeWidth="1.3" />
        <text x="42" y="82" fontSize="13.5" fontWeight="600" fill={ink}>
          1 · Predict
        </text>
        <text x="42" y="106" fontSize="12" fill={quiet}>
          run the neuron on every student
        </text>
        <text x="42" y="124" fontSize="11.5" fontFamily={mono} fill={quiet}>
          p = σ(w1·x1 + w2·x2 + b)
        </text>
      </g>

      {/* Step 2: Score */}
      <g>
        <rect x="428" y="54" width="308" height="88" rx="10" fill={bg} stroke={edge} strokeWidth="1.3" />
        <text x="446" y="82" fontSize="13.5" fontWeight="600" fill={ink}>
          2 · Score
        </text>
        <text x="446" y="106" fontSize="12" fill={quiet}>
          compute the loss
        </text>
        <text x="446" y="124" fontSize="11.5" fill={quiet}>
          one number: how wrong the predictions are
        </text>
      </g>

      {/* Step 3: Measure the slope */}
      <g>
        <rect
          x="428"
          y="188"
          width="308"
          height="92"
          rx="10"
          fill={accent}
          fillOpacity="0.09"
          stroke={accent}
          strokeWidth="1.75"
        />
        <text x="446" y="216" fontSize="13.5" fontWeight="600" fill={ink}>
          3 · Measure the slope
        </text>
        <text x="446" y="240" fontSize="12" fill={quiet}>
          nudge each weight by ±h,
        </text>
        <text x="446" y="260" fontSize="12" fill={quiet}>
          see how the loss moves
        </text>
      </g>

      {/* Step 4: Step */}
      <g>
        <rect
          x="24"
          y="188"
          width="308"
          height="92"
          rx="10"
          fill={accent}
          fillOpacity="0.12"
          stroke={accent}
          strokeWidth="1.75"
        />
        <text x="42" y="216" fontSize="13.5" fontWeight="600" fill={ink}>
          4 · Step
        </text>
        <text x="42" y="242" fontSize="12.5" fontFamily={mono} fontWeight="600" fill={ink}>
          w ← w − learning rate × slope
        </text>
        <text x="42" y="264" fontSize="11.5" fill={quiet}>
          move every weight slightly downhill
        </text>
      </g>

      {/* Side note underneath */}
      <rect
        x="24"
        y="302"
        width="712"
        height="44"
        rx="8"
        fill={surface}
        stroke={edge}
        strokeWidth="1.15"
        strokeDasharray="4 3"
      />
      <text x="42" y="329" fontSize="12" fill={ink}>
        Ch 1.2: backpropagation gets every slope in one backward pass
      </text>
    </svg>
  );
}
