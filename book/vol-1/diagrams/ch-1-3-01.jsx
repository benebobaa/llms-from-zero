export default function Ch1301AtAGlance() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const top = 70;
  const height = 226;

  // Five stages left to right. `mono` lines are drawn in the code face.
  const boxes = [
    {
      x: 20,
      w: 120,
      tag: 'problem',
      title: ['One neuron =', 'one straight', 'line'],
      body: [
        { t: 'w1·x1 + w2·x2', mono: true },
        { t: '+ b = 0', mono: true },
        { t: 'Lab 1.1: loss' },
        { t: 'stuck at 0.6931' },
        { t: 'on XOR_LIKE' },
      ],
    },
    {
      x: 156,
      w: 128,
      tag: 'part 1',
      title: ['Hidden layer', '+ ReLU = several', 'lines combined'],
      body: [
        { t: '2 lines, 2 hidden' },
        { t: 'neurons, 1 output' },
        { t: '8/8 correct', bold: true },
        { t: 'loss 0.0367', bold: true },
      ],
    },
    {
      x: 300,
      w: 120,
      tag: 'part 2',
      title: ['Why the', 'activation is', 'essential'],
      body: [
        { t: 'two linear layers' },
        { t: 'collapse to one:' },
        { t: 'W_eff = W1·W2', mono: true },
        { t: 'loss stays 0.6931' },
      ],
      crossed: true,
    },
    {
      x: 436,
      w: 150,
      tag: 'part 3 · part 4',
      title: ['A layer is a', 'matrix multiply'],
      body: [
        { t: 'Z = X W + b', mono: true },
        { t: '[batch, inputs] @' },
        { t: '[inputs, hidden]' },
        { t: 'params:' },
        { t: '(inputs + 1)·hidden' },
      ],
      second: {
        title: 'Activation slopes',
        body: ['sigmoid max 0.25', 'tanh 1.00, ReLU 1'],
      },
    },
    {
      x: 602,
      w: 138,
      tag: 'part 5',
      title: ['PyTorch: tensors,', 'autograd,', 'nn.Module,', 'five-line loop'],
      body: [
        { t: "Ch 1.2's Value" },
        { t: 'becomes' },
        { t: 'torch.tensor(…,', mono: true },
        { t: 'requires_grad', mono: true },
        { t: '=True)', mono: true },
      ],
      focus: true,
    },
  ];

  return (
    <svg
      viewBox="0 0 760 412"
      role="img"
      aria-label="Chapter 1.3 at a glance: one neuron draws one straight line and fails on the XOR-like points; a hidden layer with ReLU combines several lines and gets all 8 right; without the activation two layers collapse to one; a layer is a matrix multiply and activations have slopes; PyTorch automates tensors, gradients and the training loop"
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
        <marker
          id="glance-arrow-accent"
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
        Chapter 1.3 at a glance: from one line to layers, then to PyTorch
      </text>

      {/* Arrows between stages */}
      <g fill="none" stroke={edge} strokeWidth="1.5">
        {boxes.slice(0, -1).map((b, i) => (
          <path
            key={`a-${b.tag}`}
            d={`M${b.x + b.w + 1} ${top + 90}H${boxes[i + 1].x - 2}`}
            markerEnd="url(#glance-arrow)"
          />
        ))}
      </g>

      {boxes.map((b) => {
        const cx = b.x + b.w / 2;
        const titleY = top + 34;
        const bodyY = titleY + b.title.length * 17 + 8;
        return (
          <g key={b.tag}>
            <rect
              x={b.x}
              y={top}
              width={b.w}
              height={height}
              rx="9"
              fill={b.focus ? accent : surface}
              fillOpacity={b.focus ? 0.08 : 1}
              stroke={b.focus ? accent : edge}
              strokeWidth={b.focus ? 1.8 : 1.25}
            />
            {/* part tag pinned on the top border */}
            <rect
              x={cx - (b.tag.length * 6.6 + 14) / 2}
              y={top - 10}
              width={b.tag.length * 6.6 + 14}
              height="20"
              rx="10"
              fill={bg}
              stroke={edge}
              strokeWidth="1.1"
            />
            <text
              x={cx}
              y={top + 4}
              textAnchor="middle"
              fontSize="11.5"
              fontFamily={mono}
              fontWeight="600"
              fill={ink}
            >
              {b.tag}
            </text>

            {b.title.map((line, i) => (
              <text
                key={`t-${line}`}
                x={cx}
                y={titleY + i * 17}
                textAnchor="middle"
                fontSize="13"
                fontWeight="600"
                fill={ink}
              >
                {line}
              </text>
            ))}

            {b.body.map((line, i) => (
              <text
                key={`b-${line.t}`}
                x={cx}
                y={bodyY + i * 16}
                textAnchor="middle"
                fontSize="11.5"
                fontFamily={line.mono ? mono : undefined}
                fontWeight={line.bold ? '700' : '400'}
                fill={line.bold ? ink : quiet}
              >
                {line.t}
              </text>
            ))}

            {b.second && (
              <g>
                <line
                  x1={b.x + 12}
                  y1={top + 160}
                  x2={b.x + b.w - 12}
                  y2={top + 160}
                  stroke={edge}
                  strokeWidth="1"
                  strokeDasharray="3 3"
                />
                <text x={cx} y={top + 178} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
                  {b.second.title}
                </text>
                {b.second.body.map((line, i) => (
                  <text key={line} x={cx} y={top + 196 + i * 16} textAnchor="middle" fontSize="11.5" fill={quiet}>
                    {line}
                  </text>
                ))}
              </g>
            )}
          </g>
        );
      })}

      {/* Part 2 detail: crossed-out arrow "linear → linear = linear" inside box 3 */}
      <g>
        <path d="M312 230H408" fill="none" stroke={edge} strokeWidth="1.5" markerEnd="url(#glance-arrow)" />
        <path d="M354 221L366 239" stroke={accent} strokeWidth="2.4" />
        <path d="M366 221L354 239" stroke={accent} strokeWidth="2.4" />
        <text x="360" y="256" textAnchor="middle" fontSize="11.5" fill={quiet}>
          linear → linear
        </text>
        <text x="360" y="272" textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
          = linear
        </text>
      </g>

      {/* Back arrow: same .backward() as Ch 1.2 */}
      <g>
        <rect x="20" y="316" width="150" height="28" rx="14" fill={bg} stroke={edge} strokeWidth="1.2" />
        <text x="95" y="334" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
          Ch 1.2
        </text>
        <path
          d="M671 296V330H174"
          fill="none"
          stroke={accent}
          strokeWidth="1.5"
          strokeDasharray="6 4"
          markerEnd="url(#glance-arrow-accent)"
        />
        <text x="422" y="324" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
          same .backward(), same “gradients add”
        </text>
      </g>

      {/* In production band */}
      <rect
        x="20"
        y="358"
        width="720"
        height="36"
        rx="8"
        fill={surface}
        stroke={accent}
        strokeWidth="1.25"
        strokeDasharray="4 3"
      />
      <text x="36" y="381" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={ink}>
        IN PRODUCTION
      </text>
      <text x="180" y="381" fontSize="12.5" fontFamily={mono} fill={ink}>
        d_model → 4·d_model → d_model
      </text>
      <text x="470" y="381" fontSize="11.5" fill={quiet}>
        inside every transformer layer (Vol 3)
      </text>
    </svg>
  );
}
