export default function Ch3201AtAGlance() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const border = 'var(--cds-border)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const boxY = 88;
  const boxH = 204;
  const midY = boxY + boxH / 2;

  const boxes = [
    {
      x: 20,
      w: 132,
      tag: 'part 1',
      title: 'Pre-norm block',
      hot: true,
      lines: [
        { t: 'x → LN → Attn', mono: true },
        { t: '  → + → LN', mono: true },
        { t: '  → MLP → +', mono: true },
        { t: 'preserves shape', quiet: true },
        { t: '[B, T, d_model]', mono: true, bold: true },
      ],
    },
    {
      x: 166,
      w: 132,
      tag: 'part 2',
      title: 'Residual highway',
      lines: [
        { t: 'y = x + f(x)', mono: true, bold: true },
        { t: '→ +1 grad path', quiet: true },
        { t: 'stays flat across', quiet: true },
        { t: '2 → 32 blocks', mono: true },
      ],
    },
    {
      x: 312,
      w: 132,
      tag: 'part 3',
      title: 'LayerNorm',
      lines: [
        { t: 'per-token across', quiet: true },
        { t: 'dim = -1', mono: true, bold: true },
        { t: 'zero mean, var 1', quiet: true },
        { t: 'learnable γ, β', mono: true },
        { t: 'stops explosion', quiet: true },
      ],
    },
    {
      x: 458,
      w: 132,
      tag: 'part 4',
      title: 'Position info',
      lines: [
        { t: 'attention is', quiet: true },
        { t: 'order-blind', bold: true },
        { t: 'GPT-2 learned wpe', mono: true },
        { t: 'vs modern RoPE', quiet: true },
        { t: '2-D rotation', quiet: true },
      ],
    },
    {
      x: 604,
      w: 136,
      tag: 'part 5',
      title: 'Parameter budget',
      lines: [
        { t: '1 GPT-2 small blk:', quiet: true },
        { t: '7,087,872', mono: true, bold: true },
        { t: '66.63 % MLP', mono: true },
        { t: '33.33 % attn', mono: true },
        { t: 'full model:', quiet: true },
        { t: '124,439,808', mono: true, bold: true },
      ],
    },
  ];

  const title =
    'Attention alone cannot be stacked deep; wrapping it in residual connections, LayerNorm, an MLP, and position information produces the repeatable block behind every GPT.';

  return (
    <svg
      viewBox="0 0 760 376"
      role="img"
      aria-label={`Ch 3.2 at a glance: ${title} Five connected parts: part 1 Pre-norm block preserving [B, T, d_model]; part 2 Residual highway y = x + f(x) keeping gradients flat across 2 to 32 blocks; part 3 LayerNorm per-token across dim = -1 with learnable gamma and beta to stop explosion; part 4 Position info contrasting GPT-2 learned wpe with modern RoPE 2-D rotation; part 5 Parameter budget where one GPT-2 small block has 7,087,872 parameters (66.63 percent MLP, 33.33 percent attention) and the full model has 124,439,808. Below: In production band listing RMSNorm, SwiGLU, RoPE, and GQA as small swaps inside the same pre-norm residual spine.`}
      fontSize="13"
    >
      <title>{title}</title>
      <defs>
        <marker
          id="c321-arrow"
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
          id="c321-arrow-dark"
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

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Ch 3.2 at a glance: wrapping attention into a repeatable Transformer block
      </text>

      {/* Incoming dashed arrow at the left */}
      <text x="20" y="54" fontSize="11.5" fill={quiet}>
        from Ch 3.1 (multi-head attention) &amp; Ch 1.3 (MLP)
      </text>
      <path
        d="M24 63H74V86"
        fill="none"
        stroke={edge}
        strokeWidth="1.35"
        strokeDasharray="4 3"
        markerEnd="url(#c321-arrow)"
      />

      {/* Outgoing arrow at the right */}
      <text x="740" y="54" textAnchor="end" fontSize="11.5" fontWeight="600" fill={ink}>
        Ch 3.3: stack N blocks → Tiny GPT
      </text>
      <path
        d="M672 88V63H736"
        fill="none"
        stroke={accent}
        strokeWidth="1.5"
        markerEnd="url(#c321-arrow-dark)"
      />

      {/* Connectors between the 5 part boxes */}
      <g fill="none" stroke={edge} strokeWidth="1.35">
        {boxes.slice(0, -1).map((b, i) => (
          <path
            key={`arr-${b.tag}`}
            d={`M${b.x + b.w + 1} ${midY}H${boxes[i + 1].x - 1}`}
            markerEnd="url(#c321-arrow)"
          />
        ))}
      </g>

      {/* Five part boxes */}
      {boxes.map((b) => (
        <g key={b.tag}>
          <rect
            x={b.x}
            y={boxY}
            width={b.w}
            height={boxH}
            rx="8"
            fill={b.hot ? accent : surface}
            fillOpacity={b.hot ? 0.08 : 1}
            stroke={b.hot ? accent : edge}
            strokeWidth={b.hot ? 1.85 : 1.25}
          />
          {/* Tag pill */}
          <rect
            x={b.x + 10}
            y={boxY + 10}
            width="52"
            height="19"
            rx="4"
            fill={bg}
            stroke={b.hot ? accent : border}
            strokeWidth="1"
          />
          <text
            x={b.x + 36}
            y={boxY + 23.5}
            textAnchor="middle"
            fontSize="11.5"
            fontFamily={mono}
            fontWeight="600"
            fill={b.hot ? ink : quiet}
          >
            {b.tag}
          </text>

          {/* Box title */}
          <text x={b.x + 10} y={boxY + 48} fontSize="12.5" fontWeight="700" fill={ink}>
            {b.title}
          </text>
          <line
            x1={b.x + 10}
            y1={boxY + 58}
            x2={b.x + b.w - 10}
            y2={boxY + 58}
            stroke={border}
            strokeWidth="1"
          />

          {/* Body lines */}
          {b.lines.map((ln, idx) => (
            <text
              key={`${b.tag}-${idx}`}
              x={b.x + 10}
              y={boxY + 78 + idx * 20}
              fontSize="11.5"
              fontFamily={ln.mono ? mono : undefined}
              fontWeight={ln.bold ? '600' : '400'}
              fill={ln.quiet ? quiet : ink}
            >
              {ln.t}
            </text>
          ))}
        </g>
      ))}

      {/* Bottom band: In production */}
      <rect
        x="20"
        y="310"
        width="720"
        height="52"
        rx="8"
        fill={surface}
        stroke={edge}
        strokeWidth="1.2"
        strokeDasharray="5 3"
      />
      <text x="34" y="332" fontSize="12" fontWeight="700" fill={ink}>
        In production:
      </text>
      <text x="132" y="332" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
        RMSNorm · SwiGLU · RoPE · GQA
      </text>
      <text x="34" y="352" fontSize="11.5" fill={quiet}>
        Small swaps inside the exact same pre-norm residual spine.
      </text>
    </svg>
  );
}
