export default function Ch3101AtAGlance() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const border = 'var(--cds-border)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const top = 52;
  const bh = 196;
  const bw = 132;
  const gap = 15;
  const xOf = (i) => 20 + i * (bw + gap);

  const cards = [
    {
      title: ['Fixed windows', 'fail'],
      tags: ['problem'],
      lines: [
        '"bank": "river"',
        'vs "money";',
        '"it": "animal"',
        'vs "street";',
        'fixed slots cannot',
        'choose per input',
      ],
    },
    {
      title: ['Soft lookup:', 'Q, K, V'],
      tags: ['part 1', 'part 2'],
      hot: true,
      lines: [
        'q·k / √d_k →',
        'softmax (Ch 2.3)',
        '→ weighted v;',
        '"bank" puts',
        '0.6246 on "river"',
      ],
    },
    {
      title: ['Causal mask', ''],
      tags: ['part 3'],
      lines: [
        'add −∞ above',
        'the diagonal',
        'before softmax',
        '(e^(−∞) = 0);',
        'blocks peeking at',
        'future tokens',
      ],
    },
    {
      title: ['Matrix form &', 'T² wall'],
      tags: ['part 4'],
      lines: [
        'softmax(Q Kᵀ/√d_k',
        '+ M) V;',
        '[T, T] grows 4×',
        'per 2× in T:',
        '134.2 MB / head',
        'at T=8,192 (fp16)',
      ],
    },
    {
      title: ['Multi-head', 'attention'],
      tags: ['part 5'],
      lines: [
        'split d_model into',
        'n_head heads',
        '(d_head = d / h),',
        'run in parallel,',
        'concat + W_o;',
        'same 4d² + 4d',
      ],
    },
  ];

  return (
    <svg
      viewBox="0 0 760 368"
      role="img"
      aria-label="Chapter 3.1 at a glance: attention replaces fixed-window weights with a data-dependent soft lookup using Q, K, and V, scaled by the square root of d_k so variance stays 1, masked with negative infinity above the diagonal against future tokens, parallelised as matrix multiplies with a T-squared memory wall of 134.2 MB per head at T equals 8,192 in float16, and split across multiple heads with the same 4 d squared plus 4 d parameter count. In production: T-squared memory leads to FlashAttention in Vol 4 and repeated K, V in decode leads to the KV cache in Vol 6."
      fontSize="13"
    >
      <title>Ch 3.1 at a glance: from fixed-window failure to multi-head causal attention</title>
      <defs>
        <marker
          id="c3101-arrow"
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
        Ch 3.1 at a glance: from fixed windows to multi-head causal attention
      </text>

      {/* Forward arrows between the 5 cards */}
      <g fill="none" stroke={edge} strokeWidth="1.35">
        {[0, 1, 2, 3].map((i) => (
          <path
            key={`arr-${i}`}
            d={`M${xOf(i) + bw + 1} ${top + 96}H${xOf(i + 1) - 1}`}
            markerEnd="url(#c3101-arrow)"
          />
        ))}
      </g>

      {/* Five stage cards */}
      {cards.map((c, i) => {
        const x = xOf(i);
        return (
          <g key={c.title[0]}>
            <rect
              x={x}
              y={top}
              width={bw}
              height={bh}
              rx="8"
              fill={c.hot ? accent : surface}
              fillOpacity={c.hot ? 0.08 : 1}
              stroke={c.hot ? accent : edge}
              strokeWidth={c.hot ? 1.85 : 1.2}
            />
            {/* Title */}
            <text x={x + 10} y={top + 22} fontSize="12.5" fontWeight="700" fill={ink}>
              {c.title[0]}
            </text>
            {c.title[1] && (
              <text x={x + 10} y={top + 38} fontSize="12.5" fontWeight="700" fill={ink}>
                {c.title[1]}
              </text>
            )}
            <line
              x1={x + 10}
              y1={top + 48}
              x2={x + bw - 10}
              y2={top + 48}
              stroke={border}
              strokeWidth="1"
            />

            {/* Summary lines */}
            {c.lines.map((line, j) => (
              <text
                key={`${i}-${j}`}
                x={x + 10}
                y={top + 66 + j * 16.5}
                fontSize="11.5"
                fill={j === 0 && i === 3 ? ink : quiet}
                fontFamily={line.includes('d_k') || line.includes('4d²') || line.includes('e^(−∞)') ? mono : undefined}
              >
                {line}
              </text>
            ))}

            {/* Section tags at bottom of card */}
            {c.tags.map((tag, tIdx) => {
              const tagW = tag.length * 6.8 + 12;
              const tx = x + 10 + tIdx * 56;
              return (
                <g key={tag}>
                  <rect
                    x={tx}
                    y={top + bh - 26}
                    width={tagW}
                    height="18"
                    rx="4"
                    fill={bg}
                    stroke={c.hot ? accent : edge}
                    strokeWidth="1"
                  />
                  <text
                    x={tx + tagW / 2}
                    y={top + bh - 13}
                    textAnchor="middle"
                    fontSize="11.5"
                    fontFamily={mono}
                    fill={ink}
                  >
                    {tag}
                  </text>
                </g>
              );
            })}
          </g>
        );
      })}

      {/* Small callout underneath card 2 */}
      <line
        x1={xOf(1) + bw / 2}
        y1={top + bh + 1}
        x2={xOf(1) + bw / 2}
        y2={top + bh + 14}
        stroke={accent}
        strokeWidth="1.25"
        strokeDasharray="3 2"
      />
      <rect
        x={xOf(1) - 42}
        y={top + bh + 14}
        width="216"
        height="28"
        rx="6"
        fill={bg}
        stroke={accent}
        strokeWidth="1.25"
      />
      <text
        x={xOf(1) + bw / 2}
        y={top + bh + 32}
        textAnchor="middle"
        fontSize="11.5"
        fontFamily={mono}
        fontWeight="600"
        fill={ink}
      >
        ÷ √d_k keeps Var(q·k) = 1
      </text>

      {/* Bottom thin band: In production */}
      <rect
        x="20"
        y="308"
        width="720"
        height="42"
        rx="8"
        fill={surface}
        stroke={accent}
        strokeWidth="1.25"
        strokeDasharray="4 3"
      />
      <rect x="30" y="317" width="108" height="24" rx="4" fill={accent} />
      <text
        x="84"
        y="333"
        textAnchor="middle"
        fontSize="11.5"
        fontFamily={mono}
        fontWeight="600"
        fill={bg}
      >
        In production
      </text>
      <text x="150" y="333" fontSize="12" fill={ink}>
        T² memory → FlashAttention (Vol 4) · repeated K, V in decode → KV cache (Vol 6)
      </text>
    </svg>
  );
}
