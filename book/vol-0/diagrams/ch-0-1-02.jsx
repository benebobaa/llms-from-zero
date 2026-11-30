export default function Ch0102PressEnter() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const cat3 = 'var(--cds-chart-categorical-3)';
  const cat4 = 'var(--cds-chart-categorical-4)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const border = 'var(--cds-border)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // 3x4 visual shade grid for illustrative token embedding vectors
  const gridFills = [
    [accent, cat3, cat2, cat4],
    [cat2, cat4, accent, cat3],
    [cat3, accent, cat4, cat2],
  ];

  const topBars = [
    { token: '"on"', prob: '0.41', w: 68, fill: accent },
    { token: '"down"', prob: '0.18', w: 30, fill: cat2 },
    { token: '"there"', prob: '0.07', w: 12, fill: cat3 },
  ];

  return (
    <svg
      viewBox="0 0 760 368"
      role="img"
      aria-label="What happens when you press Enter: text is tokenized, embedded, passed through N transformer blocks, turned into logits and probabilities, sampled for one next token, and appended in a loop"
      fontSize="13"
    >
      <defs>
        <marker
          id="enter-arrow"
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
          id="enter-arrow-dark"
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
        What happens when you press Enter
      </text>

      {/* Row 1 connectors */}
      <g fill="none" stroke={edge} strokeWidth="1.35">
        <path d="M150 106H168" markerEnd="url(#enter-arrow)" />
        <path d="M266 106H284" markerEnd="url(#enter-arrow)" />
        <path d="M436 106H454" markerEnd="url(#enter-arrow)" />
        <path d="M578 106H596" markerEnd="url(#enter-arrow)" />
        {/* Row 1 end down to Row 2 start */}
        <path
          d="M662 150V174H114V196"
          markerEnd="url(#enter-arrow)"
        />
        {/* Row 2 connectors */}
        <path d="M190 246H210" markerEnd="url(#enter-arrow)" />
        <path d="M304 246H324" markerEnd="url(#enter-arrow)" />
        <path d="M524 246H544" markerEnd="url(#enter-arrow)" />
        <path d="M628 246H648" markerEnd="url(#enter-arrow)" />
      </g>

      {/* Return loop arrow: append "on" back to input */}
      <path
        d="M691 286V328H18V106H40"
        fill="none"
        stroke={accent}
        strokeWidth="1.6"
        strokeDasharray="5 3.5"
        markerEnd="url(#enter-arrow-dark)"
      />
      <rect x="218" y="317" width="324" height="22" rx="4" fill={bg} />
      <text
        x="380"
        y="333"
        textAnchor="middle"
        fontSize="12"
        fontWeight="600"
        fill={ink}
      >
        append it and repeat: one token per step
      </text>

      {/* Row 1 Box 1: Prompt text */}
      <g>
        <rect
          x="42"
          y="66"
          width="108"
          height="80"
          rx="8"
          fill={surface}
          stroke={edge}
          strokeWidth="1.25"
        />
        <text x="96" y="92" textAnchor="middle" fontSize="11.5" fill={quiet}>
          Text
        </text>
        <text
          x="96"
          y="118"
          textAnchor="middle"
          fontSize="12.5"
          fontFamily={mono}
          fontWeight="600"
          fill={ink}
        >
          "The cat sat"
        </text>
      </g>

      {/* Row 1 Box 2: Tokenizer */}
      <g>
        <rect
          x="170"
          y="66"
          width="96"
          height="80"
          rx="8"
          fill={accent}
          fillOpacity="0.1"
          stroke={accent}
          strokeWidth="1.75"
        />
        <text
          x="218"
          y="102"
          textAnchor="middle"
          fontSize="13"
          fontWeight="600"
          fill={ink}
        >
          Tokenizer
        </text>
        <text x="218" y="122" textAnchor="middle" fontSize="11.5" fill={quiet}>
          text → IDs
        </text>
      </g>

      {/* Row 1 Box 3: Token IDs */}
      <g>
        <rect
          x="286"
          y="66"
          width="150"
          height="80"
          rx="8"
          fill={bg}
          stroke={edge}
          strokeWidth="1.25"
        />
        <text
          x="361"
          y="88"
          textAnchor="middle"
          fontSize="12.5"
          fontWeight="600"
          fill={ink}
        >
          Token IDs
        </text>
        <text
          x="361"
          y="112"
          textAnchor="middle"
          fontSize="12"
          fontFamily={mono}
          fill={ink}
        >
          [464, 3797, 3332]
        </text>
        <text x="361" y="134" textAnchor="middle" fontSize="11.5" fill={quiet}>
          illustrative
        </text>
      </g>

      {/* Row 1 Box 4: Embeddings (3x4 grid of vector cells) */}
      <g>
        <rect
          x="456"
          y="66"
          width="122"
          height="80"
          rx="8"
          fill={bg}
          stroke={edge}
          strokeWidth="1.25"
        />
        <text
          x="517"
          y="86"
          textAnchor="middle"
          fontSize="12.5"
          fontWeight="600"
          fill={ink}
        >
          Embeddings
        </text>
        {gridFills.map((row, r) =>
          row.map((fill, c) => (
            <rect
              key={`${r}-${c}`}
              x={481 + c * 18}
              y={94 + r * 11}
              width="15"
              height="8"
              rx="1.5"
              fill={fill}
              fillOpacity="0.55"
              stroke={border}
              strokeWidth="0.6"
            />
          )),
        )}
        <text x="517" y="140" textAnchor="middle" fontSize="11.5" fill={quiet}>
          3 vectors
        </text>
      </g>

      {/* Row 1 Box 5: N x transformer block (stacked boxes) */}
      <g>
        <rect
          x="608"
          y="58"
          width="124"
          height="78"
          rx="8"
          fill={surface}
          stroke={edge}
          strokeWidth="1.1"
        />
        <rect
          x="603"
          y="64"
          width="124"
          height="78"
          rx="8"
          fill={bg}
          stroke={edge}
          strokeWidth="1.2"
        />
        <rect
          x="598"
          y="70"
          width="124"
          height="78"
          rx="8"
          fill={accent}
          fillOpacity="0.1"
          stroke={accent}
          strokeWidth="1.75"
        />
        <text
          x="660"
          y="96"
          textAnchor="middle"
          fontSize="13"
          fontWeight="600"
          fill={ink}
        >
          N ×
        </text>
        <text
          x="660"
          y="115"
          textAnchor="middle"
          fontSize="12.5"
          fontWeight="600"
          fill={ink}
        >
          transformer
        </text>
        <text
          x="660"
          y="133"
          textAnchor="middle"
          fontSize="12.5"
          fontWeight="600"
          fill={ink}
        >
          block
        </text>
      </g>

      {/* Row 2 Box 1: Logits */}
      <g>
        <rect
          x="42"
          y="198"
          width="148"
          height="96"
          rx="8"
          fill={bg}
          stroke={edge}
          strokeWidth="1.25"
        />
        <text
          x="116"
          y="224"
          textAnchor="middle"
          fontSize="13"
          fontWeight="600"
          fill={ink}
        >
          Logits
        </text>
        <text x="116" y="246" textAnchor="middle" fontSize="11.5" fill={quiet}>
          1 score per vocab
        </text>
        <text x="116" y="264" textAnchor="middle" fontSize="11.5" fill={quiet}>
          entry (~50k–200k)
        </text>
      </g>

      {/* Row 2 Box 2: Softmax */}
      <g>
        <rect
          x="212"
          y="208"
          width="92"
          height="76"
          rx="8"
          fill={accent}
          fillOpacity="0.1"
          stroke={accent}
          strokeWidth="1.75"
        />
        <text
          x="258"
          y="242"
          textAnchor="middle"
          fontSize="13"
          fontWeight="600"
          fill={ink}
        >
          Softmax
        </text>
        <text x="258" y="262" textAnchor="middle" fontSize="11.5" fill={quiet}>
          scores → p
        </text>
      </g>

      {/* Row 2 Box 3: Probabilities (top 3 bars, illustrative) */}
      <g>
        <rect
          x="326"
          y="196"
          width="198"
          height="100"
          rx="8"
          fill={bg}
          stroke={edge}
          strokeWidth="1.25"
        />
        <text
          x="338"
          y="216"
          fontSize="12"
          fontWeight="600"
          fill={ink}
        >
          Probabilities
        </text>
        <text
          x="512"
          y="216"
          textAnchor="end"
          fontSize="11.5"
          fill={quiet}
        >
          illustrative
        </text>
        {topBars.map((b, i) => {
          const y = 228 + i * 21;
          return (
            <g key={b.token}>
              <text
                x="338"
                y={y + 12}
                fontSize="11.5"
                fontFamily={mono}
                fill={ink}
              >
                {b.token}
              </text>
              <rect
                x="398"
                y={y + 2}
                width={b.w}
                height="12"
                rx="2"
                fill={b.fill}
              />
              <text
                x="512"
                y={y + 12}
                textAnchor="end"
                fontSize="11.5"
                fontFamily={mono}
                fill={quiet}
              >
                {b.prob}
              </text>
            </g>
          );
        })}
      </g>

      {/* Row 2 Box 4: Sample */}
      <g>
        <rect
          x="546"
          y="208"
          width="82"
          height="76"
          rx="8"
          fill={accent}
          fillOpacity="0.1"
          stroke={accent}
          strokeWidth="1.75"
        />
        <text
          x="587"
          y="242"
          textAnchor="middle"
          fontSize="13"
          fontWeight="600"
          fill={ink}
        >
          Sample
        </text>
        <text x="587" y="262" textAnchor="middle" fontSize="11.5" fill={quiet}>
          pick one
        </text>
      </g>

      {/* Row 2 Box 5: Output token "on" */}
      <g>
        <rect
          x="650"
          y="208"
          width="82"
          height="76"
          rx="8"
          fill={surface}
          stroke={accent}
          strokeWidth="2"
        />
        <text x="691" y="234" textAnchor="middle" fontSize="11.5" fill={quiet}>
          next token
        </text>
        <text
          x="691"
          y="262"
          textAnchor="middle"
          fontSize="14"
          fontFamily={mono}
          fontWeight="700"
          fill={ink}
        >
          "on"
        </text>
      </g>
    </svg>
  );
}
