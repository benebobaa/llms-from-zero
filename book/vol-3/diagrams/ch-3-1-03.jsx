export default function Ch3103WorkedExample() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const grid = 'var(--cds-chart-grid)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const rows = [
    {
      idx: 0,
      tok: '"the"',
      k: 'k_0 = [0.0, 0.5]',
      raw: '2(0.0) + 1(0.5) = 0.50',
      scaled: '0.3536',
      w: 0.0526,
      wLabel: '0.0526 (5.3 %)',
      term: '  0.0526 × [0.5, 1.0]',
      hit: false,
    },
    {
      idx: 1,
      tok: '"river"',
      k: 'k_1 = [2.0, 0.0]',
      raw: '2(2.0) + 1(0.0) = 4.00',
      scaled: '2.8284',
      w: 0.6246,
      wLabel: '0.6246 (62.5 %)',
      term: '+ 0.6246 × [2.0, 0.0]',
      hit: true,
    },
    {
      idx: 2,
      tok: '"near"',
      k: 'k_2 = [0.5, 0.5]',
      raw: '2(0.5) + 1(0.5) = 1.50',
      scaled: '1.0607',
      w: 0.1066,
      wLabel: '0.1066 (10.7 %)',
      term: '+ 0.1066 × [1.0, 1.0]',
      hit: false,
    },
    {
      idx: 3,
      tok: '"bank"',
      k: 'k_3 = [1.0, 0.5]',
      raw: '2(1.0) + 1(0.5) = 2.50',
      scaled: '1.7678',
      w: 0.2162,
      wLabel: '0.2162 (21.6 %)',
      term: '+ 0.2162 × [1.5, 1.0]',
      hit: false,
    },
  ];

  // Five column geometry across x = 20..740
  const cols = {
    key: { x: 20, w: 122 },
    raw: { x: 154, w: 168 },
    scaled: { x: 334, w: 66 },
    weight: { x: 412, w: 132 },
    val: { x: 556, w: 184 },
  };
  const y0 = 136;
  const rowH = 48;
  const pitch = 56;
  const rowY = (i) => y0 + i * pitch;

  return (
    <svg
      viewBox="0 0 760 490"
      role="img"
      aria-label="Worked 4-token attention calculation for query i equals 3 bank attending over the, river, near, bank. x_3 equals [1.0, 1.0] projects via W_q to q_3 equals [2.0, 1.0]. Raw dot products with the four keys are 0.50, 4.00, 1.50, 2.50; divided by square root of 2 equals 1.4142 they are 0.3536, 2.8284, 1.0607, 1.7678; softmax weights are 0.0526, 0.6246, 0.1066, 0.2162 summing to 1.0000; multiplying values and summing gives out_3 equals [1.7064, 0.3754], verified against F.scaled_dot_product_attention with max diff 1.19e-7."
      fontSize="13"
    >
      <title>Worked 4-token attention calculation for "bank"</title>
      <defs>
        <marker
          id="c3103-arrow"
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
          id="c3103-arrow-dark"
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
        Worked 4-token attention: every number for query "bank" (i = 3)
      </text>

      {/* Top query card (highlighted) */}
      <rect
        x="20"
        y="44"
        width="720"
        height="40"
        rx="8"
        fill={accent}
        fillOpacity="0.08"
        stroke={accent}
        strokeWidth="1.65"
      />
      <text x="34" y="69" fontSize="12" fontWeight="700" fill={ink}>
        Query (i = 3):
      </text>
      <text x="132" y="69" fontSize="12" fontFamily={mono} fill={ink}>
        x_3 ("bank") = [1.0, 1.0]
      </text>
      <path d="M320 64H360" fill="none" stroke={accent} strokeWidth="1.4" markerEnd="url(#c3103-arrow-dark)" />
      <rect x="364" y="51" width="44" height="26" rx="5" fill={bg} stroke={accent} strokeWidth="1.25" />
      <text x="386" y="68" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        W_q
      </text>
      <path d="M408 64H448" fill="none" stroke={accent} strokeWidth="1.4" markerEnd="url(#c3103-arrow-dark)" />
      <text x="456" y="69" fontSize="12.5" fontFamily={mono} fontWeight="700" fill={ink}>
        q_3 = [2.0, 1.0]
      </text>
      <text x="726" y="69" textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
        d_k = 2, √d_k = 1.4142
      </text>

      {/* Column headers */}
      <g fontSize="11.5" fontWeight="600" fill={ink} textAnchor="middle">
        <text x={cols.key.x + cols.key.w / 2} y="108">1 · Keys (d_k = 2)</text>
        <text x={cols.raw.x + cols.raw.w / 2} y="108">2 · Raw dot q_3 · k_j</text>
        <text x={cols.scaled.x + cols.scaled.w / 2} y="108">3 · Scaled</text>
        <text x={cols.scaled.x + cols.scaled.w / 2} y="123" fontWeight="400" fontFamily={mono} fill={quiet}>÷ 1.4142</text>
        <text x={cols.weight.x + cols.weight.w / 2} y="108">4 · Softmax weights</text>
        <text x={cols.weight.x + cols.weight.w / 2} y="123" fontWeight="400" fontFamily={mono} fill={quiet}>e^(s−2.8284)/1.6011</text>
        <text x={cols.val.x + cols.val.w / 2} y="108">5 · Values v_j &amp; sum</text>
        <text x={cols.val.x + cols.val.w / 2} y="123" fontWeight="400" fontFamily={mono} fill={quiet}>w_3,j × v_j</text>
      </g>

      {/* Four rows */}
      {rows.map((r, i) => {
        const y = rowY(i);
        const cy = y + rowH / 2;
        const barMax = 112;
        const barW = Math.max(2, r.w * barMax);
        const boxFill = r.hit ? accent : surface;
        const boxOp = r.hit ? 0.09 : 1;
        const boxStroke = r.hit ? accent : edge;
        const boxSW = r.hit ? 1.7 : 1.1;

        return (
          <g key={r.tok}>
            {/* Connectors between columns */}
            <line x1={cols.key.x + cols.key.w} y1={cy} x2={cols.raw.x} y2={cy} stroke={edge} strokeWidth="1.2" />
            <line x1={cols.raw.x + cols.raw.w} y1={cy} x2={cols.scaled.x} y2={cy} stroke={edge} strokeWidth="1.2" />
            <line x1={cols.scaled.x + cols.scaled.w} y1={cy} x2={cols.weight.x} y2={cy} stroke={edge} strokeWidth="1.2" />
            <line x1={cols.weight.x + cols.weight.w} y1={cy} x2={cols.val.x} y2={cy} stroke={edge} strokeWidth="1.2" />

            {/* Col 1: Key card */}
            <rect x={cols.key.x} y={y} width={cols.key.w} height={rowH} rx="6" fill={boxFill} fillOpacity={boxOp} stroke={boxStroke} strokeWidth={boxSW} />
            <text x={cols.key.x + 10} y={y + 19} fontSize="12" fontWeight={r.hit ? '700' : '600'} fill={ink}>
              {r.idx} {r.tok}
            </text>
            <text x={cols.key.x + 10} y={y + 37} fontSize="11.5" fontFamily={mono} fill={quiet}>
              {r.k}
            </text>

            {/* Col 2: Raw dot product */}
            <rect x={cols.raw.x} y={y} width={cols.raw.w} height={rowH} rx="6" fill={bg} stroke={boxStroke} strokeWidth={boxSW} />
            <text
              x={cols.raw.x + cols.raw.w / 2}
              y={cy + 4}
              textAnchor="middle"
              fontSize="11.5"
              fontFamily={mono}
              fontWeight={r.hit ? '700' : '400'}
              fill={ink}
            >
              {r.raw}
            </text>

            {/* Col 3: Scaled */}
            <rect x={cols.scaled.x} y={y} width={cols.scaled.w} height={rowH} rx="6" fill={bg} stroke={boxStroke} strokeWidth={boxSW} />
            <text
              x={cols.scaled.x + cols.scaled.w / 2}
              y={cy + 4}
              textAnchor="middle"
              fontSize="11.5"
              fontFamily={mono}
              fontWeight={r.hit ? '700' : '400'}
              fill={ink}
            >
              {r.scaled}
            </text>

            {/* Col 4: Softmax weight bar + label */}
            <rect x={cols.weight.x} y={y} width={cols.weight.w} height={rowH} rx="6" fill={bg} stroke={boxStroke} strokeWidth={boxSW} />
            <text
              x={cols.weight.x + 10}
              y={y + 19}
              fontSize="11.5"
              fontFamily={mono}
              fontWeight={r.hit ? '700' : '400'}
              fill={ink}
            >
              {r.wLabel}
            </text>
            <rect x={cols.weight.x + 10} y={y + 27} width={barMax} height="11" rx="2" fill={surface} stroke={grid} strokeWidth="1" />
            <rect x={cols.weight.x + 10} y={y + 27} width={barW.toFixed(1)} height="11" rx="2" fill={r.hit ? accent : cat2} />

            {/* Col 5: Weighted value term */}
            <rect x={cols.val.x} y={y} width={cols.val.w} height={rowH} rx="6" fill={boxFill} fillOpacity={boxOp} stroke={boxStroke} strokeWidth={boxSW} />
            <text
              x={cols.val.x + 10}
              y={cy + 4}
              fontSize="11.5"
              fontFamily={mono}
              fontWeight={r.hit ? '700' : '400'}
              fill={ink}
            >
              {r.term}
            </text>
          </g>
        );
      })}

      {/* Sum check under Col 4 */}
      <text x={cols.weight.x + cols.weight.w / 2} y="374" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
        sum = 1.0000
      </text>

      {/* Arrow from Col 5 down to final output box */}
      <path
        d={`M${cols.val.x + cols.val.w / 2} 353V378`}
        fill="none"
        stroke={accent}
        strokeWidth="1.6"
        markerEnd="url(#c3103-arrow-dark)"
      />

      {/* Final output box */}
      <rect
        x="530"
        y="381"
        width="210"
        height="40"
        rx="8"
        fill={accent}
        fillOpacity="0.1"
        stroke={accent}
        strokeWidth="1.9"
      />
      <text x="635" y="406" textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="700" fill={ink}>
        out_3 = [1.7064, 0.3754]
      </text>

      {/* Bottom strip */}
      <rect x="20" y="432" width="720" height="44" rx="6" fill={surface} stroke={edge} strokeWidth="1.1" />
      <text x="380" y="450" textAnchor="middle" fontSize="11.5" fill={ink}>
        Started at x_3 = [1.0, 1.0] → moved toward "river" value [2.0, 0.0].
      </text>
      <text x="380" y="467" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        Verified vs F.scaled_dot_product_attention: max diff 1.19 × 10⁻⁷.
      </text>
    </svg>
  );
}
