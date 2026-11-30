export default function Ch3102SoftLookup() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const grid = 'var(--cds-chart-grid)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const border = 'var(--cds-border)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const hardRows = [
    { key: '"the"', match: '✗', hit: false },
    { key: '"river"', match: '✓ (1.0)', hit: true },
    { key: '"near"', match: '✗', hit: false },
    { key: '"bank"', match: '✗', hit: false },
  ];

  const softRows = [
    { idx: 0, tok: '"the"', k: '[0.0, 0.5]', s: '0.3536', w: 0.0526, wStr: '0.0526', v: '[0.5, 1.0]', hit: false },
    { idx: 1, tok: '"river"', k: '[2.0, 0.0]', s: '2.8284', w: 0.6246, wStr: '0.6246', v: '[2.0, 0.0]', hit: true },
    { idx: 2, tok: '"near"', k: '[0.5, 0.5]', s: '1.0607', w: 0.1066, wStr: '0.1066', v: '[1.0, 1.0]', hit: false },
    { idx: 3, tok: '"bank"', k: '[1.0, 0.5]', s: '1.7678', w: 0.2162, wStr: '0.2162', v: '[1.5, 1.0]', hit: false },
  ];

  // Top panel (Hard lookup) geometry
  const p1Y = 48;
  const p1H = 148;
  const hardRowY = (i) => p1Y + 34 + i * 26;

  // Bottom panel (Soft lookup) geometry
  const p2Y = 212;
  const p2H = 248;
  const softRowY = (i) => p2Y + 46 + i * 44;

  return (
    <svg
      viewBox="0 0 760 502"
      role="img"
      aria-label="Attention as a soft dictionary lookup compared with a Python dict hard lookup. Hard lookup checks exact equality for river, returning only one value or KeyError. Soft lookup scores query q_3 for bank equals [2.0, 1.0] against all four keys via q dot k over square root of 2, giving scaled scores 0.3536, 2.8284, 1.0607, 1.7678, softmax weights 0.0526, 0.6246, 0.1066, 0.2162 summing to 1.0000, and blends all four values into out_3 equals [1.7064, 0.3754]."
      fontSize="13"
    >
      <title>Hard dictionary lookup versus soft attention lookup</title>
      <defs>
        <marker
          id="c3102-arrow"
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
          id="c3102-arrow-dark"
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
        Hard lookup (Python dict) versus soft lookup (attention)
      </text>

      {/* ==================== PANEL A: HARD LOOKUP ==================== */}
      <rect x="20" y={p1Y} width="720" height={p1H} rx="10" fill={surface} stroke={edge} strokeWidth="1.15" />
      <text x="34" y={p1Y + 21} fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        A · HARD LOOKUP (PYTHON DICT)
      </text>

      {/* Query box */}
      <rect x="34" y={p1Y + 52} width="106" height="58" rx="8" fill={bg} stroke={accent} strokeWidth="1.5" />
      <text x="87" y={p1Y + 75} textAnchor="middle" fontSize="11.5" fill={quiet}>
        query
      </text>
      <text x="87" y={p1Y + 97} textAnchor="middle" fontSize="13" fontFamily={mono} fontWeight="700" fill={ink}>
        "river"
      </text>

      {/* Arrow: exact match? */}
      <path d={`M140 ${p1Y + 81}H232`} fill="none" stroke={edge} strokeWidth="1.35" markerEnd="url(#c3102-arrow)" />
      <text x="186" y={p1Y + 72} textAnchor="middle" fontSize="11.5" fontStyle="italic" fill={quiet}>
        exact match?
      </text>

      {/* 4-row dict table */}
      <rect x="236" y={p1Y + 34} width="224" height="104" rx="6" fill={bg} stroke={edge} strokeWidth="1.15" />
      {hardRows.map((r, i) => {
        const y = hardRowY(i);
        return (
          <g key={r.key}>
            {r.hit && (
              <rect
                x="237"
                y={y + 1}
                width="222"
                height="24"
                fill={accent}
                fillOpacity="0.1"
              />
            )}
            {i > 0 && <line x1="236" y1={y} x2="460" y2={y} stroke={border} strokeWidth="1" />}
            <text
              x="250"
              y={y + 17}
              fontSize="12"
              fontFamily={mono}
              fontWeight={r.hit ? '700' : '400'}
              fill={r.hit ? ink : quiet}
            >
              {r.key}
            </text>
            <text x="330" y={y + 17} fontSize="11.5" fill={quiet}>
              → val_{i}
            </text>
            <text
              x="448"
              y={y + 17}
              textAnchor="end"
              fontSize="12"
              fontFamily={mono}
              fontWeight={r.hit ? '700' : '400'}
              fill={r.hit ? ink : quiet}
            >
              {r.match}
            </text>
          </g>
        );
      })}

      {/* Arrow from matched row to output */}
      <path
        d={`M460 ${hardRowY(1) + 13}H512`}
        fill="none"
        stroke={accent}
        strokeWidth="1.6"
        markerEnd="url(#c3102-arrow-dark)"
      />

      {/* Hard output box */}
      <rect x="516" y={p1Y + 50} width="208" height="62" rx="8" fill={bg} stroke={edge} strokeWidth="1.25" />
      <text x="620" y={p1Y + 75} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        returns only one value
      </text>
      <text x="620" y={p1Y + 97} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        (or raises KeyError)
      </text>

      {/* ==================== PANEL B: SOFT LOOKUP ==================== */}
      <rect x="20" y={p2Y} width="720" height={p2H} rx="10" fill={bg} stroke={accent} strokeWidth="1.35" />
      <text x="34" y={p2Y + 22} fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        B · SOFT LOOKUP (ATTENTION)
      </text>

      {/* Column headings inside panel B */}
      <g fontSize="11.5" fill={quiet} textAnchor="middle">
        <text x="234" y={p2Y + 38}>keys k_j</text>
        <text x="322" y={p2Y + 38}>q·k / √2</text>
        <text x="454" y={p2Y + 38}>weights (sum = 1)</text>
        <text x="564" y={p2Y + 38}>× values v_j</text>
      </g>

      {/* Query box */}
      <rect
        x="32"
        y={p2Y + 86}
        width="108"
        height="88"
        rx="8"
        fill={accent}
        fillOpacity="0.08"
        stroke={accent}
        strokeWidth="1.75"
      />
      <text x="86" y={p2Y + 108} textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        q_3 ("bank")
      </text>
      <text x="86" y={p2Y + 126} textAnchor="middle" fontSize="12" fontFamily={mono} fill={ink}>
        [2.0, 1.0]
      </text>
      <text x="86" y={p2Y + 146} textAnchor="middle" fontSize="11.5" fontStyle="italic" fill={quiet}>
        what am I
      </text>
      <text x="86" y={p2Y + 162} textAnchor="middle" fontSize="11.5" fontStyle="italic" fill={quiet}>
        looking for?
      </text>

      {/* Label over fan arrows */}
      <text x="163" y={p2Y + 60} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        q·k/√2
      </text>

      {/* Softmax box */}
      <rect x="360" y={softRowY(0)} width="30" height={softRowY(3) + 36 - softRowY(0)} rx="6" fill={surface} stroke={accent} strokeWidth="1.4" />
      <text
        x="375"
        y={(softRowY(0) + softRowY(3) + 36) / 2}
        textAnchor="middle"
        fontSize="12"
        fontFamily={mono}
        fontWeight="700"
        fill={ink}
        transform={`rotate(-90 375 ${(softRowY(0) + softRowY(3) + 36) / 2})`}
      >
        softmax
      </text>

      {/* Four key -> score -> weight -> value rows */}
      {softRows.map((r, i) => {
        const y = softRowY(i);
        const cy = y + 18;
        const barMax = 48;
        const barW = Math.max(2, r.w * barMax);
        return (
          <g key={r.tok}>
            {/* Fan arrow from query to key */}
            <path
              d={`M140 ${p2Y + 130}C160 ${p2Y + 130} 162 ${cy} 184 ${cy}`}
              fill="none"
              stroke={r.hit ? accent : edge}
              strokeWidth={r.hit ? 1.75 : 1.15}
              markerEnd={r.hit ? 'url(#c3102-arrow-dark)' : 'url(#c3102-arrow)'}
            />

            {/* Key box */}
            <rect
              x="186"
              y={y}
              width="96"
              height="36"
              rx="6"
              fill={r.hit ? accent : surface}
              fillOpacity={r.hit ? 0.1 : 1}
              stroke={r.hit ? accent : edge}
              strokeWidth={r.hit ? 1.7 : 1.1}
            />
            <text x="234" y={y + 15} textAnchor="middle" fontSize="11.5" fontWeight={r.hit ? '700' : '600'} fill={ink}>
              k_{r.idx} {r.tok}
            </text>
            <text x="234" y={y + 30} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
              {r.k}
            </text>

            {/* Key -> score connector */}
            <line x1="282" y1={cy} x2="294" y2={cy} stroke={edge} strokeWidth="1.15" />

            {/* Scaled score */}
            <rect
              x="294"
              y={y + 5}
              width="54"
              height="26"
              rx="4"
              fill={bg}
              stroke={r.hit ? accent : border}
              strokeWidth={r.hit ? 1.4 : 1}
            />
            <text
              x="321"
              y={cy + 4}
              textAnchor="middle"
              fontSize="11.5"
              fontFamily={mono}
              fontWeight={r.hit ? '700' : '400'}
              fill={ink}
            >
              {r.s}
            </text>

            {/* Score -> softmax */}
            <line x1="348" y1={cy} x2="360" y2={cy} stroke={edge} strokeWidth="1.15" />

            {/* Softmax -> weight */}
            <line x1="390" y1={cy} x2="402" y2={cy} stroke={edge} strokeWidth="1.15" />

            {/* Weight bar + exact number */}
            <rect x="402" y={y + 11} width={barMax} height="14" rx="2" fill={surface} stroke={grid} strokeWidth="1" />
            <rect
              x="402"
              y={y + 11}
              width={barW.toFixed(1)}
              height="14"
              rx="2"
              fill={r.hit ? accent : cat2}
            />
            <text
              x="456"
              y={cy + 4}
              fontSize="11.5"
              fontFamily={mono}
              fontWeight={r.hit ? '700' : '400'}
              fill={ink}
            >
              {r.wStr}
            </text>

            {/* Multiply symbol */}
            <text x="514" y={cy + 4} textAnchor="middle" fontSize="12" fill={quiet}>
              ×
            </text>

            {/* Value box */}
            <rect
              x="524"
              y={y + 4}
              width="82"
              height="28"
              rx="5"
              fill={r.hit ? accent : surface}
              fillOpacity={r.hit ? 0.08 : 1}
              stroke={r.hit ? accent : edge}
              strokeWidth={r.hit ? 1.5 : 1.1}
            />
            <text
              x="565"
              y={cy + 4}
              textAnchor="middle"
              fontSize="11.5"
              fontFamily={mono}
              fontWeight={r.hit ? '700' : '400'}
              fill={ink}
            >
              {r.v}
            </text>

            {/* Fan merge into sum -> output */}
            <path
              d={`M606 ${cy}C620 ${cy} 620 ${p2Y + 130} 632 ${p2Y + 130}`}
              fill="none"
              stroke={r.hit ? accent : edge}
              strokeWidth={r.hit ? 1.65 : 1.15}
            />
          </g>
        );
      })}

      {/* Sum note under weights */}
      <text x="454" y={p2Y + 234} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
        sum = 1.0000
      </text>

      {/* Sum circle and arrow to output */}
      <circle cx="634" cy={p2Y + 130} r="11" fill={bg} stroke={accent} strokeWidth="1.4" />
      <text x="634" y={p2Y + 134} textAnchor="middle" fontSize="12" fontWeight="700" fill={ink}>
        Σ
      </text>
      <path d={`M645 ${p2Y + 130}H655`} fill="none" stroke={accent} strokeWidth="1.5" markerEnd="url(#c3102-arrow-dark)" />

      {/* Output box */}
      <rect
        x="657"
        y={p2Y + 94}
        width="74"
        height="72"
        rx="8"
        fill={accent}
        fillOpacity="0.08"
        stroke={accent}
        strokeWidth="1.8"
      />
      <text x="694" y={p2Y + 114} textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        out_3
      </text>
      <text x="694" y={p2Y + 134} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
        [1.7064,
      </text>
      <text x="694" y={p2Y + 150} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
        0.3754]
      </text>

      {/* Footer note */}
      <text x="20" y="486" fontSize="11.5" fill={quiet}>
        Three separate projections (W_q, W_k, W_v) let matching features (K) differ from carried features (V).
      </text>
    </svg>
  );
}
