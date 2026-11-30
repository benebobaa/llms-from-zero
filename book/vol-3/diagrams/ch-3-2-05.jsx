export default function Ch3205LayerNormWorked() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const border = 'var(--cds-border)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // Top pipeline: 4 horizontal 4-cell vector bars stacked top-to-bottom
  const vecX = 186;
  const cellW = 62;
  const vecW = cellW * 4; // 248
  const cellH = 34;
  const callX = 452;

  const steps = [
    {
      y: 60,
      title: '1 · Input x',
      cells: ['3.0', '9.0', '11.0', '17.0'],
      hot: false,
      note: ['μ = (3 + 9 + 11 + 17) / 4 = 10.0'],
    },
    {
      y: 124,
      title: '2 · Centre  x − μ',
      cells: ['−7.0', '−1.0', '+1.0', '+7.0'],
      hot: false,
      note: ['σ² = (49 + 1 + 1 + 49) / 4 = 25.0', '√(σ² + 10⁻⁵) = 5.000001'],
    },
    {
      y: 192,
      title: '3 · Normalise  x̂',
      sub: '(x − μ) / σ',
      cells: ['−1.4', '−0.2', '+0.2', '+1.4'],
      hot: true,
      badge: 'mean 0.0, var 1.0',
    },
    {
      y: 260,
      title: '4 · Affine  γ·x̂ + β',
      cells: ['−2.8', '+0.9', '−0.3', '+2.35'],
      hot: false,
      note: ['γ = [2.0, 0.5, 1.0, 1.5]', 'β = [0.0, 1.0, −0.5, 0.25]'],
    },
  ];

  // Bottom-right grid geometry: 3 token rows × 4 feature columns
  const gridX = 458;
  const gridY = 398;
  const gCellW = 34;
  const gCellH = 22;

  const title =
    'LayerNorm centres and rescales each token vector across its own features (dim = -1), making the normalised output invariant to overall scale or shift, then applies learnable gamma and beta.';

  return (
    <svg
      viewBox="0 0 760 564"
      role="img"
      aria-label={`LayerNorm worked step by step on x = [3, 9, 11, 17]: ${title} Step 1 input [3.0, 9.0, 11.0, 17.0] has mean 10.0; Step 2 centred [-7.0, -1.0, +1.0, +7.0] has variance 25.0 and standard deviation 5.000001; Step 3 normalised x_hat = [-1.4, -0.2, +0.2, +1.4] has mean 0.0 and variance 1.0; Step 4 affine gamma * x_hat + beta with gamma = [2.0, 0.5, 1.0, 1.5] and beta = [0.0, 1.0, -0.5, 0.25] gives [-2.8, +0.9, -0.3, +2.35]. Bottom-left shows scale and shift invariance: [3, 9, 11, 17], 10*x, and x+100 all map to the same x_hat (max diff <= 3.58e-07). Bottom-right compares LayerNorm along feature dim = -1 (per token, works at B = 1, zero leak) against wrong dim / BatchNorm along batch dim = 0 (collapses to 0 at B = 1, Lab 3.2 9b).`}
      fontSize="13"
    >
      <title>{title}</title>
      <defs>
        <marker
          id="c325-arrow"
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
          id="c325-arrow-dark"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
        <pattern id="c325-col-hatch" patternUnits="userSpaceOnUse" width="6" height="6" patternTransform="rotate(45)">
          <rect width="6" height="6" fill={bg} />
          <line x1="0" y1="0" x2="0" y2="6" stroke={cat2} strokeWidth="1.4" />
        </pattern>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        LayerNorm worked step by step on x = [3, 9, 11, 17]
      </text>

      {/* ==================== TOP: WORKED PIPELINE ==================== */}
      <text x="20" y="48" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.05em" fill={quiet}>
        STEP-BY-STEP ARITHMETIC (ONE TOKEN VECTOR, d = 4)
      </text>

      {/* Downward arrows between vector bars */}
      {steps.slice(0, -1).map((s, i) => (
        <path
          key={`arr-${i}`}
          d={`M${vecX + vecW / 2} ${s.y + cellH}V${steps[i + 1].y - 2}`}
          fill="none"
          stroke={edge}
          strokeWidth="1.4"
          markerEnd="url(#c325-arrow)"
        />
      ))}

      {steps.map((s) => (
        <g key={s.title}>
          {/* Left label */}
          <text x="20" y={s.sub ? s.y + 15 : s.y + 21} fontSize="12.5" fontWeight="600" fill={ink}>
            {s.title}
          </text>
          {s.sub && (
            <text x="20" y={s.y + 31} fontSize="11.5" fontFamily={mono} fill={quiet}>
              {s.sub}
            </text>
          )}

          {/* 4-cell horizontal vector box */}
          <rect
            x={vecX}
            y={s.y}
            width={vecW}
            height={cellH}
            rx="6"
            fill={s.hot ? accent : surface}
            fillOpacity={s.hot ? 0.09 : 1}
            stroke={s.hot ? accent : edge}
            strokeWidth={s.hot ? 1.85 : 1.25}
          />
          {[1, 2, 3].map((k) => (
            <line
              key={`div-${s.y}-${k}`}
              x1={vecX + k * cellW}
              y1={s.y}
              x2={vecX + k * cellW}
              y2={s.y + cellH}
              stroke={s.hot ? accent : border}
              strokeWidth="1"
              strokeOpacity={s.hot ? 0.45 : 1}
            />
          ))}
          {s.cells.map((v, idx) => (
            <text
              key={`${s.y}-c-${idx}`}
              x={vecX + idx * cellW + cellW / 2}
              y={s.y + 21}
              textAnchor="middle"
              fontSize="12"
              fontFamily={mono}
              fontWeight={s.hot ? '700' : '600'}
              fill={ink}
            >
              {v}
            </text>
          ))}

          {/* Side callout */}
          {s.note && (
            <g fontSize="11.5" fontFamily={mono} fill={ink}>
              {s.note.map((ln, idx) => (
                <text
                  key={`${s.y}-n-${idx}`}
                  x={callX}
                  y={s.note.length === 1 ? s.y + 21 : s.y + 14 + idx * 17}
                  fill={idx === 0 ? ink : quiet}
                >
                  {ln}
                </text>
              ))}
            </g>
          )}
          {s.badge && (
            <g>
              <rect x={callX} y={s.y + 3} width="176" height="28" rx="6" fill={bg} stroke={accent} strokeWidth="1.4" />
              <text x={callX + 88} y={s.y + 21} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
                ✓ {s.badge}
              </text>
            </g>
          )}
        </g>
      ))}

      {/* Divider between Top and Bottom insets */}
      <line x1="20" y1="316" x2="740" y2="316" stroke={grid} strokeWidth="1.2" />

      {/* ==================== BOTTOM-LEFT: INVARIANCE ==================== */}
      <rect x="20" y="332" width="374" height="216" rx="8" fill={surface} stroke={edge} strokeWidth="1.2" />
      <text x="34" y="354" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.04em" fill={ink}>
        SCALE &amp; SHIFT INVARIANCE (LAB 3.2)
      </text>

      {/* Three stacked input strips */}
      {[
        { y: 374, txt: '[3, 9, 11, 17]' },
        { y: 416, txt: '10·x = [30, 90, 110, 170]' },
        { y: 458, txt: 'x+100 = [103, 109, 111, 117]' },
      ].map((strip) => (
        <g key={strip.txt}>
          <rect x="32" y={strip.y} width="206" height="28" rx="5" fill={bg} stroke={edge} strokeWidth="1.15" />
          <text x="135" y={strip.y + 18} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
            {strip.txt}
          </text>
        </g>
      ))}

      {/* Converging arrows into single normalised box */}
      <g fill="none" stroke={accent} strokeWidth="1.35">
        <path d="M238 388H252V430H264" markerEnd="url(#c325-arrow-dark)" />
        <path d="M238 430H264" markerEnd="url(#c325-arrow-dark)" />
        <path d="M238 472H252V430H264" />
      </g>

      {/* Single converged output box */}
      <rect x="266" y="400" width="116" height="60" rx="6" fill={bg} stroke={accent} strokeWidth="1.8" />
      <text x="324" y="424" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        [−1.4, −0.2,
      </text>
      <text x="324" y="444" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        +0.2, +1.4]
      </text>

      {/* Invariance summary badge */}
      <rect x="32" y="502" width="350" height="32" rx="6" fill={bg} stroke={accent} strokeWidth="1.2" />
      <text x="207" y="522" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
        same x̂  (max diff ≤ 3.58e-07)
      </text>

      {/* ==================== BOTTOM-RIGHT: DIM = -1 vs DIM = 0 ==================== */}
      <rect x="406" y="332" width="334" height="216" rx="8" fill={surface} stroke={edge} strokeWidth="1.2" />
      <text x="420" y="354" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.04em" fill={ink}>
        FEATURE DIM (-1) vs BATCH DIM (0)
      </text>

      {/* Grid axis labels */}
      <text x={gridX + gCellW * 2} y={gridY - 10} textAnchor="middle" fontSize="11.5" fill={quiet}>
        features (d = 4) →
      </text>
      <text
        x="424"
        y={gridY + gCellH * 1.5}
        textAnchor="middle"
        fontSize="11.5"
        fill={quiet}
        transform={`rotate(-90 424 ${gridY + gCellH * 1.5})`}
      >
        batch B
      </text>

      {/* Base 3×4 grid */}
      <rect x={gridX} y={gridY} width={gCellW * 4} height={gCellH * 3} fill={bg} stroke={edge} strokeWidth="1.15" />
      {[1, 2].map((r) => (
        <line
          key={`gr-${r}`}
          x1={gridX}
          y1={gridY + r * gCellH}
          x2={gridX + gCellW * 4}
          y2={gridY + r * gCellH}
          stroke={grid}
          strokeWidth="1"
        />
      ))}
      {[1, 2, 3].map((c) => (
        <line
          key={`gc-${c}`}
          x1={gridX + c * gCellW}
          y1={gridY}
          x2={gridX + c * gCellW}
          y2={gridY + gCellH * 3}
          stroke={grid}
          strokeWidth="1"
        />
      ))}

      {/* Highlighted vertical column (col 2): BatchNorm / dim = 0 */}
      <rect
        x={gridX + gCellW * 2}
        y={gridY}
        width={gCellW}
        height={gCellH * 3}
        fill="url(#c325-col-hatch)"
        stroke={cat2}
        strokeWidth="1.8"
        strokeDasharray="4 2.5"
      />

      {/* Highlighted horizontal row (row 0): LayerNorm / dim = -1 */}
      <rect
        x={gridX}
        y={gridY}
        width={gCellW * 4}
        height={gCellH}
        fill={accent}
        fillOpacity="0.14"
        stroke={accent}
        strokeWidth="2.1"
      />

      {/* Tiny row/col tags */}
      <text x={gridX + gCellW * 4 + 8} y={gridY + 15} fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        dim = -1
      </text>
      <text x={gridX + gCellW * 4 + 8} y={gridY + 33} fontSize="11.5" fill={quiet}>
        (one token)
      </text>
      <text x={gridX + gCellW * 2.5} y={gridY + gCellH * 3 + 16} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        dim = 0
      </text>

      {/* Explanatory key below grid */}
      <g fontSize="11.5">
        <rect x="420" y="486" width="12" height="12" fill={accent} fillOpacity="0.18" stroke={accent} strokeWidth="1.8" />
        <text x="438" y="496" fontWeight="600" fill={ink}>
          LayerNorm (dim=-1): per token — B=1 ok, 0 leak
        </text>
        <rect
          x="420"
          y="510"
          width="12"
          height="12"
          fill="url(#c325-col-hatch)"
          stroke={cat2}
          strokeWidth="1.5"
          strokeDasharray="3 2"
        />
        <text x="438" y="520" fill={quiet}>
          Wrong dim / BatchNorm (dim=0): collapses
        </text>
        <text x="438" y="536" fill={quiet}>
          to 0 at B = 1 (Lab 3.2 9b)
        </text>
      </g>
    </svg>
  );
}
