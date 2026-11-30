export default function Ch2203TableGrid() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cell1 = 'var(--cds-chart-categorical-2)';
  const cell2 = 'var(--cds-chart-categorical-4)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const muted = 'var(--cds-chart-muted)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // Rows of the grid: real tokens (with a fixed height) and ellipsis rows between them.
  const rows = [
    { label: '0 "!"' },
    { gap: true },
    { label: '2576 " girl"', hot: true },
    { gap: true },
    { label: '2933 " boy"' },
    { gap: true },
    { label: '50,256 <|endoftext|>' },
  ];
  const realH = 32;
  const gapH = 24;
  const gx = 206; // grid left
  const cols = 16;
  const cw = 15;
  const gy = 98; // grid top
  const gw = cols * cw;

  let y = gy;
  const laid = rows.map((r) => {
    const h = r.gap ? gapH : realH;
    const out = { ...r, y, h };
    y += h;
    return out;
  });
  const gridBottom = y;

  // Schematic values for the highlighted row: sign and size only, no numbers are shown.
  const vals = [0.8, -0.3, 0.5, -0.9, 0.2, 0.7, -0.6, 0.4, -0.2, 0.9, -0.7, 0.3, -0.4, 0.6, 0.1, -0.8];

  // Footer stripes: a fixed pseudo-random spread (schematic, not real row positions).
  const stripes = [];
  let seed = 7;
  const barX = 20;
  const barW = 720;
  for (let i = 0; i < 31; i += 1) {
    seed = (seed * 48271) % 2147483647;
    stripes.push(barX + 4 + ((seed % 1000) / 1000) * (barW - 10));
  }

  return (
    <svg
      viewBox="0 0 760 428"
      role="img"
      aria-label="The embedding table drawn as a grid with V rows, one per token, and d columns of numbers per token. The row for token 2576, girl, is highlighted and its d cells are small squares, darker for positive and lighter for negative. Callouts: Lab 2.2 has V 8,343 and d 32, so 266,976 weights; GPT-2 small has V 50,257 and d 768, so 38,597,376 weights, about 38.6 million, 31 percent of 124 million. A step with 539 distinct tokens changes only 539 of 8,343 rows."
      fontSize="13"
    >
      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        The embedding table as a grid: V rows, d columns
      </text>

      {/* d columns bracket */}
      <path d={`M${gx} ${gy - 8}V${gy - 14}H${gx + gw}V${gy - 8}`} fill="none" stroke={edge} strokeWidth="1.25" />
      <text x={gx + gw / 2} y={gy - 22} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        d columns: numbers per token
      </text>

      {/* V rows bracket */}
      <path d={`M34 ${gy}H28V${gridBottom}H34`} fill="none" stroke={edge} strokeWidth="1.25" />
      <text
        x="18"
        y={(gy + gridBottom) / 2}
        textAnchor="middle"
        fontSize="12"
        fontWeight="600"
        fill={ink}
        transform={`rotate(-90 18 ${(gy + gridBottom) / 2})`}
      >
        V rows: one per token
      </text>

      {laid.map((r, i) =>
        r.gap ? (
          <text key={`g-${i}`} x={gx + gw / 2} y={r.y + 17} textAnchor="middle" fontSize="15" fill={quiet}>
            ⋮
          </text>
        ) : (
          <g key={`r-${i}`}>
            <text
              x={gx - 10}
              y={r.y + 20}
              textAnchor="end"
              fontSize="12"
              fontFamily={mono}
              fontWeight={r.hot ? 700 : 400}
              fill={r.hot ? ink : quiet}
            >
              {r.label}
            </text>
            {r.hot ? (
              <g>
                <rect x={gx - 1} y={r.y - 1} width={gw + 2} height={r.h + 2} fill={accent} fillOpacity="0.07" stroke={accent} strokeWidth="2.4" />
                {vals.map((v, j) => (
                  <rect
                    key={`cell-${j}`}
                    x={gx + j * cw + 1.5}
                    y={r.y + (r.h - 12) / 2}
                    width="12"
                    height="12"
                    fill={v > 0 ? cell1 : cell2}
                    fillOpacity={0.45 + Math.abs(v) * 0.55}
                    stroke={v > 0 ? accent : edge}
                    strokeWidth="0.8"
                  />
                ))}
              </g>
            ) : (
              <g>
                <rect x={gx} y={r.y} width={gw} height={r.h} fill={surface} stroke={grid} strokeWidth="1" />
                {Array.from({ length: cols - 1 }, (_, j) => (
                  <line key={`l-${j}`} x1={gx + (j + 1) * cw} y1={r.y} x2={gx + (j + 1) * cw} y2={r.y + r.h} stroke={grid} strokeWidth="0.8" />
                ))}
              </g>
            )}
          </g>
        ),
      )}
      <rect x={gx} y={gy} width={gw} height={gridBottom - gy} fill="none" stroke={edge} strokeWidth="1.2" />

      {/* legend for the cell tones */}
      <g fontSize="11.5" fill={quiet}>
        <rect x={gx} y={gridBottom + 12} width="11" height="11" fill={cell1} stroke={accent} strokeWidth="0.8" />
        <text x={gx + 17} y={gridBottom + 22}>positive</text>
        <rect x={gx + 82} y={gridBottom + 12} width="11" height="11" fill={cell2} stroke={edge} strokeWidth="0.8" />
        <text x={gx + 99} y={gridBottom + 22}>negative</text>
        <text x={gx + 164} y={gridBottom + 22}>(schematic)</text>
      </g>

      {/* right bracket and size callouts */}
      <path d={`M${gx + gw + 8} ${gy}H${gx + gw + 14}V${gridBottom}H${gx + gw + 8}`} fill="none" stroke={edge} strokeWidth="1.25" />
      <path d={`M${gx + gw + 14} ${(gy + gridBottom) / 2}H${gx + gw + 36}`} fill="none" stroke={edge} strokeWidth="1.25" />

      <g>
        <rect x="496" y="96" width="244" height="58" rx="8" fill={accent} fillOpacity="0.07" stroke={accent} strokeWidth="1.8" />
        <text x="508" y="116" fontSize="12" fontWeight="600" fill={ink}>Lab 2.2: V = 8,343, d = 32</text>
        <text x="508" y="136" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>→ 266,976 weights</text>
      </g>
      <g>
        <rect x="496" y="166" width="244" height="78" rx="8" fill={bg} stroke={edge} strokeWidth="1.25" />
        <text x="508" y="186" fontSize="12" fontWeight="600" fill={ink}>GPT-2 small: V = 50,257, d = 768</text>
        <text x="508" y="206" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>→ 38,597,376 weights</text>
        <text x="508" y="224" fontSize="12" fontFamily={mono} fill={ink}>≈ 38.6 M (31 % of 124 M)</text>
      </g>
      <path d={`M${gx + gw + 36} ${(gy + gridBottom) / 2}V125H494`} fill="none" stroke={edge} strokeWidth="1.1" strokeDasharray="3 3" />
      <path d={`M${gx + gw + 36} ${(gy + gridBottom) / 2}V205H494`} fill="none" stroke={edge} strokeWidth="1.1" strokeDasharray="3 3" />

      {/* Footer: rows touched in one step */}
      <text x="20" y="352" fontSize="12.5" fontWeight="600" fill={ink}>
        a step with 539 distinct tokens changes only 539 of 8,343 rows
      </text>
      <rect x={barX} y="362" width={barW} height="24" rx="3" fill={cell2} fillOpacity="0.45" stroke={edge} strokeWidth="1.1" />
      {stripes.map((sx, i) => (
        <rect key={`s-${i}`} x={sx} y="362" width="1.8" height="24" fill={accent} />
      ))}
      <g fontSize="11.5" fill={quiet}>
        <rect x={barX} y="398" width="14" height="10" fill={accent} />
        <text x={barX + 20} y="407">rows that got a gradient (539)</text>
        <rect x={barX + 230} y="398" width="14" height="10" fill={cell2} fillOpacity="0.45" stroke={edge} strokeWidth="0.8" />
        <text x={barX + 250} y="407">rows not read: no gradient, unchanged (schematic stripes, not real positions)</text>
      </g>
    </svg>
  );
}
