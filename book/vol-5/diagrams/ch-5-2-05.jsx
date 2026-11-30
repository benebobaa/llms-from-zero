export default function Ch5205ChinchillaPublished() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const cat1 = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const cat4 = 'var(--cds-chart-categorical-4)';
  const refLine = 'var(--cds-chart-reference)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // Cited published numbers from the papers and chapter text (not run here)
  const models = [
    { name: 'Gopher', detail: '280 B · 300 B tok', ratio: 1.07, ratioLabel: '1.07', kind: 'below' },
    { name: 'GPT-3', detail: '175 B · 300 B tok', ratio: 1.71, ratioLabel: '1.71', kind: 'below' },
    { name: 'Chinchilla', detail: '70 B · 1.4 T tok', ratio: 20, ratioLabel: '20', kind: 'optimal' },
    { name: 'LLaMA 7B', detail: '7 B · 1 T tok', ratio: 143, ratioLabel: '143', kind: 'above' },
    { name: 'Llama 3 8B', detail: '8 B · over 15 T tok', ratio: 1875, ratioLabel: 'over 1,875', kind: 'above', over: true },
  ];

  const plotX = 186;
  const plotW = 544; // log10 from 0 (1) to 4 (10,000) -> 136 px per decade
  const plotTop = 96;
  const rowPitch = 52;
  const barH = 30;
  const plotBottom = plotTop + models.length * rowPitch - 8; // 348

  const toX = (v) => plotX + (Math.log10(v) / 4) * plotW;
  const xTicks = [
    { v: 1, label: '1' },
    { v: 10, label: '10' },
    { v: 100, label: '100' },
    { v: 1000, label: '1,000' },
    { v: 10000, label: '10,000' },
  ];

  const halo = { stroke: bg, strokeWidth: 3.5, paintOrder: 'stroke' };

  const title =
    'The compute-optimal ratio is about 20 tokens per parameter; GPT-3 and Gopher were far below it, and modern small models are far above it.';

  return (
    <svg
      viewBox="0 0 760 444"
      role="img"
      aria-label={`Chinchilla tokens per parameter of published models (published, not run here): ${title} Horizontal log-scale bar chart from 1 to 10,000 tokens per parameter: Gopher (280 B parameters, 300 B tokens) 1.07; GPT-3 (175 B, 300 B) 1.71; Chinchilla (70 B, 1.4 T) 20, same compute as Gopher (roughly 6 N D equals 5.9e23 vs 5.0e23 FLOP by the 6ND rule); LLaMA 7B (7 B, 1 T) 143; Llama 3 8B (8 B, over 15 T) over 1,875. Dashed vertical line at 20 marks Chinchilla's ratio. Why go past 20: training is 6 N per token, serving is 2 N per token paid per request. The ratio is a summary of fits made at 70 M to 16 B parameters, extrapolated beyond that.`}
      fontSize="13"
    >
      <title>{title}</title>
      <defs>
        <pattern id="c525-above-hatch" patternUnits="userSpaceOnUse" width="6" height="6" patternTransform="rotate(45)">
          <rect width="6" height="6" fill={bg} />
          <line x1="0" y1="0" x2="0" y2="6" stroke={cat2} strokeWidth="2.1" />
        </pattern>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Chinchilla: training tokens per parameter of published models
      </text>
      <text x="20" y="48" fontSize="11.5" fontStyle="italic" fill={quiet}>
        published (papers), not run here · horizontal log scale (1 to 10,000)
      </text>

      {/* Grid lines and x ticks */}
      {xTicks.map((t) => (
        <g key={`xt-${t.v}`}>
          <line x1={toX(t.v)} y1={plotTop - 6} x2={toX(t.v)} y2={plotBottom} stroke={grid} strokeWidth="1" />
          <text x={toX(t.v)} y={plotBottom + 18} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {t.label}
          </text>
        </g>
      ))}
      <text x={plotX + plotW / 2} y={plotBottom + 38} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        training tokens per parameter (log scale)
      </text>

      {/* Axes */}
      <line x1={plotX} y1={plotTop - 6} x2={plotX} y2={plotBottom} stroke={edge} strokeWidth="1.25" />
      <line x1={plotX} y1={plotBottom} x2={plotX + plotW} y2={plotBottom} stroke={edge} strokeWidth="1.25" />

      {/* Vertical dashed reference line at 20 */}
      <line
        x1={toX(20)}
        y1={plotTop - 16}
        x2={toX(20)}
        y2={plotBottom}
        stroke={refLine}
        strokeWidth="1.5"
        strokeDasharray="6 4"
      />
      <text x={toX(20)} y={plotTop - 22} textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>
        Chinchilla&apos;s ratio (~20)
      </text>

      {/* Bars */}
      {models.map((m, i) => {
        const y = plotTop + i * rowPitch + 4;
        const barW = Math.max(4, toX(m.ratio) - plotX);
        const fill = m.kind === 'optimal' ? cat1 : m.kind === 'above' ? 'url(#c525-above-hatch)' : cat4;
        const stroke = m.kind === 'optimal' ? cat1 : m.kind === 'above' ? cat2 : edge;
        const xEnd = plotX + barW;

        return (
          <g key={m.name}>
            <text x={plotX - 10} y={y + 13} textAnchor="end" fontSize="12.5" fontWeight="700" fill={ink}>
              {m.name}
            </text>
            <text x={plotX - 10} y={y + 29} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
              {m.detail}
            </text>

            <rect
              x={plotX}
              y={y}
              width={barW}
              height={barH}
              fill={fill}
              stroke={stroke}
              strokeWidth={m.kind === 'optimal' ? 1.5 : 1.2}
            />

            {/* Open arrow cap for "over 1,875" */}
            {m.over && (
              <path
                d={`M${xEnd + 2} ${y + barH / 2}H${xEnd + 12}M${xEnd + 8} ${y + barH / 2 - 4}L${xEnd + 13} ${y + barH / 2}L${xEnd + 8} ${y + barH / 2 + 4}`}
                fill="none"
                stroke={cat1}
                strokeWidth="1.5"
              />
            )}

            <text
              x={m.over ? xEnd + 18 : xEnd + 8}
              y={y + 19}
              fontSize="12"
              fontFamily={mono}
              fontWeight="700"
              fill={ink}
              {...halo}
            >
              {m.ratioLabel}
            </text>

            {/* Note next to Chinchilla bar */}
            {m.name === 'Chinchilla' && (
              <g>
                <text x={xEnd + 36} y={y + 12} fontSize="11.5" fontWeight="600" fill={ink} {...halo}>
                  same compute as Gopher
                </text>
                <text x={xEnd + 36} y={y + 28} fontSize="11.5" fill={quiet} {...halo}>
                  (~6 N D = 5.9e23 vs 5.0e23 FLOP, by the 6ND rule)
                </text>
              </g>
            )}
          </g>
        );
      })}

      {/* Right callout box: why go past 20? */}
      <g>
        <rect x="454" y="96" width="276" height="86" rx="8" fill={surface} stroke={cat1} strokeWidth="1.3" />
        <text x="468" y="117" fontSize="12" fontWeight="700" fill={ink}>
          Why go past 20?
        </text>
        <text x="468" y="138" fontSize="11.5" fontFamily={mono} fill={ink}>
          training: 6 N per token
        </text>
        <text x="468" y="156" fontSize="11.5" fontFamily={mono} fill={ink}>
          serving:  2 N per token,
        </text>
        <text x="468" y="173" fontSize="11.5" fill={quiet}>
          paid per request (often dominates)
        </text>
      </g>

      {/* Footnote */}
      <text x="20" y="416" fontSize="11.5" fill={quiet}>
        Published (papers), not run here. The ratio is a summary of fits made at 70 M–16 B parameters; extrapolated beyond that.
      </text>
      <text x="20" y="433" fontSize="11.5" fill={quiet}>
        Bars: light grey = below 20; solid black = Chinchilla (~20); hatched = trained past 20 for serving.
      </text>
    </svg>
  );
}
