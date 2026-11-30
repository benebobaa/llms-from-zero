export default function Ch2308LogitsMemory() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const refLine = 'var(--cds-chart-reference)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const bars = [
    { label: '8 × 1,024 · V = 50,257 (GPT-2)', gb: 1.65, hot: false },
    { label: '8 × 1,024 · V = 200,000', gb: 6.55, hot: false },
    { label: '8 × 2,048 · V = 128,256 (Llama 3)', gb: 8.41, hot: true },
    { label: '16 × 2,048 · V = 200,000', gb: 26.21, hot: true },
  ];

  const padLeft = 248;
  const padRight = 64;
  const plotW = 760 - padLeft - padRight;
  const plotTop = 64;
  const rowH = 54;
  const barH = 28;
  const plotH = bars.length * rowH + 12;
  const plotBot = plotTop + plotH;

  const X_MAX = 28;
  const toX = (gb) => padLeft + (gb / X_MAX) * plotW;
  const xTicks = [0, 4, 8, 12, 16, 20, 24, 28];
  const refX = toX(12);

  return (
    <svg
      viewBox="0 0 760 342"
      role="img"
      aria-label="Horizontal bar chart comparing float32 logits tensor memory (4 bytes per element, 1 GB equals 10 to the 9 bytes) against a 12 GB RTX 3060: 8 by 1,024 with V = 50,257 (GPT-2) is 1.65 GB; 8 by 1,024 with V = 200,000 is 6.55 GB; 8 by 2,048 with V = 128,256 (Llama 3) is 8.41 GB; 16 by 2,048 with V = 200,000 is 26.21 GB, more than double the 12 GB RTX 3060 total VRAM reference line. Logits tensor only; backprop needs another tensor of the same size for the gradient."
      fontSize="13"
    >
      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Float32 logits memory across vocabulary sizes vs. a 12 GB RTX 3060
      </text>

      {/* Grid lines & x-axis ticks */}
      {xTicks.map((t) => (
        <g key={`xt-${t}`}>
          <line x1={toX(t)} y1={plotTop} x2={toX(t)} y2={plotBot} stroke={t === 0 ? edge : grid} strokeWidth={t === 0 ? 1.4 : 1} />
          <text x={toX(t)} y={plotBot + 17} textAnchor="middle" fontSize="11" fontFamily={mono} fill={quiet}>
            {t} GB
          </text>
        </g>
      ))}

      {/* Bars */}
      {bars.map((b, i) => {
        const y = plotTop + 14 + i * rowH;
        const w = toX(b.gb) - padLeft;
        return (
          <g key={b.label}>
            <text x={padLeft - 12} y={y + barH / 2 + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fontWeight={b.hot ? 700 : 500} fill={ink}>
              {b.label}
            </text>
            <rect
              x={padLeft}
              y={y}
              width={w}
              height={barH}
              rx="3"
              fill={b.gb > 12 ? accent : b.hot ? cat2 : cat2}
              fillOpacity={b.gb > 12 ? 0.92 : b.hot ? 0.65 : 0.42}
              stroke={b.gb > 12 ? accent : cat2}
              strokeWidth="1.2"
            />
            <text
              x={padLeft + w + 8}
              y={y + barH / 2 + 4}
              fontSize="12"
              fontFamily={mono}
              fontWeight="700"
              fill={ink}
            >
              {b.gb.toFixed(2)} GB
            </text>
          </g>
        );
      })}

      {/* Reference line at 12 GB */}
      <line x1={refX} y1={plotTop - 10} x2={refX} y2={plotBot} stroke={refLine} strokeWidth="2" strokeDasharray="6 4" />
      <rect x={refX - 88} y={plotTop - 26} width="192" height="18" rx="3" fill={bg} />
      <text x={refX + 6} y={plotTop - 13} textAnchor="middle" fontSize="11" fontFamily={mono} fontWeight="700" fill={ink}>
        RTX 3060 total VRAM (12 GB)
      </text>

      {/* Axis baseline */}
      <line x1={padLeft} y1={plotBot} x2={760 - padRight} y2={plotBot} stroke={edge} strokeWidth="1.2" />

      {/* Footnote */}
      <text x="20" y="330" fontSize="11.5" fill={quiet}>
        logits tensor only (4 bytes/value, 1 GB = 10⁹ bytes); backprop needs another tensor of the same size for the gradient
      </text>
    </svg>
  );
}
