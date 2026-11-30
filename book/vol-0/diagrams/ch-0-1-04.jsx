export default function Ch0104MemoryHierarchy() {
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

  const cx = 212;
  const labelX = 356;

  const tiers = [
    {
      y: 58,
      h: 46,
      w: 72,
      barText: 'SRAM',
      barFill: accent,
      barStroke: accent,
      barTextFill: bg,
      title: 'Registers + shared memory / L1 (SRAM)',
      lines: ['RTX 3060: 28 SMs, each 256 KB regs + 128 KB L1/shared'],
    },
    {
      y: 118,
      h: 44,
      w: 114,
      barText: 'L2 cache',
      barFill: cat2,
      barStroke: cat2,
      barTextFill: bg,
      title: 'L2 cache',
      lines: ['2.25 MiB (RTX 3060, as its driver reports) · 50 MB (H100 SXM)'],
    },
    {
      y: 176,
      h: 58,
      w: 162,
      barText: 'GPU memory',
      barFill: cat3,
      barStroke: cat2,
      barTextFill: bg,
      title: 'GPU memory',
      lines: [
        'GDDR6 12 GB at 360 GB/s (RTX 3060)',
        'HBM3 80 GB at 3.35 TB/s (H100 SXM)',
      ],
    },
    {
      y: 248,
      h: 44,
      w: 204,
      barText: 'PCIe link',
      barFill: cat4,
      barStroke: edge,
      barTextFill: ink,
      title: 'PCIe link to the CPU',
      lines: ['tens of GB/s'],
    },
    {
      y: 306,
      h: 46,
      w: 244,
      barText: 'CPU + DRAM',
      barFill: surface,
      barStroke: edge,
      barTextFill: ink,
      title: 'CPU + system DRAM',
      lines: ['laptop LPDDR ~68 GB/s on an Apple M1'],
    },
  ];

  return (
    <svg
      viewBox="0 0 760 392"
      role="img"
      aria-label="Where the numbers live: GPU and CPU memory hierarchy from fastest smallest SRAM at the top to biggest system DRAM at the bottom"
      fontSize="13"
    >
      <defs>
        <marker
          id="mem-arrow"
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
        Where the numbers live: the memory hierarchy
      </text>

      {/* Side double-headed arrow: faster ↑ · bigger ↓ */}
      <text
        x="48"
        y="66"
        textAnchor="middle"
        fontSize="11.5"
        fontWeight="600"
        fill={ink}
      >
        faster ↑
      </text>
      <line
        x1="48"
        y1="80"
        x2="48"
        y2="328"
        stroke={accent}
        strokeWidth="1.5"
        markerStart="url(#mem-arrow)"
        markerEnd="url(#mem-arrow)"
      />
      <text
        x="48"
        y="348"
        textAnchor="middle"
        fontSize="11.5"
        fontWeight="600"
        fill={quiet}
      >
        bigger ↓
      </text>

      {/* Stacked widening bars + aligned descriptions */}
      {tiers.map((t) => {
        const bx = cx - t.w / 2;
        const midY = t.y + t.h / 2;
        return (
          <g key={t.barText}>
            <rect
              x={bx}
              y={t.y}
              width={t.w}
              height={t.h}
              rx="6"
              fill={t.barFill}
              stroke={t.barStroke}
              strokeWidth="1.25"
            />
            <text
              x={cx}
              y={midY + 4.5}
              textAnchor="middle"
              fontSize="12"
              fontWeight="600"
              fill={t.barTextFill}
            >
              {t.barText}
            </text>

            {/* Hairline connector to right column */}
            <line
              x1={bx + t.w + 4}
              y1={midY}
              x2={labelX - 8}
              y2={midY}
              stroke={border}
              strokeWidth="1.25"
              strokeDasharray="3 3"
            />

            {/* Description text */}
            <text
              x={labelX}
              y={t.lines.length === 2 ? t.y + 16 : t.y + 18}
              fontSize="13"
              fontWeight="600"
              fill={ink}
            >
              {t.title}
            </text>
            {t.lines.map((line, i) => (
              <text
                key={line}
                x={labelX}
                y={(t.lines.length === 2 ? t.y + 34 : t.y + 36) + i * 16}
                fontSize="11.5"
                fill={quiet}
              >
                {line}
              </text>
            ))}
          </g>
        );
      })}

      {/* Source note */}
      <text x="20" y="380" fontSize="11.5" fill={quiet}>
        RTX 3060: NVIDIA specifications and its driver; H100 SXM: NVIDIA specifications; M1: Apple
      </text>
    </svg>
  );
}
