export default function Ch4201AtAGlance() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const cardTop = 160;
  const cardH = 212;
  const cardW = 165;
  const cardGap = 20;
  const cardX = (i) => 20 + i * (cardW + cardGap);

  const cards = [
    {
      tag: 'part 2',
      title: '1 · Vector add',
      sub: ['1D grid +', 'if (i < n)'],
      stat1: '336.0 GB/s',
      stat2: '= torch.add',
      notes: ['memory-bound:', '5 lines of CUDA', 'is enough'],
      focus: false,
    },
    {
      tag: 'part 3',
      title: '2 · Naive matmul',
      sub: ['strided →', 'coalesced'],
      stat1: '202.4 → 823.3',
      stat2: 'GFLOP/s (4.07×)',
      notes: ['swap x and y so', 'warps read adjacent', 'floats'],
      focus: false,
    },
    {
      tag: 'part 4',
      title: '3 · Tiled matmul',
      sub: ['__shared__ +', '2× __syncthreads()'],
      stat1: '1,099.6 GFLOP/s',
      stat2: '(5.43× · TILE=16)',
      notes: ['reuse each float 16×;', '32×32 drops occ.', 'to 66.6 % (993.3)'],
      focus: false,
    },
    {
      tag: 'part 4–5',
      title: '4 · cuBLAS',
      sub: ['ampere_sgemm', '_128x64_nn'],
      stat1: '7,504.1 GFLOP/s',
      stat2: '(37.1×)',
      notes: ['64 outputs/thread', 'in registers;', 'FMA active 63.8 %'],
      focus: true,
    },
  ];

  const point =
    'Ch 4.2 at a glance: writing a CUDA kernel is ten lines; making matmul fast is a memory-access climb from 202.4 to 7,504.1 GFLOP per second on the RTX 3060. Top bar: Host CPU RAM copies over PCIe at 15.6 to 26.0 GB/s and launches kernels onto Device GPU VRAM at 336 GB/s. Four steps at N equals 4,096 float32: 1 Vector add hits 336.0 GB/s tying torch.add; 2 Naive matmul jumps from 202.4 to 823.3 GFLOP/s (4.07x) by coalescing; 3 Tiled matmul with shared memory and two syncthreads reaches 1,099.6 GFLOP/s (5.43x) while 32x32 drops occupancy to 66.6 percent; 4 cuBLAS reaches 7,504.1 GFLOP/s (37.1x) with 64 register outputs per thread and 63.8 percent FMA active. Bottom notes: warp divergence is 1.71x slower; Ch 4.3 Triton automates this.';

  return (
    <svg viewBox="0 0 760 448" role="img" aria-label={point} fontSize="13">
      <title>{point}</title>
      <defs>
        <marker
          id="c42-arrow"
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
          id="c42-arrow-accent"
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
        Ch 4.2 at a glance: a 10-line kernel, then a 37× memory-access climb
      </text>

      {/* Top bar: Host -> Device */}
      <g>
        <rect x="20" y="48" width="182" height="62" rx="8" fill={surface} stroke={edge} strokeWidth="1.25" />
        <rect x="77" y="38" width="68" height="20" rx="10" fill={bg} stroke={edge} strokeWidth="1.1" />
        <text x="111" y="52" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
          part 1
        </text>
        <text x="111" y="76" textAnchor="middle" fontSize="13" fontWeight="600" fill={ink}>
          Host (CPU RAM)
        </text>
        <text x="111" y="96" textAnchor="middle" fontSize="11.5" fill={quiet}>
          allocates, copies, launches
        </text>

        {/* PCIe transfer arrow */}
        <path d="M204 68H486" fill="none" stroke={edge} strokeWidth="1.5" markerEnd="url(#c42-arrow)" />
        <text x="345" y="61" textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
          PCIe: 15.6–26.0 GB/s
        </text>

        {/* Kernel launch arrow */}
        <path
          d="M204 94H486"
          fill="none"
          stroke={accent}
          strokeWidth="1.5"
          strokeDasharray="5 3"
          markerEnd="url(#c42-arrow-accent)"
        />
        <text x="345" y="88" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
          {'launch <<<grid, block>>>'}
        </text>

        <rect
          x="490"
          y="48"
          width="250"
          height="62"
          rx="8"
          fill={accent}
          fillOpacity="0.08"
          stroke={accent}
          strokeWidth="1.6"
        />
        <text x="615" y="75" textAnchor="middle" fontSize="13" fontWeight="600" fill={ink}>
          Device (GPU VRAM · 336 GB/s)
        </text>
        <text x="615" y="96" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          28 SMs · warp 32 · 1,536 thr/SM
        </text>
      </g>

      {/* Section label */}
      <text x="20" y="136" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.05em" fill={quiet}>
        THE CLIMB ON RTX 3060 (FLOAT32, N = 4,096)
      </text>

      {/* Arrows between the 4 step cards */}
      <g fill="none" stroke={edge} strokeWidth="1.5">
        {[0, 1, 2].map((i) => (
          <path
            key={`step-arrow-${i}`}
            d={`M${cardX(i) + cardW + 2} ${cardTop + 106}H${cardX(i + 1) - 3}`}
            markerEnd="url(#c42-arrow)"
          />
        ))}
      </g>

      {/* Four step cards */}
      {cards.map((c, i) => {
        const x = cardX(i);
        const cx = x + cardW / 2;
        const tagW = c.tag.length * 7 + 16;
        return (
          <g key={c.title}>
            <rect
              x={x}
              y={cardTop}
              width={cardW}
              height={cardH}
              rx="9"
              fill={c.focus ? accent : surface}
              fillOpacity={c.focus ? 0.08 : 1}
              stroke={c.focus ? accent : edge}
              strokeWidth={c.focus ? 1.8 : 1.25}
            />
            {/* part tag pill */}
            <rect
              x={cx - tagW / 2}
              y={cardTop - 10}
              width={tagW}
              height="20"
              rx="10"
              fill={bg}
              stroke={c.focus ? accent : edge}
              strokeWidth="1.1"
            />
            <text
              x={cx}
              y={cardTop + 4}
              textAnchor="middle"
              fontSize="11.5"
              fontFamily={mono}
              fontWeight="600"
              fill={ink}
            >
              {c.tag}
            </text>

            <text x={cx} y={cardTop + 30} textAnchor="middle" fontSize="13" fontWeight="600" fill={ink}>
              {c.title}
            </text>
            {c.sub.map((line, j) => (
              <text
                key={`${c.title}-sub-${j}`}
                x={cx}
                y={cardTop + 48 + j * 15}
                textAnchor="middle"
                fontSize="11.5"
                fontFamily={i !== 1 ? mono : undefined}
                fill={quiet}
              >
                {line}
              </text>
            ))}

            {/* Measured result box */}
            <rect
              x={x + 8}
              y={cardTop + 76}
              width={cardW - 16}
              height="48"
              rx="6"
              fill={bg}
              stroke={c.focus ? accent : edge}
              strokeWidth={c.focus ? 1.5 : 1.15}
            />
            <text
              x={cx}
              y={cardTop + 96}
              textAnchor="middle"
              fontSize="12"
              fontFamily={mono}
              fontWeight="700"
              fill={ink}
            >
              {c.stat1}
            </text>
            <text
              x={cx}
              y={cardTop + 114}
              textAnchor="middle"
              fontSize="11.5"
              fontFamily={mono}
              fontWeight={c.focus ? '700' : '400'}
              fill={c.focus ? ink : quiet}
            >
              {c.stat2}
            </text>

            {/* Takeaway lines */}
            {c.notes.map((line, j) => (
              <text
                key={`${c.title}-note-${j}`}
                x={cx}
                y={cardTop + 144 + j * 16}
                textAnchor="middle"
                fontSize="11.5"
                fill={c.focus && j === 2 ? ink : quiet}
                fontWeight={c.focus && j === 2 ? '600' : '400'}
              >
                {line}
              </text>
            ))}
          </g>
        );
      })}

      {/* Bottom strip */}
      <rect
        x="20"
        y="390"
        width="720"
        height="42"
        rx="8"
        fill={surface}
        stroke={edge}
        strokeWidth="1.2"
        strokeDasharray="4 3"
      />
      <text x="36" y="415" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
        part 1 … part 5
      </text>

      <rect x="174" y="397" width="262" height="28" rx="14" fill={bg} stroke={accent} strokeWidth="1.25" />
      <text x="305" y="415" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        warp divergence: 1.71× slower
      </text>

      <rect x="454" y="397" width="270" height="28" rx="14" fill={bg} stroke={edge} strokeWidth="1.25" />
      <text x="589" y="415" textAnchor="middle" fontSize="12" fill={ink}>
        Ch 4.3: Triton automates this →
      </text>
    </svg>
  );
}
