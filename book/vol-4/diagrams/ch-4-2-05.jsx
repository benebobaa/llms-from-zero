export default function Ch4205TiledMatmul() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // Left side: L-layout A x B = C (each 4x4 grid of 26 px tiles = 104 x 104)
  const tile = 26;
  const mSize = 4 * tile; // 104
  const ax = 28;
  const ay = 208;
  const bx = 176;
  const by = 64;
  const cx = 176;
  const cy = 208;
  const activeRow = 1;
  const activeCol = 2;
  const activeT = 1;

  // Shared memory squares inside right zoom box
  const sq = 44;
  const asX = 398;
  const bsX = 562;
  const sqY = 90;

  const drawSubgrid = (x0, y0, size, n) => {
    const step = size / n;
    return Array.from({ length: n - 1 }, (_, i) => (
      <g key={`sg-${x0}-${y0}-${i}`}>
        <line x1={x0 + (i + 1) * step} y1={y0} x2={x0 + (i + 1) * step} y2={y0 + size} stroke={grid} strokeWidth="0.9" />
        <line x1={x0} y1={y0 + (i + 1) * step} x2={x0 + size} y2={y0 + (i + 1) * step} stroke={grid} strokeWidth="0.9" />
      </g>
    ));
  };

  const point =
    'Tiled matrix multiply with shared memory: each TILE by TILE block slides a window across A and down B, loading one square of A and one of B into on-chip __shared__ memory (up to 100 KB per SM), calling __syncthreads() #1, multiplying from shared memory to reuse each float TILE times, and calling __syncthreads() #2 before tile t plus 1 overwrites As and Bs (deleting barrier 2 causes the playground 7b race condition). Intensity is TILE over 4 FLOP per byte: 4.0 for TILE 16 (16x fewer global loads) and 8.0 for TILE 32 (32x fewer), though tiled_16 still pegs L1/shared at 97.6 percent while cuBLAS register tiling reaches 63.8 percent FMA.';

  return (
    <svg viewBox="0 0 760 552" role="img" aria-label={point} fontSize="13">
      <title>{point}</title>
      <defs>
        <marker
          id="tile-arrow"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="5.5"
          markerHeight="5.5"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
        <marker
          id="tile-arrow-dark"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="5.5"
          markerHeight="5.5"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Tiled matmul: slide TILE × TILE windows through __shared__ memory
      </text>

      {/* ==================== LEFT: A x B = C ==================== */}
      {/* Context badge in top-left quadrant */}
      <rect x="28" y="64" width="122" height="104" rx="8" fill={surface} stroke={edge} strokeWidth="1.15" />
      <text x="40" y="86" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={quiet}>
        GLOBAL VRAM
      </text>
      <text x="40" y="109" fontSize="13.5" fontFamily={mono} fontWeight="700" fill={ink}>
        A × B = C
      </text>
      <text x="40" y="130" fontSize="11.5" fill={quiet}>
        N × N matrices
      </text>
      <text x="40" y="149" fontSize="11.5" fontFamily={mono} fill={ink}>
        t = 0, 1, 2, …
      </text>

      {/* Matrix B (top right of L-layout) */}
      <g>
        <text x={bx + mSize / 2} y={by - 8} textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
          B (N × N)
        </text>
        <rect x={bx} y={by} width={mSize} height={mSize} fill={bg} stroke={edge} strokeWidth="1.25" />
        {/* Vertical band of tiles */}
        <rect
          x={bx + activeCol * tile}
          y={by}
          width={tile}
          height={mSize}
          fill={accent}
          fillOpacity="0.09"
          stroke={accent}
          strokeWidth="1.25"
        />
        {drawSubgrid(bx, by, mSize, 4)}
        {/* Active tile t in B */}
        <rect
          x={bx + activeCol * tile}
          y={by + activeT * tile}
          width={tile}
          height={tile}
          fill={accent}
          fillOpacity="0.28"
          stroke={accent}
          strokeWidth="2"
        />
        <text
          x={bx + activeCol * tile + tile / 2}
          y={by + activeT * tile + 17}
          textAnchor="middle"
          fontSize="11.5"
          fontFamily={mono}
          fontWeight="700"
          fill={ink}
        >
          t
        </text>
        {/* Downward slide arrow next to B */}
        <path
          d={`M${bx + mSize + 12} ${by + 6}V${by + mSize - 4}`}
          fill="none"
          stroke={accent}
          strokeWidth="1.4"
          markerEnd="url(#tile-arrow-dark)"
        />
        <text
          x={bx + mSize + 24}
          y={by + mSize / 2}
          textAnchor="middle"
          fontSize="11.5"
          fill={ink}
          transform={`rotate(90 ${bx + mSize + 24} ${by + mSize / 2})`}
        >
          slide down k
        </text>
      </g>

      {/* Matrix A (bottom left of L-layout) */}
      <g>
        <text x={ax + mSize / 2} y={ay - 8} textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
          A (N × N)
        </text>
        <rect x={ax} y={ay} width={mSize} height={mSize} fill={bg} stroke={edge} strokeWidth="1.25" />
        {/* Horizontal band of tiles */}
        <rect
          x={ax}
          y={ay + activeRow * tile}
          width={mSize}
          height={tile}
          fill={accent}
          fillOpacity="0.09"
          stroke={accent}
          strokeWidth="1.25"
        />
        {drawSubgrid(ax, ay, mSize, 4)}
        {/* Active tile t in A */}
        <rect
          x={ax + activeT * tile}
          y={ay + activeRow * tile}
          width={tile}
          height={tile}
          fill={accent}
          fillOpacity="0.28"
          stroke={accent}
          strokeWidth="2"
        />
        <text
          x={ax + activeT * tile + tile / 2}
          y={ay + activeRow * tile + 17}
          textAnchor="middle"
          fontSize="11.5"
          fontFamily={mono}
          fontWeight="700"
          fill={ink}
        >
          t
        </text>
        {/* Rightward slide arrow below A */}
        <path
          d={`M${ax + 4} ${ay + mSize + 14}H${ax + mSize - 4}`}
          fill="none"
          stroke={accent}
          strokeWidth="1.4"
          markerEnd="url(#tile-arrow-dark)"
        />
        <text x={ax + mSize / 2} y={ay + mSize + 30} textAnchor="middle" fontSize="11.5" fill={ink}>
          slide across k
        </text>
      </g>

      {/* Dashed alignment guides into C */}
      <line
        x1={ax + mSize + 2}
        y1={ay + activeRow * tile + tile / 2}
        x2={cx + activeCol * tile - 2}
        y2={cy + activeRow * tile + tile / 2}
        stroke={edge}
        strokeWidth="1.15"
        strokeDasharray="3 3"
      />
      <line
        x1={bx + activeCol * tile + tile / 2}
        y1={by + mSize + 2}
        x2={cx + activeCol * tile + tile / 2}
        y2={cy + activeRow * tile - 2}
        stroke={edge}
        strokeWidth="1.15"
        strokeDasharray="3 3"
      />

      {/* Matrix C (bottom right of L-layout) */}
      <g>
        <text x={cx + mSize / 2} y={cy - 8} textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
          C (N × N)
        </text>
        <rect x={cx} y={cy} width={mSize} height={mSize} fill={bg} stroke={edge} strokeWidth="1.25" />
        {drawSubgrid(cx, cy, mSize, 4)}
        {/* Active TILE x TILE output block */}
        <rect
          x={cx + activeCol * tile}
          y={cy + activeRow * tile}
          width={tile}
          height={tile}
          fill={accent}
          stroke={accent}
          strokeWidth="1.8"
        />
        <text x={cx + mSize / 2} y={cy + mSize + 18} textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
          1 block → 1 TILE × TILE
        </text>
        <text x={cx + mSize / 2} y={cy + mSize + 34} textAnchor="middle" fontSize="11.5" fill={quiet}>
          output square
        </text>
      </g>

      {/* Connector arrow from VRAM tiles to on-chip shared memory box */}
      <path
        d="M312 192H338"
        fill="none"
        stroke={accent}
        strokeWidth="1.5"
        strokeDasharray="4 3"
        markerEnd="url(#tile-arrow-dark)"
      />

      {/* ==================== RIGHT: ON-CHIP __SHARED__ MEMORY ==================== */}
      <rect x="342" y="50" width="398" height="384" rx="10" fill={surface} stroke={accent} strokeWidth="1.55" />
      <text x="358" y="73" fontSize="12.5" fontWeight="700" fill={ink}>
        On-chip __shared__ memory (per SM: up to 100 KB)
      </text>

      {/* Two small shared-memory tile squares */}
      <g>
        <rect x={asX} y={sqY} width={sq} height={sq} fill={bg} stroke={accent} strokeWidth="1.5" />
        {drawSubgrid(asX, sqY, sq, 4)}
        <text x={asX + sq + 10} y={sqY + 19} fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
          As[TILE][TILE]
        </text>
        <text x={asX + sq + 10} y={sqY + 35} fontSize="11.5" fill={quiet}>
          tile of A
        </text>

        <rect x={bsX} y={sqY} width={sq} height={sq} fill={bg} stroke={accent} strokeWidth="1.5" />
        {drawSubgrid(bsX, sqY, sq, 4)}
        <text x={bsX + sq + 10} y={sqY + 19} fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
          Bs[TILE][TILE]
        </text>
        <text x={bsX + sq + 10} y={sqY + 35} fontSize="11.5" fill={quiet}>
          tile of B
        </text>
      </g>

      {/* Four-step vertical loop */}
      {/* Step 1 */}
      <rect x="358" y="150" width="346" height="48" rx="7" fill={bg} stroke={edge} strokeWidth="1.2" />
      <text x="370" y="169" fontSize="12" fontWeight="700" fill={ink}>
        1 · Load tile t from VRAM → As, Bs
      </text>
      <text x="370" y="187" fontSize="11.5" fill={quiet}>
        coalesced; 1 float of A and 1 of B per thread
      </text>
      <path d="M531 198V209" fill="none" stroke={edge} strokeWidth="1.3" markerEnd="url(#tile-arrow)" />

      {/* Step 2: Barrier #1 */}
      <rect
        x="358"
        y="211"
        width="346"
        height="40"
        rx="7"
        fill={accent}
        fillOpacity="0.1"
        stroke={accent}
        strokeWidth="1.45"
      />
      <text x="370" y="228" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        2 · __syncthreads() #1
      </text>
      <text x="370" y="244" fontSize="11.5" fill={quiet}>
        wait until all threads finish writing As, Bs
      </text>
      <path d="M531 251V262" fill="none" stroke={edge} strokeWidth="1.3" markerEnd="url(#tile-arrow)" />

      {/* Step 3: Multiply from shared */}
      <rect x="358" y="264" width="346" height="58" rx="7" fill={bg} stroke={edge} strokeWidth="1.2" />
      <text x="370" y="282" fontSize="12" fontWeight="700" fill={ink}>
        3 · Multiply from shared memory
      </text>
      <text x="370" y="299" fontSize="11.5" fontFamily={mono} fill={ink}>
        for k=0..TILE-1: acc += As[ty][k]*Bs[k][tx]
      </text>
      <text x="370" y="315" fontSize="11.5" fill={quiet}>
        each loaded float reused TILE times
      </text>
      <path d="M531 322V333" fill="none" stroke={edge} strokeWidth="1.3" markerEnd="url(#tile-arrow)" />

      {/* Step 4: Barrier #2 */}
      <rect
        x="358"
        y="335"
        width="346"
        height="62"
        rx="7"
        fill={accent}
        fillOpacity="0.1"
        stroke={accent}
        strokeWidth="1.45"
      />
      <text x="370" y="353" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        4 · __syncthreads() #2
      </text>
      <text x="370" y="370" fontSize="11.5" fill={quiet}>
        wait before tile t + 1 overwrites As, Bs
      </text>
      <text x="370" y="387" fontSize="11.5" fontWeight="700" fill={ink}>
        ✕ delete this → race condition (playground 7b)
      </text>

      {/* Loop-back arrow on right margin of steps */}
      <path
        d="M704 366H726V174H707"
        fill="none"
        stroke={accent}
        strokeWidth="1.4"
        strokeDasharray="4 3"
        markerEnd="url(#tile-arrow-dark)"
      />
      <text
        x="734"
        y="270"
        textAnchor="middle"
        fontSize="11.5"
        fontFamily={mono}
        fontWeight="600"
        fill={ink}
        transform="rotate(-90 734 270)"
      >
        next tile t + 1
      </text>

      <text x="358" y="420" fontSize="11.5" fontFamily={mono} fill={quiet}>
        after loop: C[row * N + col] = acc (1 write)
      </text>

      {/* ==================== BOTTOM FORMULA STRIP ==================== */}
      <rect x="20" y="446" width="720" height="90" rx="8" fill={surface} stroke={edge} strokeWidth="1.15" />
      <text x="36" y="469" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        I_tiled = 2·TILE³ / (8·TILE²) = TILE / 4 FLOP/byte
      </text>
      <text x="416" y="469" fontSize="11.5" fill={ink}>
        → 4.0 (TILE=16, 16×) · 8.0 (TILE=32, 32×)
      </text>
      <line x1="36" y1="481" x2="724" y2="481" stroke={grid} strokeWidth="1" />
      <text x="36" y="502" fontSize="11.5" fill={quiet}>
        ncu (N = 2,048): tiled_16 still pegs L1/shared at 97.6 % (2 shared loads per 1 FMA);
      </text>
      <text x="36" y="522" fontSize="11.5" fontWeight="600" fill={ink}>
        cuBLAS tiles into registers (64 outputs/thread) to cut shared loads 8× and reach 63.8 % FMA.
      </text>
    </svg>
  );
}
