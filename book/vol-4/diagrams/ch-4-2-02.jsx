export default function Ch4202GridBlockThread() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const shade = 'var(--cds-chart-categorical-4)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // Left panel: 3x3 blocks covering matrix C (N slightly smaller than 3 * TILE)
  const gx = 58;
  const gy = 84;
  const bSize = 72;
  const gridW = 3 * bSize; // 216
  const matN = 184; // leaves 32 px overhang on right & bottom

  // Right panel: 4x4 schematic threads inside block (1, 1)
  const bx = 368;
  const by = 84;
  const tSize = 38;
  const blkW = 4 * tSize; // 152

  const point =
    'Mapping a 2D grid of thread blocks onto an N by N matrix C: blockIdx, blockDim and threadIdx compute col equals blockIdx.x times blockDim.x plus threadIdx.x (varying fastest inside a warp), row equals blockIdx.y times blockDim.y plus threadIdx.y, and flat index equals row times N plus col. Guard threads past N are skipped. Footer shows 1D vector add for n equals 1,000,003 with 256 threads per block: 3,907 blocks and 189 guard threads.';

  return (
    <svg viewBox="0 0 760 474" role="img" aria-label={point} fontSize="13">
      <title>{point}</title>
      <defs>
        <marker
          id="gbt-arrow"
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
          id="gbt-arrow-dark"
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
        Mapping a 2D grid of blocks and threads onto matrix C
      </text>

      {/* ---------- Left panel: Grid view ---------- */}
      <text x={gx} y="54" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.05em" fill={quiet}>
        GRID VIEW (3 × 3 BLOCKS)
      </text>

      {/* Column axis labels: blockIdx.x */}
      {[0, 1, 2].map((cx) => (
        <text
          key={`bx-${cx}`}
          x={gx + cx * bSize + bSize / 2}
          y={gy - 8}
          textAnchor="middle"
          fontSize="11.5"
          fontFamily={mono}
          fill={cx === 1 ? ink : quiet}
          fontWeight={cx === 1 ? '700' : '400'}
        >
          bx={cx}
        </text>
      ))}
      {/* Row axis labels: blockIdx.y */}
      {[0, 1, 2].map((cy) => (
        <text
          key={`by-${cy}`}
          x={gx - 8}
          y={gy + cy * bSize + bSize / 2 + 4}
          textAnchor="end"
          fontSize="11.5"
          fontFamily={mono}
          fill={cy === 1 ? ink : quiet}
          fontWeight={cy === 1 ? '700' : '400'}
        >
          by={cy}
        </text>
      ))}

      {/* Grid background */}
      <rect x={gx} y={gy} width={gridW} height={gridW} fill={bg} stroke={edge} strokeWidth="1.2" />

      {/* Overhang strip: guard threads past N */}
      <rect x={gx + matN} y={gy} width={gridW - matN} height={gridW} fill={shade} fillOpacity="0.35" />
      <rect x={gx} y={gy + matN} width={matN} height={gridW - matN} fill={shade} fillOpacity="0.35" />

      {/* Block grid lines */}
      {[1, 2].map((k) => (
        <g key={`gl-${k}`}>
          <line x1={gx + k * bSize} y1={gy} x2={gx + k * bSize} y2={gy + gridW} stroke={edge} strokeWidth="1.15" />
          <line x1={gx} y1={gy + k * bSize} x2={gx + gridW} y2={gy + k * bSize} stroke={edge} strokeWidth="1.15" />
        </g>
      ))}

      {/* Matrix C boundary (N x N) */}
      <rect x={gx} y={gy} width={matN} height={matN} fill="none" stroke={accent} strokeWidth="2.1" />
      <text x={gx + 8} y={gy + 20} fontSize="12" fontWeight="600" fill={ink}>
        Matrix C
      </text>
      <text x={gx + 8} y={gy + 36} fontSize="11.5" fontFamily={mono} fill={quiet}>
        N × N
      </text>

      {/* Highlighted block (1, 1) */}
      <rect
        x={gx + bSize}
        y={gy + bSize}
        width={bSize}
        height={bSize}
        fill={accent}
        fillOpacity="0.13"
        stroke={accent}
        strokeWidth="2.2"
      />
      <text
        x={gx + bSize + bSize / 2}
        y={gy + bSize + bSize / 2 - 2}
        textAnchor="middle"
        fontSize="12"
        fontWeight="700"
        fill={ink}
      >
        block
      </text>
      <text
        x={gx + bSize + bSize / 2}
        y={gy + bSize + bSize / 2 + 15}
        textAnchor="middle"
        fontSize="11.5"
        fontFamily={mono}
        fontWeight="700"
        fill={ink}
      >
        (1, 1)
      </text>

      {/* Guard threads callout */}
      <path
        d={`M${gx + matN + 16} ${gy + gridW - 14}V${gy + gridW + 22}`}
        fill="none"
        stroke={edge}
        strokeWidth="1.2"
        markerEnd="url(#gbt-arrow)"
      />
      <rect x="20" y={gy + gridW + 24} width="300" height="44" rx="6" fill={surface} stroke={edge} strokeWidth="1.1" />
      <rect x="30" y={gy + gridW + 39} width="14" height="14" fill={shade} fillOpacity="0.35" stroke={edge} strokeWidth="1" />
      <text x="52" y={gy + gridW + 43} fontSize="11.5" fontWeight="600" fill={ink}>
        guard threads (shaded overhang):
      </text>
      <text x="52" y={gy + gridW + 59} fontSize="11.5" fontFamily={mono} fill={quiet}>
        row &gt;= N or col &gt;= N skipped
      </text>

      {/* Zoom connectors from block (1,1) to right panel */}
      <g fill="none" stroke={edge} strokeWidth="1.15" strokeDasharray="4 3">
        <path d={`M${gx + 2 * bSize} ${gy + bSize}L${bx} ${by}`} />
        <path d={`M${gx + 2 * bSize} ${gy + 2 * bSize}L${bx} ${by + blkW}`} />
      </g>

      {/* ---------- Right panel: Block (1, 1) view ---------- */}
      <text x={bx} y="54" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.05em" fill={quiet}>
        BLOCK (1, 1) · TILE = 16 → 256 THREADS/BLOCK
      </text>

      {/* Thread axis labels */}
      {[0, 1, 2, 3].map((tx) => (
        <text
          key={`tx-${tx}`}
          x={bx + tx * tSize + tSize / 2}
          y={by - 8}
          textAnchor="middle"
          fontSize="11.5"
          fontFamily={mono}
          fill={tx === 2 ? ink : quiet}
          fontWeight={tx === 2 ? '700' : '400'}
        >
          tx={tx}
        </text>
      ))}
      {[0, 1, 2, 3].map((ty) => (
        <text
          key={`ty-${ty}`}
          x={bx - 8}
          y={by + ty * tSize + tSize / 2 + 4}
          textAnchor="end"
          fontSize="11.5"
          fontFamily={mono}
          fill={ty === 1 ? ink : quiet}
          fontWeight={ty === 1 ? '700' : '400'}
        >
          ty={ty}
        </text>
      ))}

      {/* 4x4 schematic block */}
      <rect x={bx} y={by} width={blkW} height={blkW} fill={bg} stroke={accent} strokeWidth="1.6" />
      {/* Faint highlight across row ty = 1 (warp axis) */}
      <rect x={bx} y={by + tSize} width={blkW} height={tSize} fill={accent} fillOpacity="0.06" />
      {[1, 2, 3].map((k) => (
        <g key={`tl-${k}`}>
          <line x1={bx + k * tSize} y1={by} x2={bx + k * tSize} y2={by + blkW} stroke={grid} strokeWidth="1" />
          <line x1={bx} y1={by + k * tSize} x2={bx + blkW} y2={by + k * tSize} stroke={grid} strokeWidth="1" />
        </g>
      ))}

      {/* Highlighted thread (tx = 2, ty = 1) */}
      <rect
        x={bx + 2 * tSize}
        y={by + 1 * tSize}
        width={tSize}
        height={tSize}
        fill={accent}
        fillOpacity="0.22"
        stroke={accent}
        strokeWidth="2.2"
      />
      <text
        x={bx + 2 * tSize + tSize / 2}
        y={by + 1 * tSize + tSize / 2 + 4}
        textAnchor="middle"
        fontSize="11.5"
        fontFamily={mono}
        fontWeight="700"
        fill={ink}
      >
        (2,1)
      </text>

      {/* Side callout for selected thread */}
      <path
        d={`M${bx + 3 * tSize + 2} ${by + 1.5 * tSize}H${bx + blkW + 18}`}
        fill="none"
        stroke={accent}
        strokeWidth="1.4"
        markerEnd="url(#gbt-arrow-dark)"
      />
      <rect
        x={bx + blkW + 22}
        y={by}
        width="198"
        height={blkW}
        rx="8"
        fill={surface}
        stroke={edge}
        strokeWidth="1.15"
      />
      <text x={bx + blkW + 34} y={by + 24} fontSize="12" fontWeight="600" fill={ink}>
        Selected thread
      </text>
      <text x={bx + blkW + 34} y={by + 46} fontSize="11.5" fontFamily={mono} fill={ink}>
        blockIdx  = (1, 1)
      </text>
      <text x={bx + blkW + 34} y={by + 65} fontSize="11.5" fontFamily={mono} fill={ink}>
        threadIdx = (2, 1)
      </text>
      <text x={bx + blkW + 34} y={by + 84} fontSize="11.5" fontFamily={mono} fill={quiet}>
        blockDim  = (16, 16)
      </text>
      <line
        x1={bx + blkW + 34}
        y1={by + 98}
        x2={bx + blkW + 206}
        y2={by + 98}
        stroke={grid}
        strokeWidth="1"
      />
      <text x={bx + blkW + 34} y={by + 118} fontSize="11.5" fill={quiet}>
        schematic 4×4 shown;
      </text>
      <text x={bx + blkW + 34} y={by + 135} fontSize="11.5" fill={ink} fontWeight="600">
        tx steps fastest in a warp
      </text>

      {/* Arrow from selected thread down to formula box */}
      <path
        d={`M${bx + 2.5 * tSize} ${by + 2 * tSize + 2}V256`}
        fill="none"
        stroke={accent}
        strokeWidth="1.4"
        markerEnd="url(#gbt-arrow-dark)"
      />

      {/* Coordinate formulas box */}
      <rect x="340" y="258" width="400" height="112" rx="8" fill={bg} stroke={accent} strokeWidth="1.45" />
      <text x="354" y="280" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        col = blockIdx.x * blockDim.x + threadIdx.x
      </text>
      <text x="354" y="296" fontSize="11.5" fill={quiet}>
        horizontal axis — varies fastest inside a 32-thread warp
      </text>
      <text x="354" y="318" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        row = blockIdx.y * blockDim.y + threadIdx.y
      </text>
      <text x="354" y="334" fontSize="11.5" fill={quiet}>
        vertical axis
      </text>
      <line x1="354" y1="343" x2="726" y2="343" stroke={grid} strokeWidth="1" />
      <text x="354" y="360" fontSize="11.5" fontFamily={mono} fill={ink}>
        flat index = row * N + col   (row-major VRAM layout)
      </text>

      {/* ---------- Footer strip: 1D vector_add worked example ---------- */}
      <rect x="20" y="388" width="720" height="68" rx="8" fill={surface} stroke={edge} strokeWidth="1.15" />
      <text x="36" y="412" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        1D vector_add:  i = blockIdx.x * blockDim.x + threadIdx.x
      </text>
      <text x="36" y="438" fontSize="12" fill={quiet}>
        Worked example: n = 1,000,003, blockDim.x = 256  →  3,907 blocks (1,000,192 threads) · 189 guard threads
      </text>
    </svg>
  );
}
