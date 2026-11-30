export default function Ch4204NaiveMatmulReads() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const mSize = 104;
  const my = 106;
  const ax = 28;
  const bx = 160;
  const cx = 292;

  const rowOff = 36;
  const colOff = 40;
  const strip = 14;

  const point =
    'Naive matrix multiply memory reads: one thread computes C[row, col] by reading an entire row of A (4N bytes) and an entire column of B (4N bytes), giving 2N FLOPs on 8N bytes or 0.25 FLOP per byte compared with the RTX 3060 spec ridge of 35.4 and ideal N/6 equals 682.7 at N equals 4,096. Across all N squared threads at N equals 4,096 that issues 550 GB of float loads for 0.20 GB of matrices (2,700x redundant). Nsight Compute at N equals 2,048 shows caches cut DRAM reads to 2.186 GB (21.4 percent peak) but peg the L1 cache pipe at 98.7 percent.';

  return (
    <svg viewBox="0 0 760 366" role="img" aria-label={point} fontSize="13">
      <title>{point}</title>
      <defs>
        <marker
          id="naive-arrow"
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
        Naive matmul: each thread rereads a full row of A and column of B
      </text>

      {/* Matrix A */}
      <g>
        <rect x={ax} y={my} width={mSize} height={mSize} fill={surface} stroke={edge} strokeWidth="1.25" />
        {/* Highlighted row */}
        <rect
          x={ax}
          y={my + rowOff}
          width={mSize}
          height={strip}
          fill={accent}
          fillOpacity="0.22"
          stroke={accent}
          strokeWidth="1.6"
        />
        <text x={ax + mSize / 2} y={my + rowOff + 11} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
          row
        </text>
        <text x={ax + mSize / 2} y={my - 8} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          N
        </text>
        <text x={ax - 10} y={my + mSize / 2 + 4} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          N
        </text>
        <text x={ax + mSize / 2} y={my + mSize + 20} textAnchor="middle" fontSize="13" fontWeight="700" fill={ink}>
          A
        </text>
        <text x={ax + mSize / 2} y={my + mSize + 37} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          4N bytes
        </text>
      </g>

      <text x={ax + mSize + 14} y={my + mSize / 2 + 5} textAnchor="middle" fontSize="15" fontWeight="700" fill={ink}>
        ×
      </text>

      {/* Matrix B */}
      <g>
        <rect x={bx} y={my} width={mSize} height={mSize} fill={surface} stroke={edge} strokeWidth="1.25" />
        {/* Highlighted col */}
        <rect
          x={bx + colOff}
          y={my}
          width={strip}
          height={mSize}
          fill={accent}
          fillOpacity="0.22"
          stroke={accent}
          strokeWidth="1.6"
        />
        <text
          x={bx + colOff + strip / 2}
          y={my + mSize / 2 + 4}
          textAnchor="middle"
          fontSize="11.5"
          fontFamily={mono}
          fontWeight="600"
          fill={ink}
          transform={`rotate(-90 ${bx + colOff + strip / 2} ${my + mSize / 2})`}
        >
          col
        </text>
        <text x={bx + mSize / 2} y={my - 8} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          N
        </text>
        <text x={bx + mSize / 2} y={my + mSize + 20} textAnchor="middle" fontSize="13" fontWeight="700" fill={ink}>
          B
        </text>
        <text x={bx + mSize / 2} y={my + mSize + 37} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          4N bytes
        </text>
      </g>

      <text x={bx + mSize + 14} y={my + mSize / 2 + 5} textAnchor="middle" fontSize="15" fontWeight="700" fill={ink}>
        =
      </text>

      {/* Matrix C */}
      <g>
        <rect x={cx} y={my} width={mSize} height={mSize} fill={surface} stroke={edge} strokeWidth="1.25" />
        {/* Faint guide lines inside C */}
        <line x1={cx} y1={my + rowOff + strip / 2} x2={cx + mSize} y2={my + rowOff + strip / 2} stroke={grid} strokeWidth="1" />
        <line x1={cx + colOff + strip / 2} y1={my} x2={cx + colOff + strip / 2} y2={my + mSize} stroke={grid} strokeWidth="1" />
        {/* Faint neighbouring cell (row, col + 1) */}
        <rect
          x={cx + colOff + strip}
          y={my + rowOff}
          width={strip}
          height={strip}
          fill={accent}
          fillOpacity="0.18"
          stroke={accent}
          strokeWidth="1.15"
          strokeDasharray="2 2"
        />
        {/* Active single cell (row, col) */}
        <rect
          x={cx + colOff}
          y={my + rowOff}
          width={strip}
          height={strip}
          fill={accent}
          stroke={accent}
          strokeWidth="1.4"
        />
        <text x={cx + mSize / 2} y={my - 8} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          N
        </text>
        <text x={cx + mSize / 2} y={my + mSize + 20} textAnchor="middle" fontSize="13" fontWeight="700" fill={ink}>
          C
        </text>
        <text x={cx + mSize / 2} y={my + mSize + 37} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
          C[row, col]
        </text>
      </g>

      {/* Arrows from row of A and col of B into C[row, col] */}
      <path
        d={`M${ax + mSize / 2} ${my + rowOff - 1}V60H${cx + colOff + 5}V${my + rowOff - 3}`}
        fill="none"
        stroke={accent}
        strokeWidth="1.35"
        markerEnd="url(#naive-arrow)"
      />
      <text x="194" y="54" textAnchor="middle" fontSize="11.5" fill={ink}>
        full row of A + full col of B → 1 thread
      </text>
      <path
        d={`M${bx + colOff + strip / 2} ${my - 1}V76H${cx + colOff + 9}V${my + rowOff - 3}`}
        fill="none"
        stroke={accent}
        strokeWidth="1.35"
        strokeDasharray="4 3"
        markerEnd="url(#naive-arrow)"
      />

      {/* Neighbouring thread note below matrices */}
      <rect x="20" y="274" width="382" height="72" rx="8" fill={surface} stroke={edge} strokeWidth="1.15" />
      <rect
        x="34"
        y="290"
        width="12"
        height="12"
        fill={accent}
        fillOpacity="0.18"
        stroke={accent}
        strokeWidth="1.15"
        strokeDasharray="2 2"
      />
      <text x="54" y="300" fontSize="11.5" fontWeight="600" fill={ink}>
        Neighbouring thread (row, col + 1)
      </text>
      <text x="34" y="319" fontSize="11.5" fill={quiet}>
        rereads the exact same row of A from global memory;
      </text>
      <text x="34" y="335" fontSize="11.5" fill={quiet}>
        every float of A and B is requested N times.
      </text>

      {/* ---------- Right-hand calculation box ---------- */}
      <rect x="422" y="52" width="318" height="294" rx="9" fill={bg} stroke={accent} strokeWidth="1.5" />

      {/* Block 1: Per thread */}
      <text x="438" y="75" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.05em" fill={quiet}>
        PER THREAD
      </text>
      <text x="438" y="96" fontSize="12" fill={ink}>
        2N FLOPs on 8N bytes read →
      </text>
      <text x="438" y="116" fontSize="13.5" fontFamily={mono} fontWeight="700" fill={ink}>
        0.25 FLOP/byte
      </text>
      <text x="438" y="135" fontSize="11.5" fill={quiet}>
        RTX 3060 spec ridge: 35.4 FLOP/byte
      </text>
      <text x="438" y="151" fontSize="11.5" fill={quiet}>
        ideal N / 6 at N = 4,096: 682.7 FLOP/byte
      </text>

      <line x1="438" y1="165" x2="724" y2="165" stroke={grid} strokeWidth="1.1" />

      {/* Block 2: Whole matrix */}
      <text x="438" y="186" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.05em" fill={quiet}>
        WHOLE MATRIX (N = 4,096)
      </text>
      <text x="438" y="207" fontSize="12.5" fontWeight="700" fill={ink}>
        550 GB of float load instructions
      </text>
      <text x="438" y="225" fontSize="11.5" fill={quiet}>
        for only 0.20 GB of matrices
      </text>
      <text x="438" y="242" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
        2,700× redundant global requests
      </text>

      <line x1="438" y1="256" x2="724" y2="256" stroke={grid} strokeWidth="1.1" />

      {/* Block 3: Hardware caches (ncu) */}
      <text x="438" y="277" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.05em" fill={quiet}>
        WHAT CACHES DID (ncu, N = 2,048)
      </text>
      <text x="438" y="298" fontSize="11.5" fontFamily={mono} fill={ink}>
        DRAM read: 2.186 GB (21.4 % peak)
      </text>
      <text x="438" y="318" fontSize="12" fontWeight="700" fill={ink}>
        L1 cache pipe pegged at 98.7 %
      </text>
      <text x="438" y="335" fontSize="11.5" fill={quiet}>
        → coalesced naive stalls in L1, not DRAM
      </text>
    </svg>
  );
}
