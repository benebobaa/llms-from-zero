// Activation checkpointing recompute diagram: standard training vs per-block checkpointing (L = 8).
// Measured bf16 time overhead comes from ch-5-1-06.props.json (data/make-props.py from configs.csv).
export default function Ch5106ActivationCheckpointing({
  bf16OverheadLabel = '',
}) {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const cat1 = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const cat3 = 'var(--cds-chart-categorical-3)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const tint = 'var(--cds-chart-reference-tint)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const blocks = [1, 2, 3, 4, 5, 6, 7, 8];
  const bw = 66;
  const gap = 22;
  const x0 = 39; // 39 + 8*66 + 7*22 = 39 + 528 + 154 = 721 (centred in 760)
  const bx = (i) => x0 + i * (bw + gap);

  const rowABlockY = 74;
  const rowABarY = 128;
  const barH = 54;

  const rowBBlockY = 324;
  const rowBTickY = 362;
  const rowBBarY = 376;

  const b6x = bx(5);
  const b6cx = b6x + bw / 2;

  const title =
    'Discarding block internals during forward and recomputing each block during backward trades roughly one extra forward pass of compute for a 5.6 times reduction in block activations at L equals 8.';

  return (
    <svg
      viewBox="0 0 760 546"
      role="img"
      aria-label={`Activation checkpointing recompute diagram: ${title} Top row, standard training for L = 8 blocks B1 through B8: every block keeps ~19·B·T·d activations saved simultaneously (152 units total); compute is 1 fwd plus 2 bwd equals 3x fwd. Bottom row, per-block activation checkpointing: forward saves only block input x_l (1·B·T·d each) and frees internals; during backward at B6, a recompute arrow regenerates B6’s temporary 19·B·T·d activations, runs B6 backward, and immediately frees them before moving to B5; compute is 4x fwd (+33 percent FLOP, measured ${bf16OverheadLabel} time in bf16) and block activations drop to L + 19 = 27 units.`}
      fontSize="13"
    >
      <title>{title}</title>
      <defs>
        <marker
          id="c516-arrow"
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
          id="c516-arrow-dark"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={cat1} />
        </marker>
        <pattern id="c516-temp" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="6" height="6" fill={tint} />
          <line x1="0" y1="0" x2="0" y2="6" stroke={cat1} strokeWidth="1.5" />
        </pattern>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Activation checkpointing: trade recompute for smaller block activations
      </text>

      {/* ==================== TOP ROW: Standard training ==================== */}
      <text x="20" y="56" fontSize="12.5" fontWeight="700" fill={ink}>
        A · Standard training (L = 8 blocks)
      </text>
      <text x="740" y="56" textAnchor="end" fontSize="11.5" fill={quiet}>
        forward → saves all 8 · ← backward consumes and frees
      </text>

      {/* Forward arrows (left to right) & backward arrows (right to left) */}
      <g fill="none">
        {blocks.slice(0, -1).map((_, i) => (
          <g key={`a-arr-${i}`}>
            <path
              d={`M${bx(i) + bw} ${rowABlockY + 13}H${bx(i + 1) - 1}`}
              stroke={edge}
              strokeWidth="1.35"
              markerEnd="url(#c516-arrow)"
            />
            <path
              d={`M${bx(i + 1)} ${rowABlockY + 38}H${bx(i) + bw + 1}`}
              stroke={cat2}
              strokeWidth="1.2"
              strokeDasharray="4 2.5"
              markerEnd="url(#c516-arrow)"
            />
          </g>
        ))}
      </g>

      {/* Blocks B1..B8 and tall saved activation bars */}
      {blocks.map((n, i) => {
        const x = bx(i);
        const cx = x + bw / 2;
        return (
          <g key={`a-b-${n}`}>
            <rect x={x} y={rowABlockY} width={bw} height="26" rx="5" fill={surface} stroke={edge} strokeWidth="1.2" />
            <text x={cx} y={rowABlockY + 17} textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
              {`B${n}`}
            </text>
            {/* Tall filled memory bar: ~19*B*T*d saved */}
            <rect x={x + 6} y={rowABarY} width={bw - 12} height={barH} rx="2" fill={cat2} stroke={cat1} strokeWidth="1.1" />
            <text x={cx} y={rowABarY + 25} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={bg}>
              ~19
            </text>
            <text x={cx} y={rowABarY + 42} textAnchor="middle" fontSize="11.5" fill={bg}>
              saved
            </text>
          </g>
        );
      })}

      {/* Bracket under all 8 bars */}
      <path d={`M${x0 + 6} 187V193H${bx(7) + bw - 6}V187`} fill="none" stroke={cat1} strokeWidth="1.2" />
      <text x="380" y="207" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
        all 8 blocks held simultaneously: 8 × 19·B·T·d = 152·B·T·d
      </text>

      {/* Summary badge A */}
      <rect x="20" y="218" width="720" height="32" rx="6" fill={surface} stroke={edge} strokeWidth="1.15" />
      <text x="380" y="238" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
        Compute: 1 fwd + 2 bwd = 3× fwd  ·  Block activations: ~19·L = 152 units
      </text>

      {/* Divider */}
      <line x1="20" y1="264" x2="740" y2="264" stroke={grid} strokeWidth="1.2" />

      {/* ==================== BOTTOM ROW: Per-block checkpointing ==================== */}
      <text x="20" y="286" fontSize="12.5" fontWeight="700" fill={ink}>
        B · Per-block activation checkpointing (backward at B6)
      </text>
      <text x="740" y="286" textAnchor="end" fontSize="11.5" fill={quiet}>
        save x_l only in fwd · recompute 1 block at a time in bwd
      </text>

      {/* Forward arrows */}
      <g fill="none" stroke={edge} strokeWidth="1.35">
        {blocks.slice(0, -1).map((_, i) => (
          <path key={`b-arr-${i}`} d={`M${bx(i) + bw} ${rowBBlockY + 13}H${bx(i + 1) - 1}`} markerEnd="url(#c516-arrow)" />
        ))}
      </g>

      {/* Blocks B1..B8 with thin input ticks and B6 highlighted */}
      {blocks.map((n, i) => {
        const x = bx(i);
        const cx = x + bw / 2;
        const isB6 = n === 6;
        const isDone = n > 6;
        return (
          <g key={`b-b-${n}`}>
            <rect
              x={x}
              y={rowBBlockY}
              width={bw}
              height="26"
              rx="5"
              fill={isB6 ? cat1 : surface}
              stroke={isB6 ? cat1 : edge}
              strokeWidth={isB6 ? 1.8 : 1.2}
            />
            <text
              x={cx}
              y={rowBBlockY + 17}
              textAnchor="middle"
              fontSize="12"
              fontFamily={mono}
              fontWeight="700"
              fill={isB6 ? bg : ink}
            >
              {`B${n}`}
            </text>

            {/* Thin tick: input x_l only (1*B*T*d) */}
            <rect
              x={x + 6}
              y={rowBTickY}
              width={bw - 12}
              height="9"
              rx="1.5"
              fill={isDone ? bg : cat1}
              stroke={cat1}
              strokeWidth="1.1"
              strokeDasharray={isDone ? '2 2' : undefined}
            />

            {/* Internal activations: freed everywhere except temporary full bar at B6 */}
            {isB6 ? (
              <g>
                <rect
                  x={x + 6}
                  y={rowBBarY}
                  width={bw - 12}
                  height={barH}
                  rx="2"
                  fill="url(#c516-temp)"
                  stroke={cat1}
                  strokeWidth="1.7"
                />
                <text
                  x={cx}
                  y={rowBBarY + 24}
                  textAnchor="middle"
                  fontSize="11.5"
                  fontFamily={mono}
                  fontWeight="700"
                  fill={ink}
                  stroke={bg}
                  strokeWidth="3"
                  paintOrder="stroke"
                >
                  temp 19
                </text>
                <text
                  x={cx}
                  y={rowBBarY + 41}
                  textAnchor="middle"
                  fontSize="11.5"
                  fontWeight="600"
                  fill={ink}
                  stroke={bg}
                  strokeWidth="3"
                  paintOrder="stroke"
                >
                  bwd→free
                </text>
              </g>
            ) : (
              <g>
                <rect
                  x={x + 6}
                  y={rowBBarY}
                  width={bw - 12}
                  height={barH}
                  rx="2"
                  fill={bg}
                  stroke={grid}
                  strokeWidth="1.1"
                  strokeDasharray="3 3"
                />
                <line x1={x + 12} y1={rowBBarY + 8} x2={x + bw - 12} y2={rowBBarY + barH - 8} stroke={grid} strokeWidth="1" />
                <line x1={x + bw - 12} y1={rowBBarY + 8} x2={x + 12} y2={rowBBarY + barH - 8} stroke={grid} strokeWidth="1" />
                <text x={cx} y={rowBBarY + 31} textAnchor="middle" fontSize="11.5" fill={quiet}>
                  {isDone ? 'done' : 'freed'}
                </text>
              </g>
            )}
          </g>
        );
      })}

      {/* Curved recompute arrow at B6 + backward flow B7 -> B6 -> B5 */}
      <path
        d={`M${b6x + 6} ${rowBTickY + 4}C${b6x - 16} ${rowBTickY + 4} ${b6x - 16} ${rowBBlockY + 14} ${b6x - 1} ${rowBBlockY + 14}`}
        fill="none"
        stroke={cat1}
        strokeWidth="1.6"
        markerEnd="url(#c516-arrow-dark)"
      />
      <text x={b6cx} y="447" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>
        recompute B6 forward → run B6 bwd → free before B5
      </text>

      {/* Left annotation explaining thin tick */}
      <text x="45" y="447" fontSize="11.5" fill={quiet}>
        solid thin bar = input x_l only (1·B·T·d)
      </text>

      {/* Backward step arrow from B6 to B5 above blocks */}
      <path
        d={`M${b6cx} ${rowBBlockY - 2}C${b6cx} ${rowBBlockY - 14} ${bx(4) + bw / 2} ${rowBBlockY - 14} ${bx(4) + bw / 2} ${rowBBlockY - 2}`}
        fill="none"
        stroke={cat1}
        strokeWidth="1.4"
        strokeDasharray="4 2.5"
        markerEnd="url(#c516-arrow-dark)"
      />
      <text x={(b6cx + bx(4) + bw / 2) / 2} y={rowBBlockY - 16} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
        next: B5
      </text>

      {/* Summary badge B */}
      <rect x="20" y="466" width="720" height="62" rx="8" fill={bg} stroke={cat1} strokeWidth="1.5" />
      <text x="380" y="490" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        {`Compute: 1 fwd + 1 recompute + 2 bwd = 4× fwd (+33 % FLOP; measured ${bf16OverheadLabel} time in bf16)`}
      </text>
      <text x="380" y="513" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
        Block activations: L + 19 = 27 units (5.6× less for L = 8)
      </text>
    </svg>
  );
}
