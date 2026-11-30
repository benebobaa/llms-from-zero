// Gradient accumulation timeline: single batch B = 16 vs four micro-batches of 4 (bf16).
// Reads measured values from ch-5-1-05.props.json (data/make-props.py from configs.csv and accum-equiv.csv).
export default function Ch5105GradientAccumulation({
  full = {},
  accum = {},
  equivFp32 = '',
  equivBf16 = '',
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

  const fullActH = 98;
  const accumActH =
    full.actMB && accum.actMB ? Math.max(26, Math.round((accum.actMB / full.actMB) * fullActH)) : 28;

  const lane1Base = 178;
  const lane2Base = 356;

  const micros = [
    { k: 1, x: 28, note1: 'loss/4, += .grad', note2: 'free act' },
    { k: 2, x: 176, note1: '+= .grad', note2: 'free act' },
    { k: 3, x: 324, note1: '+= .grad', note2: 'free act' },
    { k: 4, x: 472, note1: '+= .grad', note2: 'free act' },
  ];
  const mw = 136;

  const title =
    'Running four micro-batches of 4 with loss divided by 4 peaks at a quarter of the activation memory while summing into the exact same .grad tensor.';

  return (
    <svg
      viewBox="0 0 760 476"
      role="img"
      aria-label={`Gradient accumulation timeline: ${title} Top lane, single batch B = 16 in bf16: one tall activation block (${full.actLabel}, shape [16, 512, 512]) through fwd, bwd, step, total ${full.msLabel}, peak VRAM ${full.peakLabel}. Bottom lane, 4 micro-batches of B_micro = 4 in bf16: four short activation blocks (${accum.actLabel} peak, shape [4, 512, 512]), freeing activations after each backward and summing into .grad before one step(), total ${accum.msLabel}, peak VRAM ${accum.peakLabel}. Static model state (${accum.staticApproxLabel}) stays flat underneath. Gradient check B = 16 vs 4x4: max delta g is ${equivFp32} in fp32 and ${equivBf16} in bf16.`}
      fontSize="13"
    >
      <title>{title}</title>
      <defs>
        <marker
          id="c515-arrow"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
        <pattern id="c515-bwd" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="7" height="7" fill={surface} />
          <line x1="0" y1="0" x2="0" y2="7" stroke={cat3} strokeWidth="1.4" />
        </pattern>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Gradient accumulation timeline: B = 16 vs four micro-batches of 4
      </text>

      {/* ==================== TOP LANE: Single batch B = 16 ==================== */}
      <text x="24" y="58" fontSize="12.5" fontWeight="700" fill={ink}>
        A · Single batch B = 16 (bf16)
      </text>
      <text x="736" y="58" textAnchor="end" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
        {`peak VRAM ${full.peakLabel} · ${full.msLabel}`}
      </text>

      {/* Activation block (height = fullActH = 98 px): fwd + bwd */}
      <rect
        x="28"
        y={lane1Base - fullActH}
        width="162"
        height={fullActH}
        fill={tint}
        stroke={cat1}
        strokeWidth="1.35"
      />
      <rect
        x="190"
        y={lane1Base - fullActH}
        width="284"
        height={fullActH}
        fill="url(#c515-bwd)"
        stroke={cat1}
        strokeWidth="1.35"
      />
      <text x="109" y={lane1Base - fullActH + 34} textAnchor="middle" fontSize="12" fontWeight="700" fill={ink}>
        fwd
      </text>
      <text x="109" y={lane1Base - fullActH + 54} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        [16, 512, 512]
      </text>
      <text x="109" y={lane1Base - fullActH + 74} textAnchor="middle" fontSize="11.5" fill={quiet}>
        save all blocks
      </text>

      <text x="332" y={lane1Base - fullActH + 34} textAnchor="middle" fontSize="12" fontWeight="700" fill={ink}>
        bwd (compute .grad, free act)
      </text>
      <text x="332" y={lane1Base - fullActH + 56} textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="700" fill={ink}>
        {`${full.actLabel} activations`}
      </text>
      <text x="332" y={lane1Base - fullActH + 76} textAnchor="middle" fontSize="11.5" fill={quiet}>
        tallest VRAM spike in one pass
      </text>

      {/* Arrow from bwd to step */}
      <path d={`M474 ${lane1Base - 16}H496`} stroke={edge} strokeWidth="1.4" fill="none" markerEnd="url(#c515-arrow)" />
      <rect x="498" y={lane1Base - 32} width="84" height="30" rx="5" fill={cat1} />
      <text x="540" y={lane1Base - 13} textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="700" fill={bg}>
        step()
      </text>

      {/* Persistent static band under Lane 1 */}
      <rect x="24" y={lane1Base} width="712" height="24" rx="3" fill={cat2} stroke={cat1} strokeWidth="1" />
      <text x="380" y={lane1Base + 16} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={bg}>
        {`Static model state (${accum.staticApproxLabel}: W + G + AdamW) stays flat`}
      </text>

      {/* ==================== BOTTOM LANE: 4 x 4 micro-batches ==================== */}
      <text x="24" y="236" fontSize="12.5" fontWeight="700" fill={ink}>
        B · 4 micro-batches of B_micro = 4 (bf16 + accum)
      </text>
      <text x="736" y="236" textAnchor="end" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
        {`peak VRAM ${accum.peakLabel} · ${accum.msLabel}`}
      </text>

      {/* Dashed peak activation line across the 4 short blocks */}
      <line
        x1="24"
        y1={lane2Base - accumActH}
        x2="618"
        y2={lane2Base - accumActH}
        stroke={edge}
        strokeWidth="1.1"
        strokeDasharray="4 3"
      />
      <text x="28" y={lane2Base - accumActH - 44} fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        {`${accum.actLabel} peak activations · [4, 512, 512] per micro-batch`}
      </text>

      {micros.map((m, idx) => (
        <g key={m.k}>
          {/* Short activation block */}
          <rect
            x={m.x}
            y={lane2Base - accumActH}
            width="54"
            height={accumActH}
            fill={tint}
            stroke={cat1}
            strokeWidth="1.25"
          />
          <rect
            x={m.x + 54}
            y={lane2Base - accumActH}
            width={mw - 54}
            height={accumActH}
            fill="url(#c515-bwd)"
            stroke={cat1}
            strokeWidth="1.25"
          />
          <text x={m.x + 27} y={lane2Base - accumActH + 18} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
            {`fwd${idx + 1}`}
          </text>
          <text x={m.x + 95} y={lane2Base - accumActH + 18} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
            {`bwd${idx + 1}`}
          </text>
          <text x={m.x + mw / 2} y={lane2Base - accumActH - 22} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
            {m.note1}
          </text>
          <text x={m.x + mw / 2} y={lane2Base - accumActH - 7} textAnchor="middle" fontSize="11.5" fill={quiet}>
            {m.note2}
          </text>
          {idx < micros.length - 1 && (
            <path
              d={`M${m.x + mw} ${lane2Base - accumActH / 2}H${micros[idx + 1].x - 1}`}
              stroke={edge}
              strokeWidth="1.2"
              fill="none"
              markerEnd="url(#c515-arrow)"
            />
          )}
        </g>
      ))}

      {/* Arrow from micro-batch 4 to single step() */}
      <path
        d={`M${micros[3].x + mw} ${lane2Base - accumActH / 2}H634`}
        stroke={edge}
        strokeWidth="1.4"
        fill="none"
        markerEnd="url(#c515-arrow)"
      />
      <rect x="636" y={lane2Base - 32} width="96" height="30" rx="5" fill={cat1} />
      <text x="684" y={lane2Base - 13} textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="700" fill={bg}>
        1× step()
      </text>

      {/* Persistent static band under Lane 2 */}
      <rect x="24" y={lane2Base} width="712" height="24" rx="3" fill={cat2} stroke={cat1} strokeWidth="1" />
      <text x="380" y={lane2Base + 16} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={bg}>
        {`Static model state (${accum.staticApproxLabel}: W + G + AdamW) stays flat across all micro-batches`}
      </text>

      {/* Time direction axis */}
      <path d="M24 398H726" stroke={grid} strokeWidth="1.2" fill="none" markerEnd="url(#c515-arrow)" />
      <text x="736" y="402" textAnchor="end" fontSize="11.5" fill={quiet}>
        time
      </text>

      {/* Equivalence badge */}
      <rect x="20" y="416" width="720" height="44" rx="8" fill={surface} stroke={cat1} strokeWidth="1.4" />
      <text x="380" y="443" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
        {`B = 16 vs 4 × 4 gradient check: max |Δg| = ${equivFp32} (fp32), ${equivBf16} (bf16)`}
      </text>
    </svg>
  );
}
