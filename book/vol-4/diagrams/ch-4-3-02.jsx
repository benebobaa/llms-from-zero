// Unfused 5-op softmax vs fused Triton softmax memory traffic and measured RTX 3060 results.
// Numbers come from ch-4-3-02.props.json (data/make-props.py, from data/lab-4-3-triton/softmax.csv
// and data/lab-4-1-roofline/bandwidth.csv).
import { C, mono } from './kit.jsx';

export default function Ch4302SoftmaxFusion({
  bwCeilingLabel = '',
  bars4096 = [],
  speedup4kLabel = '',
  pctCeiling4kLabel = '',
  note8192 = {},
  note3000 = {},
}) {
  const { edge, accent, cat3, muted, ink, quiet, bg, surface, tint } = C;

  const ops = [
    { label: 'max', reads: true, writes: false },
    { label: 'x − m', reads: true, writes: true },
    { label: 'exp', reads: true, writes: true },
    { label: 'sum', reads: true, writes: false },
    { label: 'e / s', reads: true, writes: true },
  ];
  const fusedOps = ['max', 'sub', 'exp', 'sum', 'div'];

  const halo = { stroke: bg, strokeWidth: 4, paintOrder: 'stroke' };
  const maxMs = bars4096.length ? Math.max(...bars4096.map((b) => b.ms)) : 1;
  const barMax = 216;
  const rx = 508;

  const barTones = {
    naive_5op: muted,
    torch_softmax: cat3,
    triton_fused: accent,
  };

  const naiveBar = bars4096.find((b) => b.variant === 'naive_5op');
  const torchBar = bars4096.find((b) => b.variant === 'torch_softmax');
  const tritonBar = bars4096.find((b) => b.variant === 'triton_fused');

  const point = `Unfused versus fused row-wise softmax memory traffic on the RTX 3060 (${bwCeilingLabel} GB/s measured VRAM bus): five separate PyTorch ops move 32 bytes per float32 element across four passes (naive 5-op: ${naiveBar?.msLabel || ''} ms, ${naiveBar?.effectiveGbsLabel || ''} GB/s effective, ${naiveBar?.actualGbsLabel || ''} GB/s actual bus); a fused Triton kernel loads each row once with tl.load and stores once with tl.store for 8 bytes per element (${tritonBar?.msLabel || ''} ms, ${tritonBar?.effectiveGbsLabel || ''} GB/s, ${speedup4kLabel} faster than naive and ${pctCeiling4kLabel} of the measured ceiling, beating torch.softmax at ${torchBar?.msLabel || ''} ms).`;

  return (
    <svg viewBox="0 0 760 554" role="img" aria-label={point} fontSize="13">
      <title>{point}</title>
      <defs>
        <marker id="sm-arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
        <marker id="sm-arr-dk" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Unfused 5-op softmax vs fused Triton kernel (float32)
      </text>

      {/* ==================== LEFT TOP: UNFUSED 5 OPS ==================== */}
      <text x="20" y="58" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.04em" fill={quiet}>
        UNFUSED: 5 SEPARATE PYTORCH OPS
      </text>
      <rect x="292" y="43" width="184" height="22" rx="11" fill={bg} stroke={edge} strokeWidth="1.2" />
      <text x="384" y="58" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        32 B/element (4 passes)
      </text>

      {ops.map((op, i) => {
        const w = 78;
        const gap = 16;
        const x = 20 + i * (w + gap);
        const cx = x + w / 2;
        const rxArrow = op.writes ? cx - 15 : cx;
        const wxArrow = cx + 15;
        return (
          <g key={op.label}>
            <rect x={x} y="74" width={w} height="34" rx="6" fill={bg} stroke={edge} strokeWidth="1.3" />
            <text x={cx} y="96" textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="600" fill={ink}>
              {op.label}
            </text>
            {/* Read arrow (VRAM -> op) */}
            <path d={`M${rxArrow} 195V112`} fill="none" stroke={edge} strokeWidth="1.4" markerEnd="url(#sm-arr)" />
            <text x={rxArrow} y="140" textAnchor="middle" fontSize="11.5" fill={ink} {...halo}>
              read 4 B
            </text>
            {/* Write arrow (op -> VRAM) */}
            {op.writes && (
              <>
                <path d={`M${wxArrow} 112V195`} fill="none" stroke={edge} strokeWidth="1.4" markerEnd="url(#sm-arr)" />
                <text x={wxArrow} y="172" textAnchor="middle" fontSize="11.5" fill={quiet} {...halo}>
                  write 4 B
                </text>
              </>
            )}
          </g>
        );
      })}

      {/* VRAM bar (top) */}
      <rect x="20" y="198" width="456" height="28" rx="5" fill={tint} stroke={edge} strokeWidth="1.3" />
      <text x="248" y="217" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        VRAM (GDDR6, {bwCeilingLabel} GB/s measured)
      </text>

      {/* ==================== LEFT BOTTOM: FUSED TRITON ==================== */}
      <text x="20" y="258" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.04em" fill={quiet}>
        FUSED: 1 TRITON PROGRAM PER ROW
      </text>
      <rect x="308" y="243" width="168" height="22" rx="11" fill={accent} />
      <text x="392" y="258" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={bg}>
        8 B/element (1 pass)
      </text>

      {/* On-chip SRAM / registers container */}
      <rect x="20" y="274" width="456" height="102" rx="9" fill={accent} fillOpacity="0.06" stroke={accent} strokeWidth="1.65" />
      <text x="34" y="294" fontSize="12.5" fontWeight="700" fill={ink}>
        On-chip SRAM / registers
      </text>
      <text x="34" y="311" fontSize="11.5" fontFamily={mono} fill={quiet}>
        tl.program_id(0) owns 1 row · BLOCK_SIZE = 2^k + mask
      </text>

      {/* 5 internal fused boxes */}
      {fusedOps.map((label, i) => {
        const w = 68;
        const gap = 22;
        const x = 34 + i * (w + gap);
        const cx = x + w / 2;
        return (
          <g key={label}>
            <rect x={x} y="326" width={w} height="34" rx="6" fill={bg} stroke={accent} strokeWidth="1.35" />
            <text x={cx} y="348" textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="700" fill={ink}>
              {label}
            </text>
            {i < fusedOps.length - 1 && (
              <path d={`M${x + w + 2} 343H${x + w + gap - 2}`} fill="none" stroke={accent} strokeWidth="1.4" markerEnd="url(#sm-arr-dk)" />
            )}
          </g>
        );
      })}

      {/* Single read and single write arrow */}
      <path d="M138 437V380" fill="none" stroke={accent} strokeWidth="1.8" markerEnd="url(#sm-arr-dk)" />
      <text x="148" y="405" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        tl.load · 4 B/el
      </text>
      <text x="148" y="422" fontSize="11.5" fontFamily={mono} fill={quiet}>
        other = -inf
      </text>

      <path d="M340 378V435" fill="none" stroke={accent} strokeWidth="1.8" markerEnd="url(#sm-arr-dk)" />
      <text x="350" y="405" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        tl.store · 4 B/el
      </text>
      <text x="350" y="422" fontSize="11.5" fontFamily={mono} fill={quiet}>
        mask = cols &lt; n
      </text>

      {/* VRAM bar (bottom) */}
      <rect x="20" y="438" width="456" height="28" rx="5" fill={tint} stroke={edge} strokeWidth="1.3" />
      <text x="248" y="457" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        VRAM (GDDR6, {bwCeilingLabel} GB/s measured)
      </text>

      {/* ==================== RIGHT PANEL: MEASURED BAR CHART ==================== */}
      <rect x="492" y="44" width="248" height="422" rx="9" fill={surface} stroke={edge} strokeWidth="1.25" />
      <text x={rx} y="66" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.04em" fill={quiet}>
        MEASURED · 4,096 × 4,096
      </text>
      <text x={rx} y="84" fontSize="11.5" fill={quiet}>
        RTX 3060, float32 median time
      </text>

      {bars4096.map((b, i) => {
        const y0 = 108 + i * 78;
        const bw = Math.max(8, (b.ms / maxMs) * barMax);
        const isTriton = b.variant === 'triton_fused';
        const isNaive = b.variant === 'naive_5op';
        return (
          <g key={b.variant}>
            <text x={rx} y={y0} fontSize="12.5" fontWeight={isTriton ? '700' : '600'} fill={ink}>
              {b.label}
            </text>
            <text x={rx + barMax} y={y0} textAnchor="end" fontSize="12" fontFamily={mono} fontWeight={isTriton ? '700' : '500'} fill={ink}>
              {b.msLabel} ms
            </text>
            <rect
              x={rx}
              y={y0 + 8}
              width={bw}
              height="18"
              rx="2"
              fill={barTones[b.variant] || cat3}
              stroke={isTriton ? accent : edge}
              strokeWidth="1.1"
            />
            <text x={rx} y={y0 + 42} fontSize="11.5" fontFamily={mono} fontWeight={isTriton ? '700' : '400'} fill={isTriton ? ink : quiet}>
              {b.effectiveGbsLabel} GB/s effective
            </text>
            {isNaive && (
              <text x={rx} y={y0 + 57} fontSize="11.5" fontFamily={mono} fill={quiet}>
                ({b.actualGbsLabel} GB/s actual bus)
              </text>
            )}
          </g>
        );
      })}

      {/* Headline callout card */}
      <rect x="504" y="348" width="224" height="104" rx="8" fill={bg} stroke={accent} strokeWidth="1.55" />
      <text x="616" y="376" textAnchor="middle" fontSize="15" fontFamily={mono} fontWeight="700" fill={ink}>
        {speedup4kLabel} vs naive
      </text>
      <text x="616" y="398" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
        {pctCeiling4kLabel} of ceiling
      </text>
      <text x="616" y="418" textAnchor="middle" fontSize="11.5" fill={quiet}>
        ({tritonBar?.effectiveGbsLabel || ''} / {bwCeilingLabel} GB/s)
      </text>
      <text x="616" y="438" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        32 B ÷ 8 B = 4.0 × predicted
      </text>

      {/* ==================== FOOTNOTE STRIP ==================== */}
      <rect x="20" y="482" width="720" height="58" rx="8" fill={surface} stroke={edge} strokeWidth="1.15" />
      <text x="34" y="505" fontSize="11.5" fill={ink}>
        At 4,096 × 8,192: Triton{' '}
        <tspan fontFamily={mono} fontWeight="700">{note8192.tritonMs} ms</tspan>
        {' '}({note8192.tritonGbs} GB/s,{' '}
        <tspan fontFamily={mono} fontWeight="700">{note8192.speedup}</tspan>
        ).
      </text>
      <text x="34" y="526" fontSize="11.5" fill={quiet}>
        At non-power-of-two 4,096 × 3,000: Triton{' '}
        <tspan fontFamily={mono} fontWeight="600" fill={ink}>{note3000.tritonMs} ms</tspan>
        {' '}({note3000.tritonGbs} GB/s) vs torch.softmax{' '}
        <tspan fontFamily={mono}>{note3000.torchMs} ms</tspan>.
      </text>
    </svg>
  );
}
