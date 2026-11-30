// Ch 4.3 at a glance. Measured RTX 3060 badges come from ch-4-3-01.props.json
// (data/make-props.py, from data/lab-4-3-triton/*.csv and data/lab-4-1-roofline/matmul.csv).
import { C, mono } from './kit.jsx';

export default function Ch4301AtAGlance({
  oomT = '',
  naive4kTflops = '',
  softmaxSpeedup = '',
  softmaxGbs = '',
  attnSpeedup4k = '',
  sdpa4kMs = '',
  vramRatio4k = '',
  sdpa4kMib = '',
  sdpa16kTflops = '',
  sdpa16kPctRoof = '',
}) {
  const { edge, accent, ink, quiet, bg, surface } = C;
  const critical = 'var(--cds-chart-status-critical)';

  const pillars = [
    {
      x: 20,
      part: 'part 1',
      title: '1 · Triton',
      sub: 'block-level Python kernels',
      box: [
        { t: 'fused softmax', bold: true, isMono: false },
        { t: `${softmaxSpeedup} faster · ${softmaxGbs} GB/s`, bold: true, isMono: true },
      ],
      notes: ['compiler handles warps,', 'coalescing & SRAM'],
      focus: false,
    },
    {
      x: 268,
      part: 'part 2',
      title: '2 · Online softmax',
      sub: 'running (m, l, õ) state',
      box: [
        { t: 'α = exp(m_old − m_new)', bold: true, isMono: true },
        { t: 'rescales earlier chunks', bold: false, isMono: false },
      ],
      notes: ['exact in one pass', 'over row chunks'],
      focus: false,
    },
    {
      x: 516,
      part: 'part 3–4',
      title: '3 · FlashAttention',
      sub: 'tile Q, K, V through SRAM',
      box: [
        { t: '[B_r, B_c] stays on chip', bold: true, isMono: true },
        { t: 'never touches VRAM', bold: true, isMono: false },
      ],
      notes: ['O(T) peak VRAM;', 'causal skips upper △'],
      focus: true,
    },
  ];
  const pw = 224;
  const pTop = 170;
  const pH = 172;

  const results = [
    { x: 34, w: 216, headline: `${attnSpeedup4k} faster`, sub: `${sdpa4kMs} ms at T = 4,096` },
    { x: 264, w: 216, headline: `${vramRatio4k} less VRAM`, sub: `${sdpa4kMib} MiB at T = 4,096` },
    { x: 494, w: 232, headline: `${sdpa16kTflops} TFLOP/s`, sub: `T = 16,384 (${sdpa16kPctRoof} fp16 roof)` },
  ];

  const point = `Ch 4.3 at a glance: Triton fuses memory-bound ops at the block level (${softmaxSpeedup} faster softmax at ${softmaxGbs} GB/s), online softmax removes the full-row barrier by rescaling running (m, l, o-tilde) with alpha = exp(m_old - m_new), and FlashAttention tiles Q, K, V in SRAM so [B_r, B_c] never touches VRAM. Naive attention puts [B, H, T, T] in VRAM (O(T^2) OOM at T = ${oomT}, memory-bound at ${naive4kTflops} TFLOP/s at T = 4,096). Exact FlashAttention on the RTX 3060 is ${attnSpeedup4k} faster (${sdpa4kMs} ms), uses ${vramRatio4k} less VRAM (${sdpa4kMib} MiB) at T = 4,096, and reaches ${sdpa16kTflops} TFLOP/s at T = 16,384 (${sdpa16kPctRoof} of the fp16 ceiling).`;

  return (
    <svg viewBox="0 0 760 518" role="img" aria-label={point} fontSize="13">
      <title>{point}</title>
      <defs>
        <marker id="c43-arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
        <marker id="c43-arr-dk" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Ch 4.3 at a glance: Triton, online softmax and FlashAttention
      </text>

      {/* ---------- Tier 1: Problem box ---------- */}
      <rect x="20" y="46" width="720" height="88" rx="9" fill={surface} stroke={critical} strokeWidth="1.5" />
      <text x="36" y="67" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.05em" fill={quiet}>
        THE BOTTLENECK · STANDARD ATTENTION
      </text>
      <text x="36" y="92" fontSize="13.5" fontWeight="700" fill={ink}>
        Naive attention: [B, H, T, T] in VRAM
      </text>
      <text x="36" y="114" fontSize="11.5" fill={quiet}>
        materialises S and P in global memory every pass
      </text>

      {/* Two critical warning pills */}
      <rect x="378" y="57" width="348" height="29" rx="14.5" fill={critical} />
      <text x="552" y="76" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={bg}>
        ✕ O(T²) VRAM (OOM at T = {oomT})
      </text>
      <rect x="378" y="94" width="348" height="29" rx="14.5" fill={critical} />
      <text x="552" y="113" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={bg}>
        ✕ memory-bound ({naive4kTflops} TFLOP/s at T = 4,096)
      </text>

      {/* Connectors from problem box to three solution pillars */}
      <g fill="none" stroke={edge} strokeWidth="1.35">
        <path d="M380 134V149" />
        <path d="M132 149H628" />
        <path d="M132 149V167" markerEnd="url(#c43-arr)" />
        <path d="M380 149V167" markerEnd="url(#c43-arr)" />
        <path d="M628 149V167" markerEnd="url(#c43-arr)" />
      </g>

      {/* Horizontal arrows connecting the three pillars */}
      <g fill="none" stroke={accent} strokeWidth="1.5">
        <path d="M245 256H265" markerEnd="url(#c43-arr-dk)" />
        <path d="M493 256H513" markerEnd="url(#c43-arr-dk)" />
      </g>

      {/* ---------- Tier 2: Three connected solution pillars ---------- */}
      {pillars.map((p) => {
        const cx = p.x + pw / 2;
        const tagW = p.part.length * 7 + 16;
        return (
          <g key={p.title}>
            <rect
              x={p.x}
              y={pTop}
              width={pw}
              height={pH}
              rx="9"
              fill={p.focus ? accent : surface}
              fillOpacity={p.focus ? 0.08 : 1}
              stroke={p.focus ? accent : edge}
              strokeWidth={p.focus ? 1.75 : 1.25}
            />
            <rect
              x={cx - tagW / 2}
              y={pTop - 10}
              width={tagW}
              height="20"
              rx="10"
              fill={bg}
              stroke={p.focus ? accent : edge}
              strokeWidth="1.15"
            />
            <text x={cx} y={pTop + 4} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
              {p.part}
            </text>

            <text x={cx} y={pTop + 31} textAnchor="middle" fontSize="13.5" fontWeight="700" fill={ink}>
              {p.title}
            </text>
            <text x={cx} y={pTop + 50} textAnchor="middle" fontSize="11.5" fill={quiet}>
              {p.sub}
            </text>

            {/* Inner callout box */}
            <rect
              x={p.x + 10}
              y={pTop + 62}
              width={pw - 20}
              height="56"
              rx="6"
              fill={bg}
              stroke={p.focus ? accent : edge}
              strokeWidth={p.focus ? 1.45 : 1.15}
            />
            {p.box.map((line, j) => (
              <text
                key={`${p.title}-b-${j}`}
                x={cx}
                y={pTop + 84 + j * 21}
                textAnchor="middle"
                fontSize="11.5"
                fontFamily={line.isMono ? mono : undefined}
                fontWeight={line.bold ? '700' : '400'}
                fill={line.bold ? ink : quiet}
              >
                {line.t}
              </text>
            ))}

            {p.notes.map((line, j) => (
              <text key={`${p.title}-n-${j}`} x={cx} y={pTop + 139 + j * 17} textAnchor="middle" fontSize="11.5" fill={quiet}>
                {line}
              </text>
            ))}
          </g>
        );
      })}

      {/* Connector from pillars down to Result box */}
      <g fill="none" stroke={accent} strokeWidth="1.45">
        <path d="M132 342V358H628V342" stroke={edge} strokeWidth="1.25" />
        <path d="M380 342V374" markerEnd="url(#c43-arr-dk)" />
      </g>

      {/* ---------- Tier 3: Result box ---------- */}
      <rect x="20" y="378" width="720" height="110" rx="10" fill={accent} fillOpacity="0.06" stroke={accent} strokeWidth="1.75" />
      <rect x="34" y="368" width="64" height="20" rx="10" fill={accent} />
      <text x="66" y="382" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={bg}>
        part 5
      </text>
      <text x="110" y="403" fontSize="13" fontWeight="700" fill={ink}>
        Exact attention on RTX 3060 (T = 4,096 · B = 4, H = 12, d = 64, float16, causal)
      </text>

      {results.map((r) => {
        const cx = r.x + r.w / 2;
        return (
          <g key={r.headline}>
            <rect x={r.x} y="416" width={r.w} height="58" rx="7" fill={bg} stroke={accent} strokeWidth="1.35" />
            <text x={cx} y="441" textAnchor="middle" fontSize="14" fontFamily={mono} fontWeight="700" fill={ink}>
              {r.headline}
            </text>
            <text x={cx} y="462" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
              {r.sub}
            </text>
          </g>
        );
      })}

      <text x="20" y="508" fontSize="11.5" fill={quiet}>
        parts: 1 Triton fused softmax · 2 online softmax · 3 FlashAttention tiling · 4 IO complexity · 5 RTX 3060 scaling
      </text>
    </svg>
  );
}
