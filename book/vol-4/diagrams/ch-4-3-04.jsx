// FlashAttention tiling of Q, K, V through on-chip SRAM with tensor shapes and IO at T = 4,096.
// Numbers come from ch-4-3-04.props.json (data/make-props.py, from data/lab-4-3-triton/io-model.csv
// and data/lab-4-1-roofline/{specs,bandwidth,matmul}.csv).
import { C, mono } from './kit.jsx';

export default function Ch4304FlashTiling({
  B = 4,
  H = 12,
  D = 64,
  T = 4096,
  vramGB = 12,
  bwGbs = '',
  sharedKB = 100,
  registersKB = 256,
  sharedTheoreticalTBs = '',
  ridgeFp16 = '',
  qkvoMib = '',
  oneTtMib = '',
  stdIoMib = '',
  stdAi = '',
  flashNcIoMib = '',
  flashNcRatio = '',
  flashCausalIoMib = '',
  flashCausalRatio = '',
  flashCausalAi = '',
}) {
  const { edge, grid, accent, ink, quiet, bg, surface, tint } = C;
  const halo = { stroke: bg, strokeWidth: 4.5, paintOrder: 'stroke' };

  // Helper to draw a tall vertical matrix [T, d] split into horizontal stripes, one highlighted
  const StripedMatrix = ({ x, y, w = 48, h = 68, rows = 4, active = 1, name, tileLabel }) => {
    const sh = h / rows;
    return (
      <g>
        <rect x={x} y={y} width={w} height={h} fill={bg} stroke={edge} strokeWidth="1.2" />
        {Array.from({ length: rows - 1 }, (_, r) => (
          <line key={`l-${r}`} x1={x} y1={y + (r + 1) * sh} x2={x + w} y2={y + (r + 1) * sh} stroke={grid} strokeWidth="1" />
        ))}
        <rect
          x={x}
          y={y + active * sh}
          width={w}
          height={sh}
          fill={accent}
          fillOpacity="0.22"
          stroke={accent}
          strokeWidth="1.7"
        />
        <text x={x + w / 2} y={y + active * sh + sh / 2 + 4} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
          {tileLabel}
        </text>
        <text x={x + w / 2} y={y - 6} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
          {name}
        </text>
      </g>
    );
  };

  const tFmt = Number(T).toLocaleString('en-US');
  const point = `FlashAttention tiling of Q, K, V through on-chip SRAM: global VRAM (${vramGB} GB, ${bwGbs} GB/s measured) stores Q, K, V, O of shape [T, d] per head (${qkvoMib} MiB across B=${B}, H=${H} at T=${tFmt}) and never allocates the [T, T] score and probability matrices (${oneTtMib} MiB each). Each SM (${sharedKB} KB shared memory + ${registersKB} KB registers, ~${sharedTheoreticalTBs} TB/s theoretical) reads one Q_i [B_r, d] block once, streams K_j and V_j [B_c, d] blocks past it (causal stops at c_0 < r_1), computes S_ij = Q_i K_j^T / sqrt(d) and online softmax (m_i, l_i, P_ij) plus acc = alpha * acc + P_ij V_j in float32 on chip, and writes O_i [B_r, d] once. At T=${tFmt}, 3-kernel standard IO is ${stdIoMib} MiB (${stdAi} FLOP/B, memory-bound), FlashAttention (B_r=128) non-causal is ${flashNcIoMib} MiB (${flashNcRatio} less), and causal is ${flashCausalIoMib} MiB (${flashCausalRatio} less, ${flashCausalAi} FLOP/B > ridge ${ridgeFp16}, compute-bound).`;

  return (
    <svg viewBox="0 0 760 634" role="img" aria-label={point} fontSize="13">
      <title>{point}</title>
      <defs>
        <marker id="fa-arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
        <marker id="fa-arr-dk" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        FlashAttention: tile Q, K, V in SRAM — [B_r, B_c] never touches VRAM
      </text>

      {/* ==================== LEFT ZONE: GLOBAL MEMORY (VRAM) ==================== */}
      <rect x="20" y="48" width="246" height="476" rx="10" fill={surface} stroke={edge} strokeWidth="1.3" />
      <text x="34" y="70" fontSize="12" fontWeight="700" fill={ink}>
        Global memory (VRAM, {vramGB} GB)
      </text>
      <text x="34" y="87" fontSize="11.5" fontFamily={mono} fill={quiet}>
        [T, d]/head · Q,K,V,O = {qkvoMib} MiB
      </text>

      {/* Q matrix (row 1) */}
      <StripedMatrix x={36} y={110} w={48} h={64} rows={4} active={1} name="Q [T, d]" tileLabel="Q_i" />
      <text x="96" y="132" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        Q_i [B_r, d]
      </text>
      <text x="96" y="149" fontSize="11.5" fill={quiet}>
        stripes of height B_r
      </text>
      <text x="96" y="165" fontSize="11.5" fill={quiet}>
        1 SM owns 1 query tile
      </text>

      {/* K and V matrices (row 2) */}
      <StripedMatrix x={32} y={208} w={44} h={72} rows={4} active={1} name="K [T, d]" tileLabel="K_j" />
      <StripedMatrix x={94} y={208} w={44} h={72} rows={4} active={1} name="V [T, d]" tileLabel="V_j" />
      <text x="150" y="226" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        K_j, V_j
      </text>
      <text x="150" y="243" fontSize="11.5" fontFamily={mono} fill={ink}>
        [B_c, d]
      </text>
      <text x="150" y="261" fontSize="11.5" fill={quiet}>
        stream j = 0 …
      </text>
      <text x="36" y="297" fontSize="11.5" fill={quiet}>
        causal: c₀ &lt; r₁ (skips upper △)
      </text>

      {/* Ghosted / crossed-out [T, T] square */}
      <g>
        <rect x="36" y="316" width="76" height="76" fill={bg} stroke={edge} strokeWidth="1.35" strokeDasharray="4 3" />
        <line x1="36" y1="316" x2="112" y2="392" stroke={accent} strokeWidth="1.6" />
        <line x1="112" y1="316" x2="36" y2="392" stroke={accent} strokeWidth="1.6" />
        <text x="74" y="358" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink} {...halo}>
          [T, T]
        </text>
        <text x="122" y="335" fontSize="11.5" fontWeight="700" fill={ink}>
          S, P score &amp; prob
        </text>
        <text x="122" y="352" fontSize="11.5" fontFamily={mono} fill={quiet}>
          {oneTtMib} MiB each
        </text>
        <text x="122" y="369" fontSize="11.5" fontWeight="700" fill={ink}>
          NEVER ALLOCATED
        </text>
        <text x="122" y="385" fontSize="11.5" fontWeight="700" fill={ink}>
          IN VRAM
        </text>
      </g>

      {/* O matrix (row 4) */}
      <StripedMatrix x={36} y={428} w={48} h={68} rows={4} active={1} name="O [T, d]" tileLabel="O_i" />
      <text x="96" y="454" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        O_i [B_r, d]
      </text>
      <text x="96" y="472" fontSize="11.5" fill={quiet}>
        written once after
      </text>
      <text x="96" y="488" fontSize="11.5" fill={quiet}>
        inner K, V loop ends
      </text>

      {/* ==================== MEMORY BUS BOUNDARY ==================== */}
      <line x1="312" y1="48" x2="312" y2="524" stroke={accent} strokeWidth="3" strokeDasharray="7 4" />
      <text
        x="312"
        y="344"
        textAnchor="middle"
        fontSize="11.5"
        fontWeight="700"
        fill={ink}
        transform="rotate(-90 312 344)"
        {...halo}
      >
        Memory bus (GDDR6, {bwGbs} GB/s) — minimise crossings
      </text>

      {/* Crossing 1: Q_i read once */}
      <path d="M266 126H368" fill="none" stroke={accent} strokeWidth="1.8" markerEnd="url(#fa-arr-dk)" />
      <text x="312" y="117" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink} {...halo}>
        read once
      </text>

      {/* Crossing 2: K_j, V_j stream (looped arrow) */}
      <path d="M266 236H380" fill="none" stroke={accent} strokeWidth="1.8" markerEnd="url(#fa-arr-dk)" />
      <path d="M282 250C296 264 328 264 342 250" fill="none" stroke={edge} strokeWidth="1.25" strokeDasharray="3 2" markerEnd="url(#fa-arr)" />
      <text x="312" y="226" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink} {...halo}>
        stream j
      </text>

      {/* Crossing 3: O_i write once */}
      <path d="M370 474H269" fill="none" stroke={accent} strokeWidth="1.8" markerEnd="url(#fa-arr-dk)" />
      <text x="312" y="465" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink} {...halo}>
        write once
      </text>

      {/* ==================== RIGHT ZONE: ON-CHIP SRAM + REGISTERS ==================== */}
      <rect x="356" y="48" width="384" height="476" rx="10" fill={accent} fillOpacity="0.05" stroke={accent} strokeWidth="1.65" />
      <text x="372" y="70" fontSize="12" fontWeight="700" fill={ink}>
        On-chip SRAM + registers (1 SM)
      </text>
      <text x="372" y="87" fontSize="11.5" fontFamily={mono} fill={quiet}>
        ≤{sharedKB} KB shared + {registersKB} KB regs · ~{sharedTheoreticalTBs} TB/s theor.
      </text>

      {/* Resident Q_i box */}
      <rect x="372" y="100" width="352" height="50" rx="7" fill={bg} stroke={accent} strokeWidth="1.45" />
      <text x="384" y="121" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        Q_i [B_r, d]
      </text>
      <text x="484" y="121" fontSize="11.5" fill={quiet}>
        stays resident on chip
      </text>
      <text x="384" y="140" fontSize="11.5" fontFamily={mono} fill={quiet}>
        init fp32: m_i=−∞ · l_i=0 · acc [B_r, d]=0
      </text>

      {/* Inner loop over K_j, V_j */}
      <rect x="372" y="162" width="352" height="276" rx="8" fill={surface} stroke={edge} strokeWidth="1.25" strokeDasharray="5 3" />
      <text x="384" y="180" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        INNER LOOP: j = 0 … (causal: c₀ &lt; r₁)
      </text>

      {/* Step 1: Tensor cores Q_i K_j^T */}
      <rect x="384" y="191" width="318" height="60" rx="7" fill={bg} stroke={edge} strokeWidth="1.25" />
      <text x="396" y="210" fontSize="12" fontWeight="700" fill={ink}>
        1 · Tensor cores: S_ij = Q_i K_jᵀ / √d
      </text>
      <text x="396" y="227" fontSize="11.5" fontFamily={mono} fill={ink}>
        K_jᵀ [d, B_c] → S_ij [B_r, B_c] (fp32)
      </text>
      <text x="396" y="243" fontSize="11.5" fill={quiet}>
        optional causal mask on diagonal tile
      </text>
      <path d="M543 251V263" fill="none" stroke={edge} strokeWidth="1.35" markerEnd="url(#fa-arr)" />

      {/* Step 2: Online softmax */}
      <rect x="384" y="265" width="318" height="66" rx="7" fill={tint} stroke={accent} strokeWidth="1.45" />
      <text x="396" y="284" fontSize="12" fontWeight="700" fill={ink}>
        2 · Online softmax (in registers)
      </text>
      <text x="396" y="302" fontSize="11.5" fontFamily={mono} fill={ink}>
        m_i [B_r], α = exp(m_old − m_new)
      </text>
      <text x="396" y="320" fontSize="11.5" fontFamily={mono} fill={ink}>
        P_ij [B_r, B_c], l_i ← α·l_i + sum(P_ij)
      </text>
      <path d="M543 331V343" fill="none" stroke={edge} strokeWidth="1.35" markerEnd="url(#fa-arr)" />

      {/* Step 3: Tensor cores P_ij V_j */}
      <rect x="384" y="345" width="318" height="60" rx="7" fill={bg} stroke={edge} strokeWidth="1.25" />
      <text x="396" y="364" fontSize="12" fontWeight="700" fill={ink}>
        3 · Tensor cores: acc ← α·acc + P_ij V_j
      </text>
      <text x="396" y="381" fontSize="11.5" fontFamily={mono} fill={ink}>
        takes V_j [B_c, d] → acc [B_r, d] (fp32)
      </text>
      <text x="396" y="397" fontSize="11.5" fill={quiet}>
        S_ij and P_ij stay on chip and are discarded
      </text>

      {/* Loop-back arrow inside inner loop */}
      <path d="M702 375H716V221H705" fill="none" stroke={accent} strokeWidth="1.35" strokeDasharray="3 2" markerEnd="url(#fa-arr-dk)" />
      <text x="543" y="427" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        repeat for next (K_j, V_j) tile
      </text>

      {/* Arrow down to Final O_i */}
      <path d="M543 438V449" fill="none" stroke={accent} strokeWidth="1.45" markerEnd="url(#fa-arr-dk)" />

      {/* Final O_i box */}
      <rect x="372" y="451" width="352" height="52" rx="7" fill={bg} stroke={accent} strokeWidth="1.55" />
      <text x="384" y="473" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        After last j: O_i = (acc / l_i).to(fp16)
      </text>
      <text x="384" y="492" fontSize="11.5" fill={quiet}>
        shape [B_r, d] — exits left once to global VRAM
      </text>

      {/* ==================== FOOTER IO STRIP ==================== */}
      <rect x="20" y="538" width="720" height="82" rx="8" fill={surface} stroke={edge} strokeWidth="1.2" />
      <text x="34" y="558" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.04em" fill={quiet}>
        IO MODEL AT B = {B}, H = {H}, d = {D}, T = {tFmt} (FP16 · io-model.csv)
      </text>
      <line x1="34" y1="566" x2="726" y2="566" stroke={grid} strokeWidth="1" />

      {/* Col 1: Standard */}
      <text x="34" y="586" fontSize="11.5" fontWeight="700" fill={ink}>
        3-kernel standard IO: <tspan fontFamily={mono}>{stdIoMib} MiB</tspan>
      </text>
      <text x="34" y="606" fontSize="11.5" fontFamily={mono} fill={quiet}>
        {stdAi} FLOP/B (memory-bound)
      </text>

      <line x1="254" y1="572" x2="254" y2="612" stroke={grid} strokeWidth="1" />

      {/* Col 2: Flash non-causal */}
      <text x="266" y="586" fontSize="11.5" fontWeight="700" fill={ink}>
        Flash (B_r=128) non-causal
      </text>
      <text x="266" y="606" fontSize="11.5" fontFamily={mono} fill={ink}>
        {flashNcIoMib} MiB ({flashNcRatio} less)
      </text>

      <line x1="472" y1="572" x2="472" y2="612" stroke={grid} strokeWidth="1" />

      {/* Col 3: Flash causal */}
      <text x="484" y="586" fontSize="11.5" fontWeight="700" fill={ink}>
        Flash (B_r=128) causal: <tspan fontFamily={mono}>{flashCausalIoMib} MiB</tspan>
      </text>
      <text x="484" y="606" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        {flashCausalRatio} less · {flashCausalAi} &gt; {ridgeFp16} → compute
      </text>
    </svg>
  );
}
