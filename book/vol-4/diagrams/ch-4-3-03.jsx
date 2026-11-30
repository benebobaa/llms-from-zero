// Worked example of online softmax over two chunks: x = [2.0, 1.0 | 4.0, 0.0], v = [10, 20 | 30, 40].
// Exact mathematical trace (identical to Lab 4.3 and Ch 4.3 part 2).
import { C, mono } from './kit.jsx';

export default function Ch4303OnlineSoftmax() {
  const { edge, accent, ink, quiet, bg, surface, tint } = C;

  const cells = [
    { x: '2.0', v: '10', chunk: 1 },
    { x: '1.0', v: '20', chunk: 1 },
    { x: '4.0', v: '30', chunk: 2 },
    { x: '0.0', v: '40', chunk: 2 },
  ];
  const tblX = 148;
  const cellW = 118;

  const point =
    'Online softmax over two chunks [2.0, 1.0] and [4.0, 0.0] with values [10, 20, 30, 40]: Chunk 1 computes m_1 = 2.0, l_1 = 1.367879, o-tilde_1 = 17.357589. When Chunk 2 raises the max to m_2 = 4.0, rescaling the old state by alpha = exp(2 - 4) = 0.135335 gives l_1 * alpha = 0.185122 and o-tilde_1 * alpha = 2.349094. Adding Chunk 2 (sum 1.018316, weighted v 30.732626) gives l_2 = 1.203438, o-tilde_2 = 33.081720, and final output o = 27.489343, matching full-row softmax with |diff| = 0.00. Without alpha (Playground 8a), l = 2.386 and o = 20.154 (chunk 1 over-weighted by e^2 about 7.39x).';

  return (
    <svg viewBox="0 0 760 526" role="img" aria-label={point} fontSize="13">
      <title>{point}</title>
      <defs>
        <marker id="os-arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
        <marker id="os-arr-dk" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Online softmax over two chunks: rescale by α = exp(m_old − m_new)
      </text>

      {/* ==================== TOP INPUT BAR ==================== */}
      <text x={tblX + cellW} y="56" textAnchor="middle" fontSize="12" fontWeight="700" fill={ink}>
        Chunk 1: [2.0, 1.0]
      </text>
      <text x={tblX + 3 * cellW} y="56" textAnchor="middle" fontSize="12" fontWeight="700" fill={ink}>
        Chunk 2: [4.0, 0.0]
      </text>

      <text x={tblX - 12} y="85" textAnchor="end" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
        scores x
      </text>
      <text x={tblX - 12} y="115" textAnchor="end" fontSize="12" fontFamily={mono} fontWeight="600" fill={quiet}>
        values v
      </text>

      {cells.map((c, i) => {
        const cx = tblX + i * cellW;
        return (
          <g key={`cell-${i}`}>
            <rect x={cx} y="65" width={cellW} height="30" fill={c.chunk === 1 ? surface : bg} stroke={edge} strokeWidth="1.2" />
            <text x={cx + cellW / 2} y="85" textAnchor="middle" fontSize="13" fontFamily={mono} fontWeight="700" fill={ink}>
              {c.x}
            </text>
            <rect x={cx} y="95" width={cellW} height="30" fill={c.chunk === 1 ? surface : bg} stroke={edge} strokeWidth="1.2" />
            <text x={cx + cellW / 2} y="115" textAnchor="middle" fontSize="12.5" fontFamily={mono} fill={quiet}>
              {c.v}
            </text>
          </g>
        );
      })}

      {/* Vertical dashed chunk divider */}
      <line x1={tblX + 2 * cellW} y1="44" x2={tblX + 2 * cellW} y2="134" stroke={accent} strokeWidth="2" strokeDasharray="5 3" />

      {/* Connectors from input chunks into Step 1 and Step 2 */}
      <g fill="none" stroke={edge} strokeWidth="1.35">
        <path d={`M${tblX + cellW} 125V142H136V156`} markerEnd="url(#os-arr)" />
        <path d={`M${tblX + 3 * cellW} 125V142H622V156`} markerEnd="url(#os-arr)" />
      </g>

      {/* ==================== MIDDLE: STEP 1 -> RESCALE -> STEP 2 ==================== */}
      {/* Step 1 box */}
      <rect x="20" y="160" width="232" height="202" rx="9" fill={surface} stroke={edge} strokeWidth="1.3" />
      <text x="34" y="183" fontSize="12.5" fontWeight="700" fill={ink}>
        Step 1 · Chunk 1
      </text>
      <line x1="34" y1="193" x2="238" y2="193" stroke={edge} strokeWidth="1" />

      <text x="34" y="216" fontSize="11.5" fontFamily={mono} fill={ink}>
        m₁ = max(2.0, 1.0) = <tspan fontWeight="700">2.0</tspan>
      </text>
      <text x="34" y="240" fontSize="11.5" fontFamily={mono} fill={quiet}>
        e^(x − m₁) = [1.000, 0.368]
      </text>
      <text x="34" y="266" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        l₁ = 1.367879
      </text>
      <text x="34" y="294" fontSize="11.5" fontFamily={mono} fill={quiet}>
        õ₁ = 1.000×10 + 0.368×20
      </text>
      <text x="56" y="314" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        = 17.357589
      </text>
      <text x="34" y="346" fontSize="11.5" fill={quiet}>
        (local shift: m₁ = 2.0)
      </text>

      {/* Bridge arrows */}
      <path d="M252 260H268" fill="none" stroke={accent} strokeWidth="1.8" markerEnd="url(#os-arr-dk)" />
      <path d="M486 260H502" fill="none" stroke={accent} strokeWidth="1.8" markerEnd="url(#os-arr-dk)" />

      {/* Prominent Rescale Bridge box */}
      <rect x="270" y="160" width="216" height="202" rx="9" fill={tint} stroke={accent} strokeWidth="1.75" />
      <rect x="292" y="150" width="172" height="22" rx="11" fill={accent} />
      <text x="378" y="165" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={bg}>
        Rescale old state
      </text>

      <text x="284" y="196" fontSize="11.5" fontFamily={mono} fill={ink}>
        m₂ = max(2.0, 4.0) = <tspan fontWeight="700">4.0</tspan>
      </text>
      <text x="284" y="220" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        α = e^(2−4) = e⁻²
      </text>
      <text x="298" y="238" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        = 0.135335
      </text>

      {/* Two mini multiplications */}
      <rect x="282" y="254" width="192" height="42" rx="6" fill={bg} stroke={accent} strokeWidth="1.2" />
      <text x="378" y="271" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        l₁ × α
      </text>
      <text x="378" y="288" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        = 0.185122
      </text>

      <rect x="282" y="306" width="192" height="42" rx="6" fill={bg} stroke={accent} strokeWidth="1.2" />
      <text x="378" y="323" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        õ₁ × α
      </text>
      <text x="378" y="340" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        = 2.349094
      </text>

      {/* Step 2 box */}
      <rect x="504" y="160" width="236" height="202" rx="9" fill={surface} stroke={edge} strokeWidth="1.3" />
      <text x="518" y="183" fontSize="12.5" fontWeight="700" fill={ink}>
        Step 2 · Chunk 2 + merge
      </text>
      <line x1="518" y1="193" x2="726" y2="193" stroke={edge} strokeWidth="1" />

      <text x="518" y="216" fontSize="11.5" fontFamily={mono} fill={quiet}>
        e^(x − m₂) = [1.000, 0.018]
      </text>
      <text x="518" y="236" fontSize="11.5" fontFamily={mono} fill={quiet}>
        chunk sum = 1.018316
      </text>
      <text x="518" y="255" fontSize="11.5" fontFamily={mono} fill={quiet}>
        weighted v = 30.732626
      </text>

      <text x="518" y="283" fontSize="11.5" fontFamily={mono} fill={ink}>
        l₂ = 0.185122 + 1.018316
      </text>
      <text x="540" y="301" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        = 1.203438
      </text>
      <text x="518" y="327" fontSize="11.5" fontFamily={mono} fill={ink}>
        õ₂ = 2.349094 + 30.732626
      </text>
      <text x="540" y="345" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        = 33.081720
      </text>

      {/* Arrow down from Step 2 to Final comparison */}
      <path d="M622 362V375H246V386" fill="none" stroke={accent} strokeWidth="1.5" markerEnd="url(#os-arr-dk)" />

      {/* ==================== BOTTOM COMPARISON STRIP ==================== */}
      <rect x="20" y="388" width="452" height="122" rx="9" fill={bg} stroke={accent} strokeWidth="1.65" />
      <text x="36" y="410" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.04em" fill={quiet}>
        FINAL DIVIDE VS STANDARD FULL-ROW SOFTMAX
      </text>

      <text x="36" y="436" fontSize="11.5" fontWeight="700" fill={ink}>
        Online:
      </text>
      <text x="104" y="436" fontSize="11.5" fontFamily={mono} fill={ink}>
        o = õ₂ / l₂ = 33.081720 / 1.203438
      </text>
      <text x="456" y="436" textAnchor="end" fontSize="12.5" fontFamily={mono} fontWeight="700" fill={ink}>
        = 27.489343
      </text>

      <text x="36" y="462" fontSize="11.5" fontWeight="700" fill={quiet}>
        Full-row:
      </text>
      <text x="104" y="462" fontSize="11.5" fontFamily={mono} fill={quiet}>
        m = 4.0, l = 1.203438
      </text>
      <text x="456" y="462" textAnchor="end" fontSize="12.5" fontFamily={mono} fontWeight="700" fill={ink}>
        o = 27.489343
      </text>

      <rect x="36" y="476" width="118" height="22" rx="11" fill={accent} />
      <text x="95" y="491" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={bg}>
        |diff| = 0.00
      </text>
      <text x="166" y="491" fontSize="12" fill={ink}>
        mathematically identical to full-row softmax
      </text>

      {/* Bottom-right muted callout box: Playground 8a */}
      <rect x="488" y="388" width="252" height="122" rx="9" fill={surface} stroke={edge} strokeWidth="1.25" strokeDasharray="5 3" />
      <text x="502" y="410" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={quiet}>
        WITHOUT α (PLAYGROUND 8a)
      </text>
      <text x="502" y="435" fontSize="11.5" fontFamily={mono} fill={quiet}>
        l = 2.386  (wrong: 2 × too big)
      </text>
      <text x="502" y="456" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        o = 20.154 (off by 7.34)
      </text>
      <text x="502" y="479" fontSize="11.5" fill={quiet}>
        chunk 1 over-weighted by e² ≈ 7.39 ×
      </text>
      <text x="502" y="497" fontSize="11.5" fontStyle="italic" fill={quiet}>
        no crash, no NaN — silent bug
      </text>
    </svg>
  );
}
