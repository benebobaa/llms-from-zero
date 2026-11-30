export default function Ch3202PreNormBlock() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const border = 'var(--cds-border)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const spineX = 88;
  const branchX = 128;
  const boxW = 298;
  const boxMid = branchX + boxW / 2;

  // Bottom-to-top Y coordinates (Panel A)
  const yInput = 510;
  const yFork1 = 472;
  const yLn1Top = 424;
  const yLn1H = 34;
  const yAttnTop = 318;
  const yAttnH = 90;
  const yAdd1 = 290;

  const yFork2 = 254;
  const yLn2Top = 208;
  const yLn2H = 34;
  const yMlpTop = 108;
  const yMlpH = 84;
  const yAdd2 = 84;
  const yOut = 58;

  // Panel B coordinates
  const bX = 524;
  const bW = 216;
  const preSpineX = 562;
  const postSpineX = 562;

  const title =
    'The residual stream runs straight from input to output while attention and the MLP read a LayerNormed copy and add their updates back in; pre-norm keeps the highway unobstructed.';

  return (
    <svg
      viewBox="0 0 760 556"
      role="img"
      aria-label={`One pre-norm Transformer block with the residual stream: ${title} Panel A shows bottom-to-top flow for shape [2, 8, 64] with 4 heads: input x enters a straight vertical residual stream spine with two circled plus nodes; Sublayer 1 forks through LayerNorm 1 and Multi-Head Attention (Q/K/V [2, 4, 8, 16] to scores [2, 4, 8, 8] to concat + w_o [2, 8, 64]) back to x_1; Sublayer 2 forks through LayerNorm 2 and MLP (fc1 [2, 8, 256] to GELU to fc2 [2, 8, 64]) back to x_2; a bracket notes repeat N times (N = 12 in GPT-2 small), then final ln_f. Panel B compares Pre-norm (clean highway x + f(LN(x))) with Post-norm (LN sitting directly on the spine in LN(x + f(x))).`}
      fontSize="13"
    >
      <title>{title}</title>
      <defs>
        <marker
          id="c322-arrow"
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
          id="c322-arrow-dark"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
        <pattern id="c322-warn-hatch" patternUnits="userSpaceOnUse" width="6" height="6" patternTransform="rotate(45)">
          <rect width="6" height="6" fill={surface} />
          <line x1="0" y1="0" x2="0" y2="6" stroke={cat2} strokeWidth="1.6" />
        </pattern>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        One pre-norm Transformer block: an unobstructed residual stream
      </text>

      {/* ==================== PANEL A (left, ~68%) ==================== */}
      <text x="20" y="48" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.05em" fill={quiet}>
        A · PRE-NORM BLOCK (GPT-2, B=2, T=8, d=64, H=4)
      </text>

      {/* Thick vertical residual stream spine (bottom to top, zero boxes on it) */}
      <line x1={spineX} y1={yInput - 16} x2={spineX} y2={yAdd1 + 14} stroke={accent} strokeWidth="3.6" />
      <line x1={spineX} y1={yAdd1 - 14} x2={spineX} y2={yAdd2 + 14} stroke={accent} strokeWidth="3.6" />
      <path
        d={`M${spineX} ${yAdd2 - 14}V${yOut + 8}`}
        fill="none"
        stroke={accent}
        strokeWidth="3.6"
        markerEnd="url(#c322-arrow-dark)"
      />

      {/* Rotated spine label */}
      <text
        x="42"
        y="272"
        textAnchor="middle"
        fontSize="11.5"
        fontWeight="600"
        fill={ink}
        transform="rotate(-90 42 272)"
      >
        residual stream ([2, 8, 64], unobstructed +1 highway)
      </text>

      {/* Input label at bottom */}
      <rect x="28" y={yInput - 12} width="126" height="28" rx="6" fill={surface} stroke={accent} strokeWidth="1.4" />
      <text x="91" y={yInput + 6} textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        x  [2, 8, 64]
      </text>

      {/* Output label at top */}
      <text x="108" y={yOut + 6} fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        x_2 = x_1 + MLP(LN2(x_1))  [2, 8, 64]
      </text>

      {/* ---------- Sublayer 1 branch (bottom half) ---------- */}
      <circle cx={spineX} cy={yFork1} r="3.6" fill={accent} />
      <path
        d={`M${spineX} ${yFork1}H${boxMid}V${yLn1Top + yLn1H + 2}`}
        fill="none"
        stroke={edge}
        strokeWidth="1.45"
        markerEnd="url(#c322-arrow)"
      />

      {/* LayerNorm 1 */}
      <rect x={branchX} y={yLn1Top} width={boxW} height={yLn1H} rx="6" fill={surface} stroke={edge} strokeWidth="1.25" />
      <text x={branchX + 12} y={yLn1Top + 21} fontSize="12.5" fontWeight="600" fill={ink}>
        LayerNorm 1
      </text>
      <text x={branchX + boxW - 12} y={yLn1Top + 21} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
        [2, 8, 64]
      </text>

      {/* Arrow LN1 -> Attn */}
      <path
        d={`M${boxMid} ${yLn1Top}V${yAttnTop + yAttnH + 2}`}
        fill="none"
        stroke={edge}
        strokeWidth="1.45"
        markerEnd="url(#c322-arrow)"
      />

      {/* Multi-Head Attention */}
      <rect x={branchX} y={yAttnTop} width={boxW} height={yAttnH} rx="8" fill={bg} stroke={accent} strokeWidth="1.5" />
      <text x={branchX + 12} y={yAttnTop + 20} fontSize="12.5" fontWeight="700" fill={ink}>
        Multi-Head Attention
      </text>
      <text x={branchX + boxW - 10} y={yAttnTop + 20} textAnchor="end" fontSize="11.5" fontStyle="italic" fill={quiet}>
        mixes across tokens
      </text>
      <text x={branchX + 12} y={yAttnTop + 40} fontSize="11.5" fontFamily={mono} fill={ink}>
        Q/K/V  [2, 4, 8, 16]
      </text>
      <text x={branchX + 12} y={yAttnTop + 57} fontSize="11.5" fontFamily={mono} fill={ink}>
        → scores  [2, 4, 8, 8]
      </text>
      <text x={branchX + 12} y={yAttnTop + 74} fontSize="11.5" fontFamily={mono} fill={quiet}>
        → concat + w_o  [2, 8, 64]
      </text>

      {/* Arrow Attn -> first + node */}
      <path
        d={`M${boxMid} ${yAttnTop}V${yAdd1}H${spineX + 15}`}
        fill="none"
        stroke={edge}
        strokeWidth="1.5"
        markerEnd="url(#c322-arrow)"
      />

      {/* First + node */}
      <circle cx={spineX} cy={yAdd1} r="13" fill={bg} stroke={accent} strokeWidth="2" />
      <text x={spineX} y={yAdd1 + 5} textAnchor="middle" fontSize="15" fontWeight="700" fill={ink}>
        +
      </text>

      {/* Label above first + */}
      <text x="108" y={yAdd1 - 15} fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
        x_1 = x + Attn(LN1(x))  [2, 8, 64]
      </text>

      {/* ---------- Sublayer 2 branch (top half) ---------- */}
      <circle cx={spineX} cy={yFork2} r="3.6" fill={accent} />
      <path
        d={`M${spineX} ${yFork2}H${boxMid}V${yLn2Top + yLn2H + 2}`}
        fill="none"
        stroke={edge}
        strokeWidth="1.45"
        markerEnd="url(#c322-arrow)"
      />

      {/* LayerNorm 2 */}
      <rect x={branchX} y={yLn2Top} width={boxW} height={yLn2H} rx="6" fill={surface} stroke={edge} strokeWidth="1.25" />
      <text x={branchX + 12} y={yLn2Top + 21} fontSize="12.5" fontWeight="600" fill={ink}>
        LayerNorm 2
      </text>
      <text x={branchX + boxW - 12} y={yLn2Top + 21} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
        [2, 8, 64]
      </text>

      {/* Arrow LN2 -> MLP */}
      <path
        d={`M${boxMid} ${yLn2Top}V${yMlpTop + yMlpH + 2}`}
        fill="none"
        stroke={edge}
        strokeWidth="1.45"
        markerEnd="url(#c322-arrow)"
      />

      {/* MLP */}
      <rect x={branchX} y={yMlpTop} width={boxW} height={yMlpH} rx="8" fill={bg} stroke={accent} strokeWidth="1.5" />
      <text x={branchX + 12} y={yMlpTop + 20} fontSize="12.5" fontWeight="700" fill={ink}>
        MLP (d → 4d → d, GELU)
      </text>
      <text x={branchX + 12} y={yMlpTop + 37} fontSize="11.5" fontStyle="italic" fill={quiet}>
        transforms each token independently
      </text>
      <text x={branchX + 12} y={yMlpTop + 56} fontSize="11.5" fontFamily={mono} fill={ink}>
        fc1 [2, 8, 256] → GELU
      </text>
      <text x={branchX + 12} y={yMlpTop + 72} fontSize="11.5" fontFamily={mono} fill={quiet}>
        → fc2 [2, 8, 64]
      </text>

      {/* Arrow MLP -> second + node */}
      <path
        d={`M${boxMid} ${yMlpTop}V${yAdd2}H${spineX + 15}`}
        fill="none"
        stroke={edge}
        strokeWidth="1.5"
        markerEnd="url(#c322-arrow)"
      />

      {/* Second + node */}
      <circle cx={spineX} cy={yAdd2} r="13" fill={bg} stroke={accent} strokeWidth="2" />
      <text x={spineX} y={yAdd2 + 5} textAnchor="middle" fontSize="15" fontWeight="700" fill={ink}>
        +
      </text>

      {/* Right bracket spanning the whole block */}
      <path d="M434 84H446V476H434" fill="none" stroke={edge} strokeWidth="1.3" />
      <line x1="446" y1="280" x2="456" y2="280" stroke={edge} strokeWidth="1.3" />
      <g transform="rotate(-90 474 280)" textAnchor="middle" fontSize="11.5">
        <text x="474" y="276" fontWeight="600" fill={ink}>
          repeat N times (N = 12 in GPT-2 small)
        </text>
        <text x="474" y="292" fill={quiet}>
          then final ln_f
        </text>
      </g>

      {/* Vertical divider between Panel A and Panel B */}
      <line x1="510" y1="42" x2="510" y2="540" stroke={grid} strokeWidth="1.2" />

      {/* ==================== PANEL B (right, ~32%) ==================== */}
      <text x={bX} y="48" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.05em" fill={quiet}>
        B · PRE-NORM vs POST-NORM
      </text>

      {/* Top mini-card: Pre-norm (GPT-2) */}
      <rect x={bX} y="64" width={bW} height="206" rx="8" fill={surface} stroke={accent} strokeWidth="1.5" />
      <text x={bX + 12} y="86" fontSize="12.5" fontWeight="700" fill={ink}>
        Pre-norm (GPT-2)
      </text>
      <text x={bX + 12} y="103" fontSize="11.5" fontFamily={mono} fill={quiet}>
        x + f(LN(x))
      </text>

      {/* Pre-norm straight spine */}
      <line x1={preSpineX} y1="224" x2={preSpineX} y2="146" stroke={accent} strokeWidth="3.2" />
      <path
        d={`M${preSpineX} 124V112`}
        fill="none"
        stroke={accent}
        strokeWidth="3.2"
        markerEnd="url(#c322-arrow-dark)"
      />
      <circle cx={preSpineX} cy="212" r="3" fill={accent} />
      <path d={`M${preSpineX} 212H656V200`} fill="none" stroke={edge} strokeWidth="1.3" markerEnd="url(#c322-arrow)" />
      <rect x="614" y="176" width="84" height="22" rx="4" fill={bg} stroke={edge} strokeWidth="1.2" />
      <text x="656" y="191" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
        LN
      </text>
      <path d="M656 176V165" fill="none" stroke={edge} strokeWidth="1.3" markerEnd="url(#c322-arrow)" />
      <rect x="614" y="140" width="84" height="24" rx="4" fill={bg} stroke={accent} strokeWidth="1.3" />
      <text x="656" y="156" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
        sublayer f
      </text>
      <path
        d={`M656 140V135H${preSpineX + 12}`}
        fill="none"
        stroke={edge}
        strokeWidth="1.3"
        markerEnd="url(#c322-arrow)"
      />
      <circle cx={preSpineX} cy="135" r="11" fill={bg} stroke={accent} strokeWidth="1.8" />
      <text x={preSpineX} y="140" textAnchor="middle" fontSize="14" fontWeight="700" fill={ink}>
        +
      </text>

      {/* Clean highway badge */}
      <rect x={bX + 12} y="236" width={bW - 24} height="24" rx="5" fill={bg} stroke={accent} strokeWidth="1.2" />
      <text x={bX + bW / 2} y="252" textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
        clean highway
      </text>

      {/* Bottom mini-card: Post-norm (2017 Transformer) */}
      <rect x={bX} y="286" width={bW} height="228" rx="8" fill={bg} stroke={edge} strokeWidth="1.25" />
      <text x={bX + 12} y="308" fontSize="12.5" fontWeight="700" fill={ink}>
        Post-norm (2017)
      </text>
      <text x={bX + 12} y="325" fontSize="11.5" fontFamily={mono} fill={quiet}>
        LN(x + f(x))
      </text>

      {/* Post-norm spine interrupted by LN box */}
      <line x1={postSpineX} y1="444" x2={postSpineX} y2="404" stroke={cat2} strokeWidth="2.4" strokeDasharray="4 2.5" />
      <line x1={postSpineX} y1="382" x2={postSpineX} y2="371" stroke={cat2} strokeWidth="2.4" />
      <path
        d={`M${postSpineX} 346V336`}
        fill="none"
        stroke={cat2}
        strokeWidth="2.4"
        markerEnd="url(#c322-arrow)"
      />
      {/* LN ON THE SPINE (warning hatched box) */}
      <rect
        x={postSpineX - 24}
        y="347"
        width="48"
        height="24"
        rx="4"
        fill="url(#c322-warn-hatch)"
        stroke={accent}
        strokeWidth="2"
      />
      <rect x={postSpineX - 14} y="351" width="28" height="16" rx="2" fill={bg} />
      <text x={postSpineX} y="363" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        LN
      </text>
      <text x={postSpineX + 32} y="363" fontSize="11.5" fontWeight="600" fill={ink}>
        ← on spine!
      </text>

      {/* Side branch f only */}
      <circle cx={postSpineX} cy="434" r="3" fill={cat2} />
      <path d={`M${postSpineX} 434H656V420`} fill="none" stroke={edge} strokeWidth="1.3" markerEnd="url(#c322-arrow)" />
      <rect x="614" y="394" width="84" height="24" rx="4" fill={surface} stroke={edge} strokeWidth="1.2" />
      <text x="656" y="410" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
        sublayer f
      </text>
      <path
        d={`M656 394V393H${postSpineX + 12}`}
        fill="none"
        stroke={edge}
        strokeWidth="1.3"
        markerEnd="url(#c322-arrow)"
      />
      <circle cx={postSpineX} cy="393" r="11" fill={bg} stroke={edge} strokeWidth="1.6" />
      <text x={postSpineX} y="398" textAnchor="middle" fontSize="14" fontWeight="700" fill={ink}>
        +
      </text>

      {/* Warning callout */}
      <rect
        x={bX + 12}
        y="462"
        width={bW - 24}
        height="40"
        rx="5"
        fill={surface}
        stroke={cat2}
        strokeWidth="1.2"
        strokeDasharray="4 2.5"
      />
      <text x={bX + bW / 2} y="479" textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
        every gradient passes
      </text>
      <text x={bX + bW / 2} y="495" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        through LN
      </text>
    </svg>
  );
}
