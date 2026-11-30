export default function Ch3106MultiHead() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const cat3 = 'var(--cds-chart-categorical-3)';
  const cat4 = 'var(--cds-chart-categorical-4)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const border = 'var(--cds-border)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const heads = [
    { id: 0, label: 'head 0', tone: accent, op: 0.16 },
    { id: 1, label: 'head 1', tone: cat2, op: 0.18 },
    { id: 2, label: 'head 2', tone: cat3, op: 0.22 },
    { id: 3, label: 'head 3', tone: cat4, op: 0.30 },
  ];

  const laneY = (i) => 94 + i * 56;
  const laneH = 44;

  return (
    <svg
      viewBox="0 0 760 478"
      role="img"
      aria-label="Multi-head attention illustrated with Lab 3.1 numbers (d_model equals 64, n_head equals 4, d_head equals 16) and GPT-2 small (d_model equals 768, n_head equals 12, d_head equals 64). Input X of shape [B, T, 64] passes through W_q, W_k, W_v (64 to 64) to produce Q, K, V [B, T, 64], splits via view plus transpose into 4 parallel head lanes of shape [B, T, 16] (combined [B, 4, T, 16]). Each head computes Scaled Dot-Product Attention with its own [T, T] weights (combined [B, 4, T, T], n_head times more attention-matrix memory) and head output [B, T, 16]. Concat (transpose plus view) merges them back to [B, T, 64] and W_o (64 to 64) mixes across heads to produce output [B, T, 64]. Parameters with biases: 4 d squared plus 4 d equals 16,640 for both n_head equals 1 and n_head equals 4 (GPT-2 small: 2,362,368). Verified vs F.scaled_dot_product_attention: max diff 1.34e-7."
      fontSize="13"
    >
      <title>Multi-head attention: split, parallel heads, concatenate, and W_o</title>
      <defs>
        <marker
          id="c3106-arrow"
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
          id="c3106-arrow-dark"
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
        Multi-head attention: split into parallel heads, concat, mix with W_o
      </text>
      <text x="20" y="48" fontSize="11.5" fontFamily={mono} fill={quiet}>
        Lab 3.1: d_model = 64, n_head = 4, d_head = 16   ·   GPT-2 small: d_model = 768, n_head = 12, d_head = 64
      </text>

      {/* ==================== COL 1: INPUT X ==================== */}
      <rect x="20" y="170" width="68" height="68" rx="8" fill={surface} stroke={edge} strokeWidth="1.25" />
      <text x="54" y="198" textAnchor="middle" fontSize="13" fontFamily={mono} fontWeight="700" fill={ink}>
        X
      </text>
      <text x="54" y="218" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        [B,T,64]
      </text>

      <path d="M88 204H102" fill="none" stroke={edge} strokeWidth="1.35" markerEnd="url(#c3106-arrow)" />

      {/* ==================== COL 2: W_q, W_k, W_v ==================== */}
      <rect x="104" y="148" width="90" height="112" rx="8" fill={bg} stroke={accent} strokeWidth="1.4" />
      <text x="149" y="172" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        W_q,W_k,W_v
      </text>
      <text x="149" y="191" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        64 → 64
      </text>
      <line x1="114" y1="202" x2="184" y2="202" stroke={border} strokeWidth="1" />
      <text x="149" y="222" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
        Q, K, V
      </text>
      <text x="149" y="242" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        [B, T, 64]
      </text>

      {/* Split label */}
      <text x="214" y="70" textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
        Split
      </text>
      <text x="214" y="84" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        view+T
      </text>

      {/* ==================== COL 3: 4 PARALLEL HEAD LANES ==================== */}
      <rect
        x="228"
        y="76"
        width="302"
        height="294"
        rx="10"
        fill={surface}
        stroke={edge}
        strokeWidth="1.2"
        strokeDasharray="4 3"
      />
      <text x="379" y="68" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
        4 parallel heads · combined [B, 4, T, 16]
      </text>

      {heads.map((h, i) => {
        const y = laneY(i);
        const cy = y + laneH / 2;
        return (
          <g key={h.id}>
            {/* Split fan arrow from Q,K,V */}
            <path
              d={`M194 204C212 204 212 ${cy} 236 ${cy}`}
              fill="none"
              stroke={edge}
              strokeWidth="1.25"
              markerEnd="url(#c3106-arrow)"
            />

            {/* Lane slice q_h, k_h, v_h */}
            <rect
              x="238"
              y={y}
              width="70"
              height={laneH}
              rx="6"
              fill={h.tone}
              fillOpacity={h.op}
              stroke={h.id === 0 ? accent : edge}
              strokeWidth={h.id === 0 ? 1.5 : 1.1}
            />
            <text x="273" y={y + 18} textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>
              {h.label}
            </text>
            <text x="273" y={y + 34} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
              [B,T,16]
            </text>

            {/* Arrow into SDPA box */}
            <path d={`M308 ${cy}H319`} fill="none" stroke={edge} strokeWidth="1.2" markerEnd="url(#c3106-arrow)" />

            {/* Scaled Dot-Product Attention box */}
            <rect
              x="321"
              y={y}
              width="126"
              height={laneH}
              rx="6"
              fill={bg}
              stroke={h.id === 0 ? accent : edge}
              strokeWidth={h.id === 0 ? 1.5 : 1.15}
            />
            <text x="384" y={y + 18} textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
              Scaled Dot-Product
            </text>
            <text x="384" y={y + 34} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
              Attn · w_{h.id} [T,T]
            </text>

            {/* Arrow into head_out */}
            <path d={`M447 ${cy}H458`} fill="none" stroke={edge} strokeWidth="1.2" markerEnd="url(#c3106-arrow)" />

            {/* head_out_h */}
            <rect
              x="460"
              y={y}
              width="62"
              height={laneH}
              rx="6"
              fill={h.tone}
              fillOpacity={h.op}
              stroke={h.id === 0 ? accent : edge}
              strokeWidth={h.id === 0 ? 1.5 : 1.1}
            />
            <text x="491" y={y + 18} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
              out_{h.id}
            </text>
            <text x="491" y={y + 34} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
              [B,T,16]
            </text>

            {/* Merge fan arrow into Concat */}
            <path
              d={`M522 ${cy}C540 ${cy} 540 204 558 204`}
              fill="none"
              stroke={edge}
              strokeWidth="1.25"
              markerEnd="url(#c3106-arrow)"
            />
          </g>
        );
      })}

      {/* Note + combined weights badge inside head group */}
      <text x="379" y="330" textAnchor="middle" fontSize="11.5" fontStyle="italic" fill={quiet}>
        each head computes its own [T, T] weights
      </text>
      <rect x="242" y="340" width="274" height="22" rx="4" fill={bg} stroke={accent} strokeWidth="1.25" />
      <text x="379" y="355" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
        weights [B, 4, T, T] · n_head× memory
      </text>

      {/* Concat label */}
      <text x="545" y="70" textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
        Concat
      </text>
      <text x="545" y="84" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        T+view
      </text>

      {/* ==================== COL 4: CONCAT [B, T, 64] ==================== */}
      <g>
        <rect x="560" y="152" width="76" height="104" rx="8" fill={bg} stroke={edge} strokeWidth="1.25" />
        <text x="598" y="170" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>
          Concat
        </text>
        {/* 4 side-by-side head slices showing width 16*4 = 64 */}
        {heads.map((h, i) => (
          <rect
            key={`cat-${h.id}`}
            x={570 + i * 14}
            y="180"
            width="14"
            height="44"
            fill={h.tone}
            fillOpacity={h.op + 0.12}
            stroke={edge}
            strokeWidth="0.9"
          />
        ))}
        <text x="598" y="244" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
          [B,T,64]
        </text>
      </g>

      <path d="M636 204H650" fill="none" stroke={accent} strokeWidth="1.45" markerEnd="url(#c3106-arrow-dark)" />

      {/* ==================== COL 5: W_o -> OUTPUT ==================== */}
      <rect x="652" y="128" width="88" height="68" rx="8" fill={bg} stroke={accent} strokeWidth="1.5" />
      <text x="696" y="150" textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="700" fill={ink}>
        W_o
      </text>
      <text x="696" y="168" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        64 → 64
      </text>
      <text x="696" y="186" textAnchor="middle" fontSize="11.5" fontStyle="italic" fill={quiet}>
        mixes heads
      </text>

      <path d="M696 196V220" fill="none" stroke={accent} strokeWidth="1.5" markerEnd="url(#c3106-arrow-dark)" />

      <rect
        x="652"
        y="222"
        width="88"
        height="58"
        rx="8"
        fill={accent}
        fillOpacity="0.1"
        stroke={accent}
        strokeWidth="1.9"
      />
      <text x="696" y="247" textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="700" fill={ink}>
        output
      </text>
      <text x="696" y="267" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
        [B,T,64]
      </text>

      {/* ==================== BOTTOM COMPARISON BAR ==================== */}
      <rect x="20" y="388" width="720" height="74" rx="8" fill={surface} stroke={accent} strokeWidth="1.25" />
      <text x="36" y="411" fontSize="12" fill={ink}>
        <tspan fontWeight="700">Parameters (with biases):</tspan>{' '}
        <tspan fontFamily={mono} fontWeight="700">4 d² + 4 d = 16,640</tspan> for BOTH{' '}
        <tspan fontFamily={mono}>n_head = 1</tspan> and <tspan fontFamily={mono}>n_head = 4</tspan>
      </text>
      <text x="36" y="431" fontSize="11.5" fontFamily={mono} fill={quiet}>
        GPT-2 small (d_model = 768, n_head = 12): 4 × 768² + 4 × 768 = 2,362,368 parameters
      </text>
      <text x="36" y="451" fontSize="11.5" fontFamily={mono} fill={ink}>
        Verified vs F.scaled_dot_product_attention: max diff 1.34 × 10⁻⁷
      </text>
    </svg>
  );
}
