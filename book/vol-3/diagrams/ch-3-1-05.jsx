export default function Ch3105MatrixForm() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat3 = 'var(--cds-chart-categorical-3)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const border = 'var(--cds-border)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  return (
    <svg
      viewBox="0 0 760 496"
      role="img"
      aria-label="Matrix form of scaled dot-product attention with tensor shapes. Input X of shape T by d_model (batched B, T, d_model) projects via W_q, W_k, and W_v to Q, K, and V. K transposes to K-transpose of shape d_k by T. Q times K-transpose (matching inner dimension d_k) produces scores of shape T by T (O of T-squared memory and time). Dividing by square root of d_k, adding causal mask M, and taking row-wise softmax gives lower-triangular weights of shape T by T. Multiplying weights by V (matching inner dimension T) yields output of shape T by d_v. In float16, T equals 1,024 uses 2.10 MB per head (201.3 MB at B equals 8, 12 heads), and T equals 8,192 uses 134.22 MB per head (34.36 GB at B equals 8, 32 heads)."
      fontSize="13"
    >
      <title>Matrix form of attention with tensor shapes and T² footprint</title>
      <defs>
        <pattern id="c3105-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="6" height="6" fill={surface} />
          <line x1="0" y1="0" x2="0" y2="6" stroke={cat3} strokeWidth="1.2" strokeOpacity="0.6" />
        </pattern>
        <marker
          id="c3105-arrow"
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
          id="c3105-arrow-dark"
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
        Matrix form of attention: follow the shapes to the [T, T] bottleneck
      </text>

      {/* ==================== INPUT X ==================== */}
      <g>
        <rect x="28" y="138" width="40" height="72" fill={surface} stroke={edge} strokeWidth="1.35" />
        <text x="48" y="179" textAnchor="middle" fontSize="13" fontFamily={mono} fontWeight="700" fill={ink}>
          X
        </text>
        <text x="20" y="226" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
          [T, d_model]
        </text>
        <text x="20" y="242" fontSize="11.5" fontFamily={mono} fill={quiet}>
          [B, T, d_model]
        </text>
      </g>

      {/* Three projection arrows from X */}
      <g fill="none" stroke={edge} strokeWidth="1.35">
        <path d="M68 156H94V88H176" markerEnd="url(#c3105-arrow)" />
        <path d="M68 174H176" markerEnd="url(#c3105-arrow)" />
        <path d="M68 192H94V316H176" markerEnd="url(#c3105-arrow)" />
      </g>
      <g fontSize="11.5" fontFamily={mono} fill={quiet} textAnchor="middle">
        <text x="135" y="76" fontWeight="600" fill={ink}>@ W_q</text>
        <text x="135" y="103">[d_model, d_k]</text>

        <text x="135" y="166" fontWeight="600" fill={ink}>@ W_k</text>
        <text x="135" y="189">[d_model, d_k]</text>

        <text x="135" y="306" fontWeight="600" fill={ink}>@ W_v</text>
        <text x="135" y="331">[d_model, d_v]</text>
      </g>

      {/* ==================== Q, K, K^T ==================== */}
      {/* Q [T, d_k] — heavy top edge = inner dim d_k */}
      <g>
        <rect x="180" y="60" width="34" height="58" fill={surface} stroke={edge} strokeWidth="1.3" />
        <line x1="180" y1="60" x2="214" y2="60" stroke={accent} strokeWidth="4" />
        <text x="197" y="94" textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="700" fill={ink}>
          Q
        </text>
        <text x="197" y="133" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
          [T, d_k]
        </text>
        <text x="197" y="148" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          [B, T, d_k]
        </text>
      </g>

      {/* K [T, d_k] */}
      <g>
        <rect x="180" y="162" width="34" height="58" fill={surface} stroke={edge} strokeWidth="1.3" />
        <text x="197" y="196" textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="700" fill={ink}>
          K
        </text>
        <text x="197" y="235" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
          [T, d_k]
        </text>
      </g>

      {/* transpose arrow K -> K^T */}
      <path d="M214 191H272" fill="none" stroke={edge} strokeWidth="1.35" markerEnd="url(#c3105-arrow)" />
      <text x="243" y="182" textAnchor="middle" fontSize="11.5" fontStyle="italic" fill={quiet}>
        transpose
      </text>

      {/* K^T [d_k, T] — heavy left edge = inner dim d_k */}
      <g>
        <rect x="276" y="174" width="58" height="34" fill={surface} stroke={edge} strokeWidth="1.3" />
        <line x1="276" y1="174" x2="276" y2="208" stroke={accent} strokeWidth="4" />
        <text x="305" y="196" textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="700" fill={ink}>
          Kᵀ
        </text>
        <text x="305" y="224" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
          [d_k, T]
        </text>
        <text x="305" y="240" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          [B, d_k, T]
        </text>
      </g>

      {/* Q and K^T meet at @ */}
      <path d="M214 89H366V117" fill="none" stroke={accent} strokeWidth="1.45" markerEnd="url(#c3105-arrow-dark)" />
      <path d="M334 191H366V149" fill="none" stroke={accent} strokeWidth="1.45" markerEnd="url(#c3105-arrow-dark)" />
      <circle cx="366" cy="133" r="14" fill={bg} stroke={accent} strokeWidth="1.65" />
      <text x="366" y="138" textAnchor="middle" fontSize="14" fontFamily={mono} fontWeight="700" fill={ink}>
        @
      </text>
      <text x="306" y="80" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        inner: d_k = d_k
      </text>
      <path d="M380 133H400" fill="none" stroke={accent} strokeWidth="1.5" markerEnd="url(#c3105-arrow-dark)" />

      {/* ==================== SCORES [T, T] ==================== */}
      <g>
        {/* O(T^2) badge */}
        <rect x="382" y="54" width="136" height="22" rx="4" fill={accent} />
        <text x="450" y="69" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={bg}>
          O(T²) memory &amp; time
        </text>
        {/* Square block */}
        <rect
          x="404"
          y="84"
          width="92"
          height="92"
          fill={accent}
          fillOpacity="0.08"
          stroke={accent}
          strokeWidth="2.1"
        />
        {/* Subtle grid inside scores square */}
        {[1, 2, 3].map((k) => (
          <g key={`sg-${k}`} stroke={border} strokeWidth="1">
            <line x1={404 + k * 23} y1="84" x2={404 + k * 23} y2="176" />
            <line x1="404" y1={84 + k * 23} x2="496" y2={84 + k * 23} />
          </g>
        ))}
        <rect x="415" y="118" width="70" height="24" rx="3" fill={bg} fillOpacity="0.92" />
        <text x="450" y="134" textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="700" fill={ink}>
          scores
        </text>
        <text x="450" y="193" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
          [T, T]
        </text>
        <text x="450" y="209" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          [B, T, T]
        </text>
      </g>

      {/* Arrow: scores -> weights */}
      <path d="M496 130H624" fill="none" stroke={accent} strokeWidth="1.5" markerEnd="url(#c3105-arrow-dark)" />
      <g fontSize="11.5" fontFamily={mono} textAnchor="middle">
        <text x="560" y="102" fontWeight="600" fill={ink}>÷ √d_k + M</text>
        <text x="560" y="118" fill={quiet}>(causal mask)</text>
        <text x="560" y="148" fontWeight="600" fill={ink}>softmax</text>
        <text x="560" y="164" fill={quiet}>(dim = −1)</text>
      </g>

      {/* ==================== WEIGHTS [T, T] ==================== */}
      <g>
        {/* Square block with lower-triangle shading & upper-triangle hatch */}
        <polygon points="628,84 720,84 720,176" fill="url(#c3105-hatch)" />
        <polygon points="628,84 628,176 720,176" fill={accent} fillOpacity="0.14" />
        <line x1="628" y1="84" x2="720" y2="176" stroke={edge} strokeWidth="1" strokeDasharray="3 2" />
        <rect x="628" y="84" width="92" height="92" fill="none" stroke={accent} strokeWidth="1.9" />
        {/* Heavy top edge = inner dim T for weights @ V */}
        <line x1="628" y1="84" x2="720" y2="84" stroke={accent} strokeWidth="4" />
        <rect x="639" y="118" width="70" height="24" rx="3" fill={bg} fillOpacity="0.92" />
        <text x="674" y="134" textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="700" fill={ink}>
          weights
        </text>
        <text x="674" y="193" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
          [T, T]
        </text>
        <text x="674" y="209" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          [B, T, T]
        </text>
      </g>

      {/* ==================== BOTTOM ROW: V @ WEIGHTS -> OUTPUT ==================== */}
      {/* V [T, d_v] — heavy left edge = inner dim T */}
      <g>
        <rect x="180" y="286" width="36" height="60" fill={surface} stroke={edge} strokeWidth="1.3" />
        <line x1="180" y1="286" x2="180" y2="346" stroke={accent} strokeWidth="4" />
        <text x="198" y="321" textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="700" fill={ink}>
          V
        </text>
        <text x="198" y="362" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
          [T, d_v]
        </text>
        <text x="198" y="378" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          [B, T, d_v]
        </text>
      </g>

      {/* Connect V and weights to @ */}
      <path d="M216 316H496" fill="none" stroke={accent} strokeWidth="1.45" markerEnd="url(#c3105-arrow-dark)" />
      <path d="M674 216V266H514V299" fill="none" stroke={accent} strokeWidth="1.45" markerEnd="url(#c3105-arrow-dark)" />
      <text x="514" y="256" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        inner: T = T
      </text>

      <circle cx="514" cy="316" r="14" fill={bg} stroke={accent} strokeWidth="1.65" />
      <text x="514" y="321" textAnchor="middle" fontSize="14" fontFamily={mono} fontWeight="700" fill={ink}>
        @
      </text>
      <path d="M528 316H648" fill="none" stroke={accent} strokeWidth="1.5" markerEnd="url(#c3105-arrow-dark)" />
      <text x="588" y="306" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        weights @ V
      </text>

      {/* Output [T, d_v] */}
      <g>
        <rect
          x="652"
          y="286"
          width="40"
          height="60"
          fill={accent}
          fillOpacity="0.1"
          stroke={accent}
          strokeWidth="1.9"
        />
        <text x="672" y="321" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
          out
        </text>
        <text x="672" y="362" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
          [T, d_v]
        </text>
        <text x="672" y="378" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          [B, T, d_v]
        </text>
      </g>

      {/* ==================== BOTTOM REFERENCE STRIP ==================== */}
      <rect x="20" y="400" width="720" height="82" rx="8" fill={surface} stroke={edge} strokeWidth="1.15" />
      <text x="36" y="421" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        FLOAT16 [T, T] MATRIX SIZE (2 B/elem · 1 MB = 10⁶ B · 1 GB = 10⁹ B)
      </text>
      <line x1="36" y1="429" x2="724" y2="429" stroke={border} strokeWidth="1" />
      <text x="36" y="449" fontSize="11.5" fontFamily={mono} fill={ink}>
        <tspan fontWeight="700">T = 1,024:</tspan>  1,048,576 entries →{' '}
        <tspan fontWeight="700">2.10 MB / head</tspan>  (201.3 MB at B = 8, 12 heads)
      </text>
      <text x="36" y="470" fontSize="11.5" fontFamily={mono} fill={ink}>
        <tspan fontWeight="700">T = 8,192:</tspan>  67,108,864 entries →{' '}
        <tspan fontWeight="700">134.22 MB / head</tspan>  (34.36 GB at B = 8, 32 heads)
      </text>
    </svg>
  );
}
