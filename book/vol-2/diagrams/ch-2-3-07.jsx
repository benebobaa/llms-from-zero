export default function Ch2307TensorShapes() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // Vertical stack of blocks sized roughly in proportion to their last dimension
  const cx = 250; // center of main stack

  return (
    <svg
      viewBox="0 0 760 524"
      role="img"
      aria-label="Tensor shapes from token IDs to one loss number for a GPT-2 small training batch (batch 8, seq 1,024, d_model 768, V 50,257): token IDs [8, 1024] integers to embeddings [8, 1024, 768] (Ch 2.2) to transformer blocks (Vol 3) preserving [8, 1024, 768] to output linear layer weight [768, 50,257] = 38.6 M weights (31.0 percent of 124.4M, tied with embeddings, 77 M FLOP per token) to logits [8, 1024, 50,257] (411.7 M values, 1.65 GB in float32 plus 1.65 GB gradient) to reshape [8,192, 50,257] paired with targets.reshape(-1) [8,192] (shifted left by 1) to F.cross_entropy producing one scalar mean loss over 8,192 predictions. Side callout: inference scores only the last position [1, 50,257] about 201 KB in float32."
      fontSize="13"
    >
      <defs>
        <marker
          id="c2307-arrow"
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
          id="c2307-arrow-accent"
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
        Tensor shapes from token IDs to one loss number (GPT-2 small, batch = 8, seq = 1,024)
      </text>

      {/* 1. token IDs */}
      <rect x={cx - 88} y="48" width="176" height="40" rx="6" fill={surface} stroke={edge} strokeWidth="1.2" />
      <text x={cx} y="65" textAnchor="middle" fontSize="12" fontWeight="700" fill={ink}>
        1. token IDs
      </text>
      <text x={cx} y="81" textAnchor="middle" fontSize="11" fontFamily={mono} fill={quiet}>
        [8, 1024]  (integers)
      </text>
      <line x1={cx} y1="88" x2={cx} y2="108" stroke={edge} strokeWidth="1.4" markerEnd="url(#c2307-arrow)" />

      {/* 2. embeddings */}
      <rect x={cx - 122} y="110" width="244" height="40" rx="6" fill={surface} stroke={edge} strokeWidth="1.2" />
      <text x={cx} y="127" textAnchor="middle" fontSize="12" fontWeight="700" fill={ink}>
        2. embeddings (Ch 2.2)
      </text>
      <text x={cx} y="143" textAnchor="middle" fontSize="11" fontFamily={mono} fill={quiet}>
        [8, 1024, 768]
      </text>
      <line x1={cx} y1="150" x2={cx} y2="170" stroke={edge} strokeWidth="1.4" markerEnd="url(#c2307-arrow)" />

      {/* 3. transformer blocks */}
      <rect x={cx - 122} y="172" width="244" height="40" rx="6" fill={cat2} fillOpacity="0.14" stroke={edge} strokeWidth="1.2" strokeDasharray="5 3" />
      <text x={cx} y="189" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        3. transformer blocks (Vol 3)
      </text>
      <text x={cx} y="205" textAnchor="middle" fontSize="11" fontFamily={mono} fill={quiet}>
        preserves [8, 1024, 768]
      </text>
      <line x1={cx} y1="212" x2={cx} y2="232" stroke={edge} strokeWidth="1.4" markerEnd="url(#c2307-arrow)" />

      {/* 4. output linear layer */}
      <rect x={cx - 188} y="234" width="376" height="48" rx="6" fill={bg} stroke={cat2} strokeWidth="1.4" />
      <text x={cx} y="253" textAnchor="middle" fontSize="12" fontWeight="700" fill={ink}>
        4. output linear layer · weight [768, 50,257] = 38.6 M weights
      </text>
      <text x={cx} y="271" textAnchor="middle" fontSize="10.5" fontFamily={mono} fill={quiet}>
        31.0% of 124.4M, tied with embeddings · 77 M FLOP / token
      </text>
      <line x1={cx} y1="282" x2={cx} y2="302" stroke={accent} strokeWidth="1.8" markerEnd="url(#c2307-arrow-accent)" />

      {/* 5. logits (visibly largest block, highlighted) */}
      <rect
        x="20"
        y="304"
        width="460"
        height="62"
        rx="8"
        fill={accent}
        fillOpacity="0.1"
        stroke={accent}
        strokeWidth="2.2"
      />
      <text x={cx} y="325" textAnchor="middle" fontSize="13.5" fontWeight="700" fill={ink}>
        5. logits  [8, 1024, 50,257]
      </text>
      <text x={cx} y="344" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
        411.7 M values · 1.65 GB in float32 (+ 1.65 GB gradient)
      </text>
      <text x={cx} y="359" textAnchor="middle" fontSize="10" fill={quiet}>
        width scales with vocabulary size V = 50,257
      </text>
      <line x1={cx} y1="366" x2={cx} y2="388" stroke={accent} strokeWidth="1.6" markerEnd="url(#c2307-arrow-accent)" />

      {/* 6. reshape */}
      <rect x="44" y="390" width="412" height="44" rx="6" fill={surface} stroke={edge} strokeWidth="1.3" />
      <text x={cx} y="409" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        6. logits.reshape(-1, 50257) → [8,192, 50,257]
      </text>
      <text x={cx} y="425" textAnchor="middle" fontSize="10.5" fill={quiet}>
        flattens batch × seq into one list of 8,192 predictions
      </text>
      <line x1={cx} y1="434" x2={cx} y2="458" stroke={accent} strokeWidth="1.6" markerEnd="url(#c2307-arrow-accent)" />

      {/* Side input: targets.reshape(-1) */}
      <rect x="498" y="384" width="242" height="56" rx="8" fill={surface} stroke={accent} strokeWidth="1.4" />
      <text x="619" y="404" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        targets.reshape(-1) → [8,192]
      </text>
      <text x="619" y="421" textAnchor="middle" fontSize="10.5" fill={quiet}>
        input tokens shifted left by 1
      </text>
      <text x="619" y="434" textAnchor="middle" fontSize="10" fontFamily={mono} fill={quiet}>
        (t₂ … t<tspan dy="2" fontSize="7.5">T+1</tspan><tspan dy="-2">)</tspan>
      </text>
      <path d="M619 440 V484 H416" fill="none" stroke={accent} strokeWidth="1.6" markerEnd="url(#c2307-arrow-accent)" />

      {/* 7. F.cross_entropy */}
      <rect x="86" y="460" width="328" height="48" rx="8" fill={bg} stroke={accent} strokeWidth="2" />
      <text x={cx} y="480" textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="700" fill={ink}>
        7. F.cross_entropy(logits, targets)
      </text>
      <text x={cx} y="498" textAnchor="middle" fontSize="11" fill={quiet}>
        one scalar: mean loss over 8,192 predictions
      </text>

      {/* Side callout: inference */}
      <rect x="498" y="138" width="242" height="122" rx="10" fill={surface} stroke={edge} strokeWidth="1.3" strokeDasharray="4 3" />
      <text x="512" y="160" fontSize="11" fontFamily={mono} fontWeight="700" letterSpacing="0.05em" fill={ink}>
        INFERENCE CALLOUT
      </text>
      <text x="512" y="182" fontSize="11.5" fill={ink}>
        Inference scores only the last
      </text>
      <text x="512" y="198" fontSize="11.5" fill={ink}>
        position:
      </text>
      <text x="512" y="218" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        [1, 50,257] ≈ 201 KB in float32
      </text>
      <text x="512" y="238" fontSize="10.5" fill={quiet}>
        (output matrix still sits in VRAM)
      </text>
      <path d="M498 200 H460 V325 H482" fill="none" stroke={edge} strokeWidth="1.1" strokeDasharray="3 3" />
    </svg>
  );
}
