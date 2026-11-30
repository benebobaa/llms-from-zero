export default function Ch2301AtAGlance() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  return (
    <svg
      viewBox="0 0 760 356"
      role="img"
      aria-label="Chapter 2.3 at a glance: logits (one score per vocabulary entry, 50,257 for GPT-2) pass through softmax (exp, normalise; subtract the max first to prevent overflow) to produce probabilities p that sum to 1. From there two lanes branch: the upper Training lane runs cross-entropy (−log p of the true token, starting at log V = 10.825, perplexity = e^loss) to gradient p minus onehot to backprop into weights (Ch 1.2); the lower Generation lane applies temperature divide by T, then top-k or top-p, then draws one token, then appends and repeats (Ch 0.1)."
      fontSize="13"
    >
      <defs>
        <marker
          id="c2301-arrow"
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
          id="c2301-arrow-accent"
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
        Ch 2.3 at a glance: from 50,257 raw scores to training gradients or a next token
      </text>

      {/* Lane backdrops */}
      <rect x="336" y="48" width="406" height="132" rx="10" fill={surface} stroke={edge} strokeWidth="1" strokeDasharray="4 3" />
      <text x="348" y="67" fontSize="11" fontFamily={mono} fontWeight="700" letterSpacing="0.06em" fill={ink}>
        TRAINING
      </text>

      <rect x="336" y="196" width="406" height="132" rx="10" fill={surface} stroke={edge} strokeWidth="1" strokeDasharray="4 3" />
      <text x="348" y="215" fontSize="11" fontFamily={mono} fontWeight="700" letterSpacing="0.06em" fill={ink}>
        GENERATION
      </text>

      {/* Shared start: logits -> softmax -> probabilities p */}
      <g>
        <rect x="18" y="142" width="124" height="92" rx="8" fill={surface} stroke={edge} strokeWidth="1.3" />
        <text x="80" y="166" textAnchor="middle" fontSize="13.5" fontWeight="700" fill={ink}>
          logits
        </text>
        <text x="80" y="185" textAnchor="middle" fontSize="11" fill={quiet}>
          one score per
        </text>
        <text x="80" y="200" textAnchor="middle" fontSize="11" fill={quiet}>
          vocabulary entry
        </text>
        <text x="80" y="219" textAnchor="middle" fontSize="10.5" fontFamily={mono} fill={ink}>
          (50,257 for GPT-2)
        </text>
      </g>

      {/* Arrow: logits -> p (with softmax label + note underneath) */}
      <line x1="142" y1="188" x2="210" y2="188" stroke={accent} strokeWidth="1.8" markerEnd="url(#c2301-arrow-accent)" />
      <text x="176" y="165" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>
        softmax
      </text>
      <text x="176" y="180" textAnchor="middle" fontSize="10.5" fill={quiet}>
        (exp, normalise)
      </text>

      {/* Small note attached to softmax */}
      <line x1="176" y1="194" x2="176" y2="250" stroke={edge} strokeWidth="1" strokeDasharray="3 2" />
      <rect x="86" y="252" width="180" height="44" rx="6" fill={bg} stroke={edge} strokeWidth="1.1" />
      <text x="176" y="270" textAnchor="middle" fontSize="10.5" fontWeight="600" fill={ink}>
        subtract the max first
      </text>
      <text x="176" y="286" textAnchor="middle" fontSize="10.5" fill={quiet}>
        (exact, prevents overflow)
      </text>

      {/* Probabilities box */}
      <g>
        <rect
          x="212"
          y="148"
          width="102"
          height="80"
          rx="8"
          fill={accent}
          fillOpacity="0.09"
          stroke={accent}
          strokeWidth="1.8"
        />
        <text x="263" y="178" textAnchor="middle" fontSize="13" fontWeight="700" fill={ink}>
          probabilities p
        </text>
        <text x="263" y="198" textAnchor="middle" fontSize="11" fontFamily={mono} fill={quiet}>
          (sum to 1)
        </text>
      </g>

      {/* Fork from probabilities p to both lanes */}
      <path d="M314 172 H326 V112 H346" fill="none" stroke={accent} strokeWidth="1.6" markerEnd="url(#c2301-arrow-accent)" />
      <path d="M314 204 H326 V268 H346" fill="none" stroke={cat2} strokeWidth="1.6" markerEnd="url(#c2301-arrow)" />

      {/* Upper lane: Training */}
      <g>
        {/* Cross-entropy */}
        <rect x="348" y="80" width="128" height="62" rx="8" fill={bg} stroke={accent} strokeWidth="1.6" />
        <text x="412" y="103" textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
          cross-entropy
        </text>
        <text x="412" y="123" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
          −log p(true token)
        </text>
        {/* Small note on cross-entropy */}
        <text x="488" y="164" textAnchor="middle" fontSize="10.5" fontStyle="italic" fill={quiet}>
          starts at log V = 10.825; perplexity = e^loss
        </text>

        <line x1="476" y1="111" x2="494" y2="111" stroke={accent} strokeWidth="1.5" markerEnd="url(#c2301-arrow-accent)" />

        {/* Gradient */}
        <rect x="496" y="80" width="106" height="62" rx="8" fill={bg} stroke={accent} strokeWidth="1.6" />
        <text x="549" y="103" textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
          gradient
        </text>
        <text x="549" y="123" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
          p − onehot
        </text>

        <line x1="602" y1="111" x2="620" y2="111" stroke={edge} strokeWidth="1.5" markerEnd="url(#c2301-arrow)" />

        {/* Backprop */}
        <rect x="622" y="80" width="108" height="62" rx="8" fill={bg} stroke={edge} strokeWidth="1.25" strokeDasharray="5 3" />
        <text x="676" y="103" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
          backprop into
        </text>
        <text x="676" y="121" textAnchor="middle" fontSize="11.5" fill={quiet}>
          weights (Ch 1.2)
        </text>
      </g>

      {/* Lower lane: Generation */}
      <g>
        {/* temperature ÷ T */}
        <rect x="348" y="236" width="84" height="62" rx="8" fill={bg} stroke={edge} strokeWidth="1.35" />
        <text x="390" y="261" textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
          temperature
        </text>
        <text x="390" y="280" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
          ÷ T
        </text>

        <line x1="432" y1="267" x2="446" y2="267" stroke={edge} strokeWidth="1.4" markerEnd="url(#c2301-arrow)" />

        {/* top-k / top-p */}
        <rect x="448" y="236" width="82" height="62" rx="8" fill={bg} stroke={edge} strokeWidth="1.35" />
        <text x="489" y="261" textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
          top-k /
        </text>
        <text x="489" y="279" textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
          top-p
        </text>

        <line x1="530" y1="267" x2="544" y2="267" stroke={edge} strokeWidth="1.4" markerEnd="url(#c2301-arrow)" />

        {/* draw one token */}
        <rect x="546" y="236" width="80" height="62" rx="8" fill={bg} stroke={accent} strokeWidth="1.5" />
        <text x="586" y="261" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>
          draw one
        </text>
        <text x="586" y="279" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>
          token
        </text>

        <line x1="626" y1="267" x2="640" y2="267" stroke={edge} strokeWidth="1.4" markerEnd="url(#c2301-arrow)" />

        {/* append and repeat */}
        <rect x="642" y="236" width="88" height="62" rx="8" fill={bg} stroke={edge} strokeWidth="1.25" strokeDasharray="5 3" />
        <text x="686" y="259" textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
          append &amp;
        </text>
        <text x="686" y="275" textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
          repeat
        </text>
        <text x="686" y="291" textAnchor="middle" fontSize="10" fill={quiet}>
          (Ch 0.1)
        </text>

        <text x="539" y="317" textAnchor="middle" fontSize="10.5" fontStyle="italic" fill={quiet}>
          logits are divided by T before softmax, then filtered and renormalised
        </text>
      </g>

      <text x="20" y="346" fontSize="11" fill={quiet}>
        About twenty lines of code connect the final linear layer to training loss and chat API knobs.
      </text>
    </svg>
  );
}
