export default function Ch1102NeuronAnatomy() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  return (
    <svg
      viewBox="0 0 760 296"
      role="img"
      aria-label="Anatomy of a neuron with live numbers: x1 equals 6 times w1 1.1 equals 6.6, x2 equals 7.5 times w2 0.8 equals 6.0, plus bias minus 10.5 gives z equals 2.1, sigmoid of 2.1 equals 0.891, above 0.5 so predict passed"
      fontSize="13"
    >
      <defs>
        <marker
          id="neuron-arrow"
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

      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        Anatomy of a neuron: one student worked through
      </text>

      {/* Wires */}
      <g fill="none" stroke={accent} strokeWidth="1.5">
        {/* x1 -> Sigma */}
        <path d="M138 92H256L290 124" markerEnd="url(#neuron-arrow)" />
        {/* x2 -> Sigma */}
        <path d="M138 184H256L290 154" markerEnd="url(#neuron-arrow)" />
        {/* bias -> Sigma */}
        <path d="M374 226V184" markerEnd="url(#neuron-arrow)" />
        {/* Sigma -> sigma */}
        <path d="M456 140H480" markerEnd="url(#neuron-arrow)" />
        {/* sigma -> output */}
        <path d="M598 140H618" markerEnd="url(#neuron-arrow)" />
      </g>

      {/* Weight & product labels on wires */}
      <text x="197" y="70" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        w1 = 1.1
      </text>
      <text x="197" y="86" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
        1.1 × 6 = 6.6
      </text>

      <text x="197" y="202" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        w2 = 0.8
      </text>
      <text x="197" y="218" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
        0.8 × 7.5 = 6.0
      </text>

      {/* Input x1 */}
      <g>
        <rect x="20" y="62" width="118" height="60" rx="8" fill={surface} stroke={edge} strokeWidth="1.25" />
        <text x="79" y="88" textAnchor="middle" fontSize="13.5" fontFamily={mono} fontWeight="600" fill={ink}>
          x1 = 6
        </text>
        <text x="79" y="108" textAnchor="middle" fontSize="11.5" fill={quiet}>
          hours studied
        </text>
      </g>

      {/* Input x2 */}
      <g>
        <rect x="20" y="154" width="118" height="60" rx="8" fill={surface} stroke={edge} strokeWidth="1.25" />
        <text x="79" y="180" textAnchor="middle" fontSize="13.5" fontFamily={mono} fontWeight="600" fill={ink}>
          x2 = 7.5
        </text>
        <text x="79" y="200" textAnchor="middle" fontSize="11.5" fill={quiet}>
          hours slept
        </text>
      </g>

      {/* Bias box */}
      <g>
        <rect x="310" y="226" width="128" height="52" rx="8" fill={surface} stroke={edge} strokeWidth="1.25" />
        <text x="374" y="249" textAnchor="middle" fontSize="13" fontFamily={mono} fontWeight="600" fill={ink}>
          b = −10.5
        </text>
        <text x="374" y="268" textAnchor="middle" fontSize="11.5" fill={quiet}>
          bias
        </text>
      </g>

      {/* Sigma box (weighted sum) */}
      <g>
        <rect
          x="292"
          y="96"
          width="164"
          height="86"
          rx="10"
          fill={accent}
          fillOpacity="0.09"
          stroke={accent}
          strokeWidth="1.8"
        />
        <text x="374" y="120" textAnchor="middle" fontSize="13.5" fontWeight="600" fill={ink}>
          Σ  weighted sum
        </text>
        <text x="374" y="144" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
          z = 6.6 + 6.0 − 10.5
        </text>
        <text x="374" y="166" textAnchor="middle" fontSize="13.5" fontFamily={mono} fontWeight="700" fill={ink}>
          z = 2.1
        </text>
      </g>

      {/* Sigmoid box */}
      <g>
        <rect
          x="482"
          y="96"
          width="116"
          height="86"
          rx="10"
          fill={accent}
          fillOpacity="0.12"
          stroke={accent}
          strokeWidth="1.8"
        />
        <text x="540" y="124" textAnchor="middle" fontSize="13.5" fontWeight="600" fill={ink}>
          σ  sigmoid
        </text>
        <text x="540" y="150" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
          σ(2.1) = 0.891
        </text>
      </g>

      {/* Output prediction box */}
      <g>
        <rect
          x="620"
          y="86"
          width="120"
          height="106"
          rx="10"
          fill={bg}
          stroke={accent}
          strokeWidth="2"
        />
        <text x="680" y="112" textAnchor="middle" fontSize="13" fontFamily={mono} fontWeight="700" fill={ink}>
          p = 0.891
        </text>
        <text x="680" y="134" textAnchor="middle" fontSize="11.5" fill={quiet}>
          → above 0.5
        </text>
        <text x="680" y="156" textAnchor="middle" fontSize="11.5" fill={quiet}>
          → predict:
        </text>
        <text x="680" y="177" textAnchor="middle" fontSize="14" fontWeight="700" fill={ink}>
          passed
        </text>
      </g>
    </svg>
  );
}
