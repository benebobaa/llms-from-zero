export default function Ch1203ChainRule() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const cx = [120, 380, 640];
  const w = 124;

  return (
    <svg
      viewBox="0 0 760 350"
      role="img"
      aria-label="The chain rule with u equals 2x plus 1 and y equals u squared at x equals 3: forward values x 3, u 7, y 49; backward, dy by dy is 1, dy by du is 2u equals 14, and dy by dx is 2 times 14 equals 28, the product of the local slopes"
      fontSize="13"
    >
      <defs>
        <marker
          id="chain-arrow"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6.5"
          markerHeight="6.5"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
        <marker
          id="chain-arrow-quiet"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6.5"
          markerHeight="6.5"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
      </defs>

      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        The chain rule: multiply the local slopes, walking backward
      </text>

      {/* Row labels */}
      <text x="58" y="60" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        FORWARD: VALUES
      </text>
      <text x="58" y="178" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        BACKWARD: GRADIENTS
      </text>

      {/* Forward arrows */}
      <g fill="none" stroke={edge} strokeWidth="1.5">
        <path d="M182 100H318" markerEnd="url(#chain-arrow-quiet)" />
        <path d="M442 100H578" markerEnd="url(#chain-arrow-quiet)" />
      </g>
      <text x="250" y="90" textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="600" fill={ink}>
        u = 2x + 1
      </text>
      <text x="510" y="90" textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="600" fill={ink}>
        y = u²
      </text>

      {/* Forward nodes */}
      {[
        { x: cx[0], t: 'x = 3', s: 'input' },
        { x: cx[1], t: 'u = 7', s: '2(3) + 1' },
        { x: cx[2], t: 'y = 49', s: '7²' },
      ].map((n) => (
        <g key={n.t}>
          <rect x={n.x - w / 2} y="72" width={w} height="56" rx="8" fill={surface} stroke={edge} strokeWidth="1.25" />
          <text x={n.x} y="97" textAnchor="middle" fontSize="13.5" fontFamily={mono} fontWeight="700" fill={ink}>
            {n.t}
          </text>
          <text x={n.x} y="115" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {n.s}
          </text>
        </g>
      ))}

      {/* Backward arrows (right to left) */}
      <g fill="none" stroke={accent} strokeWidth="1.8">
        <path d="M570 232H452" markerEnd="url(#chain-arrow)" />
        <path d="M310 232H192" markerEnd="url(#chain-arrow)" />
      </g>
      <text x="510" y="222" textAnchor="middle" fontSize="13" fontFamily={mono} fontWeight="700" fill={ink}>
        × 14
      </text>
      <text x="510" y="252" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        dy/du = 2u
      </text>
      <text x="250" y="222" textAnchor="middle" fontSize="13" fontFamily={mono} fontWeight="700" fill={ink}>
        × 2
      </text>
      <text x="250" y="252" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        du/dx = 2
      </text>

      {/* Gradient nodes */}
      {[
        { x: cx[2], t: 'dy/dy = 1', s: 'the start', strong: false },
        { x: cx[1], t: 'dy/du = 14', s: '14 × 1', strong: false },
        { x: cx[0], t: 'dy/dx = 28', s: '2 × 14', strong: true },
      ].map((n) => (
        <g key={n.t}>
          <rect
            x={n.x - w / 2 - 6}
            y="190"
            width={w + 12}
            height="56"
            rx="8"
            fill={n.strong ? accent : bg}
            fillOpacity={n.strong ? 0.1 : 1}
            stroke={n.strong ? accent : edge}
            strokeWidth={n.strong ? 2 : 1.25}
          />
          <text x={n.x} y="215" textAnchor="middle" fontSize="13.5" fontFamily={mono} fontWeight="700" fill={ink}>
            {n.t}
          </text>
          <text x={n.x} y="234" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {n.s}
          </text>
        </g>
      ))}

      {/* Footer */}
      <text x="20" y="290" fontSize="12" fill={ink}>
        Check: y = (2x + 1)² = 4x² + 4x + 1, so dy/dx = 8x + 4 = 28 at x = 3.
      </text>
      <text x="20" y="312" fontSize="12" fill={quiet}>
        Each node needs only the gradient arriving from its right and its own local slope.
      </text>
      <text x="20" y="334" fontSize="12" fontFamily={mono} fill={quiet}>
        Longer path: dL/dx = dL/dc · dc/db · db/da · da/dx
      </text>
    </svg>
  );
}
