export default function Ch1107StepSize() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';

  // Smooth U-shaped parabola: u in [-1, 1], loss = u^2
  const makePanel = (x0) => {
    const plotX = x0 + 38;
    const plotY = 88;
    const plotW = 282;
    const plotH = 166;
    const toX = (u) => plotX + ((u + 1.05) / 2.1) * plotW;
    const toY = (v) => plotY + (1 - v) * plotH;

    const pts = Array.from({ length: 61 }, (_, i) => {
      const u = -1 + (i / 60) * 2;
      return `${i === 0 ? 'M' : 'L'}${toX(u).toFixed(1)} ${toY(u * u).toFixed(1)}`;
    }).join(' ');

    return { plotX, plotY, plotW, plotH, toX, toY, curve: pts };
  };

  const left = makePanel(20);
  const right = makePanel(394);

  // Left: steady downhill steps into the bottom
  const okSteps = [-0.84, -0.58, -0.37, -0.21, -0.1, -0.02];
  // Right: overshooting and climbing wall to wall
  const bigSteps = [-0.36, 0.5, -0.68, 0.88];

  const drawSteps = (panel, us, markerId, curveUp) =>
    us.slice(0, -1).map((u1, i) => {
      const u2 = us[i + 1];
      const x1 = panel.toX(u1);
      const y1 = panel.toY(u1 * u1);
      const x2 = panel.toX(u2);
      const y2 = panel.toY(u2 * u2);
      const dx = x2 - x1;
      const dy = y2 - y1;
      const len = Math.hypot(dx, dy) || 1;
      // Shorten endpoint slightly so the arrowhead touches the dot edge cleanly
      const tx = x2 - (dx / len) * 6.5;
      const ty = y2 - (dy / len) * 6.5;
      const mx = (x1 + tx) / 2;
      const my = (y1 + ty) / 2 - (curveUp ? 14 : 6);
      return (
        <path
          key={`${u1}-${u2}`}
          d={`M${x1.toFixed(1)} ${y1.toFixed(1)} Q${mx.toFixed(1)} ${my.toFixed(1)} ${tx.toFixed(1)} ${ty.toFixed(1)}`}
          fill="none"
          stroke={accent}
          strokeWidth="1.5"
          markerEnd={`url(#${markerId})`}
        />
      );
    });

  return (
    <svg
      viewBox="0 0 760 318"
      role="img"
      aria-label="Illustration of step size on a U-shaped loss valley: left panel shows an OK learning rate stepping smoothly to the bottom, right panel shows a too-big learning rate bouncing across walls and climbing"
      fontSize="13"
    >
      <defs>
        <marker
          id="step-arrow"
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
        Step size: moving along a loss valley
      </text>
      <text x="740" y="30" textAnchor="end" fontSize="11.5" fill={quiet}>
        illustration
      </text>

      {/* Left panel: learning rate OK */}
      <g>
        <rect x="20" y="48" width="346" height="252" rx="10" fill={surface} stroke={edge} strokeWidth="1.2" />
        <text x="193" y="72" textAnchor="middle" fontSize="13.5" fontWeight="600" fill={ink}>
          learning rate OK
        </text>

        {/* Mini axes */}
        <line
          x1={left.plotX}
          y1={left.plotY}
          x2={left.plotX}
          y2={left.plotY + left.plotH + 10}
          stroke={edge}
          strokeWidth="1.15"
        />
        <line
          x1={left.plotX}
          y1={left.plotY + left.plotH + 10}
          x2={left.plotX + left.plotW}
          y2={left.plotY + left.plotH + 10}
          stroke={edge}
          strokeWidth="1.15"
        />
        <text
          x={left.plotX - 12}
          y={left.plotY + left.plotH / 2}
          textAnchor="middle"
          fontSize="11.5"
          fill={quiet}
          transform={`rotate(-90 ${left.plotX - 12} ${left.plotY + left.plotH / 2})`}
        >
          loss
        </text>
        <text
          x={left.plotX + left.plotW / 2}
          y={left.plotY + left.plotH + 28}
          textAnchor="middle"
          fontSize="11.5"
          fill={quiet}
        >
          weight w
        </text>

        {/* Valley curve */}
        <path d={left.curve} fill="none" stroke={cat2} strokeWidth="2.2" />

        {/* Steps and dots */}
        {drawSteps(left, okSteps, 'step-arrow', false)}
        {okSteps.map((u, idx) => (
          <circle
            key={`ok-${u}`}
            cx={left.toX(u)}
            cy={left.toY(u * u)}
            r={idx === okSteps.length - 1 ? 4.8 : 3.8}
            fill={idx === okSteps.length - 1 ? accent : bg}
            stroke={accent}
            strokeWidth="1.75"
          />
        ))}

        <text
          x={left.toX(0.42)}
          y={left.toY(0.14)}
          textAnchor="middle"
          fontSize="11.5"
          fill={quiet}
        >
          reaches the bottom
        </text>
      </g>

      {/* Right panel: learning rate too big */}
      <g>
        <rect x="394" y="48" width="346" height="252" rx="10" fill={surface} stroke={edge} strokeWidth="1.2" />
        <text x="567" y="72" textAnchor="middle" fontSize="13.5" fontWeight="600" fill={ink}>
          learning rate too big
        </text>

        {/* Mini axes */}
        <line
          x1={right.plotX}
          y1={right.plotY}
          x2={right.plotX}
          y2={right.plotY + right.plotH + 10}
          stroke={edge}
          strokeWidth="1.15"
        />
        <line
          x1={right.plotX}
          y1={right.plotY + right.plotH + 10}
          x2={right.plotX + right.plotW}
          y2={right.plotY + right.plotH + 10}
          stroke={edge}
          strokeWidth="1.15"
        />
        <text
          x={right.plotX - 12}
          y={right.plotY + right.plotH / 2}
          textAnchor="middle"
          fontSize="11.5"
          fill={quiet}
          transform={`rotate(-90 ${right.plotX - 12} ${right.plotY + right.plotH / 2})`}
        >
          loss
        </text>
        <text
          x={right.plotX + right.plotW / 2}
          y={right.plotY + right.plotH + 28}
          textAnchor="middle"
          fontSize="11.5"
          fill={quiet}
        >
          weight w
        </text>

        {/* Valley curve */}
        <path d={right.curve} fill="none" stroke={cat2} strokeWidth="2.2" />

        {/* Bouncing steps and dots */}
        {drawSteps(right, bigSteps, 'step-arrow', true)}
        {bigSteps.map((u, idx) => (
          <circle
            key={`big-${u}`}
            cx={right.toX(u)}
            cy={right.toY(u * u)}
            r={idx === bigSteps.length - 1 ? 4.8 : 3.8}
            fill={idx === 0 ? bg : accent}
            stroke={accent}
            strokeWidth="1.75"
          />
        ))}

        <text
          x={right.toX(0)}
          y={right.toY(0.95)}
          textAnchor="middle"
          fontSize="11.5"
          fontWeight="600"
          fill={ink}
        >
          bounces and climbs
        </text>
      </g>
    </svg>
  );
}
