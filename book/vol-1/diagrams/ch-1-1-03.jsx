export default function Ch1103SigmoidCurve() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const refLine = 'var(--cds-chart-reference)';
  const tint = 'var(--cds-chart-reference-tint)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const pad = { top: 52, right: 28, bottom: 58, left: 66 };
  const plotW = 760 - pad.left - pad.right;
  const plotH = 342 - pad.top - pad.bottom;

  const zMin = -8;
  const zMax = 8;
  const toX = (z) => pad.left + ((z - zMin) / (zMax - zMin)) * plotW;
  const toY = (p) => pad.top + (1 - p) * plotH;
  const sigmoid = (z) => 1 / (1 + Math.exp(-z));

  // 81 sample points along z in [-8, 8]
  const pts = Array.from({ length: 81 }, (_, i) => {
    const z = zMin + (i / 80) * (zMax - zMin);
    return [toX(z), toY(sigmoid(z))];
  });
  const curvePath = pts
    .map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)} ${y.toFixed(1)}`)
    .join(' ');

  const xTicks = [-8, -6, -4, -2, 0, 2, 4, 6, 8];
  const yTicks = [0, 0.25, 0.5, 0.75, 1.0];

  const zDemo = 2.1;
  const pDemo = sigmoid(zDemo);

  return (
    <svg
      viewBox="0 0 760 342"
      role="img"
      aria-label="Sigmoid curve sigma of z equals 1 over 1 plus e to the minus z for z from minus 8 to 8, marking z equals 0 at 0.5, z equals 2.1 at 0.891, the 0.5 decision threshold, and the flat tails where the slope is tiny"
      fontSize="13"
    >
      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        The sigmoid curve: σ(z) = 1 / (1 + e⁻ᶻ)
      </text>

      {/* Shaded flat tail regions */}
      <rect
        x={toX(-8)}
        y={pad.top}
        width={toX(-4.5) - toX(-8)}
        height={plotH}
        fill={tint}
      />
      <rect
        x={toX(4.5)}
        y={pad.top}
        width={toX(8) - toX(4.5)}
        height={plotH}
        fill={tint}
      />

      {/* Grid lines */}
      {yTicks.map((t) => (
        <line
          key={`yg-${t}`}
          x1={pad.left}
          y1={toY(t)}
          x2={pad.left + plotW}
          y2={toY(t)}
          stroke={grid}
          strokeWidth="1"
        />
      ))}
      {xTicks.map((t) => (
        <line
          key={`xg-${t}`}
          x1={toX(t)}
          y1={pad.top}
          x2={toX(t)}
          y2={pad.top + plotH}
          stroke={t === 0 ? edge : grid}
          strokeWidth={t === 0 ? 1.1 : 1}
          strokeDasharray={t === 0 ? '3 3' : undefined}
        />
      ))}

      {/* Decision threshold dashed line at 0.5 */}
      <line
        x1={pad.left}
        y1={toY(0.5)}
        x2={pad.left + plotW}
        y2={toY(0.5)}
        stroke={refLine}
        strokeWidth="1.25"
        strokeDasharray="6 4"
      />
      <text
        x={toX(-7.7)}
        y={toY(0.5) - 8}
        fontSize="11.5"
        fontWeight="600"
        fill={ink}
      >
        decision threshold (0.5)
      </text>

      {/* Plot border */}
      <rect
        x={pad.left}
        y={pad.top}
        width={plotW}
        height={plotH}
        fill="none"
        stroke={edge}
        strokeWidth="1.15"
      />

      {/* Sigmoid curve */}
      <path d={curvePath} fill="none" stroke={accent} strokeWidth="2.4" />

      {/* Drop lines for z = 2.1 -> 0.891 */}
      <line
        x1={toX(zDemo)}
        y1={toY(pDemo)}
        x2={toX(zDemo)}
        y2={toY(0)}
        stroke={edge}
        strokeWidth="1"
        strokeDasharray="3 3"
      />
      <line
        x1={pad.left}
        y1={toY(pDemo)}
        x2={toX(zDemo)}
        y2={toY(pDemo)}
        stroke={edge}
        strokeWidth="1"
        strokeDasharray="3 3"
      />

      {/* Marked points: (0, 0.5) and (2.1, 0.891) */}
      <circle
        cx={toX(0)}
        cy={toY(0.5)}
        r="5"
        fill={accent}
        stroke={bg}
        strokeWidth="1.6"
      />
      <rect x={toX(0) + 10} y={toY(0.5) + 6} width="98" height="20" rx="3" fill={bg} fillOpacity="0.9" />
      <text
        x={toX(0) + 14}
        y={toY(0.5) + 20}
        fontSize="12"
        fontFamily={mono}
        fontWeight="600"
        fill={ink}
      >
        z = 0 → 0.5
      </text>

      <circle
        cx={toX(zDemo)}
        cy={toY(pDemo)}
        r="5"
        fill={accent}
        stroke={bg}
        strokeWidth="1.6"
      />
      <rect x={toX(zDemo) - 148} y={toY(pDemo) - 12} width="142" height="22" rx="3" fill={bg} fillOpacity="0.92" />
      <text
        x={toX(zDemo) - 12}
        y={toY(pDemo) + 4}
        textAnchor="end"
        fontSize="12"
        fontFamily={mono}
        fontWeight="600"
        fill={ink}
      >
        z = 2.1 → 0.891
      </text>

      {/* Flat tail annotations */}
      <text x={toX(-6.25)} y={toY(0.24)} textAnchor="middle" fontSize="11.5" fill={quiet}>
        flat: tiny slope
      </text>
      <text x={toX(-6.25)} y={toY(0.24) + 16} textAnchor="middle" fontSize="11.5" fill={quiet}>
        (near 0)
      </text>

      <text x={toX(6.25)} y={toY(0.76)} textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
        flat: tiny slope,
      </text>
      <text x={toX(6.25)} y={toY(0.76) + 16} textAnchor="middle" fontSize="11.5" fill={quiet}>
        a problem for units
      </text>
      <text x={toX(6.25)} y={toY(0.76) + 32} textAnchor="middle" fontSize="11.5" fill={quiet}>
        inside a network (Ch 1.3)
      </text>

      {/* Tick labels */}
      {xTicks.map((t) => (
        <text
          key={`xt-${t}`}
          x={toX(t)}
          y={pad.top + plotH + 18}
          textAnchor="middle"
          fontSize="11.5"
          fontFamily={mono}
          fill={quiet}
        >
          {t < 0 ? `−${Math.abs(t)}` : t}
        </text>
      ))}
      {yTicks.map((t) => (
        <text
          key={`yt-${t}`}
          x={pad.left - 10}
          y={toY(t) + 4}
          textAnchor="end"
          fontSize="11.5"
          fontFamily={mono}
          fill={quiet}
        >
          {t.toFixed(2)}
        </text>
      ))}

      {/* Axis titles */}
      <text
        x={pad.left + plotW / 2}
        y={pad.top + plotH + 44}
        textAnchor="middle"
        fontSize="12.5"
        fontWeight="600"
        fill={ink}
      >
        weighted sum z
      </text>
      <text
        x="18"
        y={pad.top + plotH / 2}
        textAnchor="middle"
        fontSize="12.5"
        fontWeight="600"
        fill={ink}
        transform={`rotate(-90 18 ${pad.top + plotH / 2})`}
      >
        probability σ(z)
      </text>
    </svg>
  );
}
