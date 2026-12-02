export default function Ch1106LossCurves({ coinFlipLoss = Math.LN2, series = [] }) {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const cat3 = 'var(--cds-chart-categorical-3)';
  const refLine = 'var(--cds-chart-reference)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const pad = { top: 62, right: 92, bottom: 76, left: 68 };
  const plotW = 760 - pad.left - pad.right;
  const plotH = 396 - pad.top - pad.bottom;

  const xMin = 0;
  const xMax = 3000;
  const yMin = 0;
  const yMax = 0.75;

  const toX = (step) => pad.left + ((step - xMin) / (xMax - xMin)) * plotW;
  const toY = (loss) => pad.top + ((yMax - loss) / (yMax - yMin)) * plotH;

  const xTicks = [0, 500, 1000, 1500, 2000, 2500, 3000];
  const yTicks = [0, 0.15, 0.3, 0.45, 0.6, 0.75];

  const styles = {
    'lr-0.05': { stroke: cat2, width: 2.0, dash: '7 3.5', bold: false },
    'lr-0.1':  { stroke: accent, width: 2.4, dash: undefined, bold: true },
    'lr-0.7':  { stroke: cat3, width: 1.0, dash: undefined, bold: false, opacity: 0.45 },
  };

  // Detect any series that rises above yMax so we annotate clipping dynamically from props
  const clipped = series.find((s) => (s.maxLoss || 0) > yMax);
  const clippedLastStep = clipped
    ? clipped.points.reduce((acc, p) => (p.loss > yMax ? p.step : acc), 0)
    : 0;

  return (
    <svg
      viewBox="0 0 760 396"
      role="img"
      aria-label="Measured training loss from step 0 to 3000 for learning rates 0.05, 0.1, and 0.7, with dashed coin-flip reference at log 2"
      fontSize="13"
    >
      <defs>
        <clipPath id="loss-plot-area">
          <rect x={pad.left} y={pad.top} width={plotW} height={plotH} />
        </clipPath>
      </defs>

      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        Loss while learning, measured
      </text>

      {/* Off-chart note for clipped lr 0.7 spikes (derived dynamically from props) */}
      {clipped && (
        <text
          x={pad.left + 8}
          y={pad.top - 10}
          fontSize="11.5"
          fill={quiet}
        >
          ↑ {clipped.label} spikes above {yMax.toFixed(2)} (peak {clipped.maxLoss.toFixed(1)}, through step {clippedLastStep})
        </text>
      )}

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
          stroke={grid}
          strokeWidth="1"
        />
      ))}

      {/* Reference line at log(2) = 0.693 */}
      <line
        x1={pad.left}
        y1={toY(coinFlipLoss)}
        x2={pad.left + plotW}
        y2={toY(coinFlipLoss)}
        stroke={refLine}
        strokeWidth="1.25"
        strokeDasharray="6 4"
      />
      <rect
        x={pad.left + plotW - 180}
        y={toY(coinFlipLoss) + 4}
        width="174"
        height="19"
        rx="3"
        fill={bg}
        fillOpacity="0.92"
      />
      <text
        x={pad.left + plotW - 10}
        y={toY(coinFlipLoss) + 18}
        textAnchor="end"
        fontSize="11.5"
        fill={ink}
      >
        log 2: a coin flip (0.693)
      </text>

      {/* Clipped loss curves */}
      <g clipPath="url(#loss-plot-area)">
        {/* lr 0.7 bounces every step: draw it first and see-through, so the other curves stay visible */}
        {[...series].sort((a, b) => (b.id === 'lr-0.7') - (a.id === 'lr-0.7')).map((s) => {
          const st = styles[s.id] || { stroke: accent, width: 1.8, dash: undefined };
          const d = s.points
            .map((p, i) => `${i === 0 ? 'M' : 'L'}${toX(p.step).toFixed(1)} ${toY(p.loss).toFixed(1)}`)
            .join(' ');
          return (
            <path
              key={s.id}
              d={d}
              fill="none"
              stroke={st.stroke}
              strokeWidth={st.width}
              strokeDasharray={st.dash}
              strokeOpacity={st.opacity}
              strokeLinejoin="round"
            />
          );
        })}
      </g>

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

      {/* End markers and direct labels */}
      {series.map((s) => {
        if (!s.points || !s.points.length) return null;
        const st = styles[s.id] || { stroke: accent, bold: false };
        const last = s.points[s.points.length - 1];
        const xEnd = toX(last.step);
        const yEnd = toY(last.loss);
        return (
          <g key={`lbl-${s.id}`}>
            <circle cx={xEnd} cy={yEnd} r="3.4" fill={st.stroke} stroke={bg} strokeWidth="1.2" />
            <text
              x={xEnd + 10}
              y={yEnd + 4}
              fontSize="12"
              fontFamily={mono}
              fontWeight={st.bold ? '700' : '500'}
              fill={st.bold ? ink : quiet}
            >
              {s.label}
            </text>
          </g>
        );
      })}

      {/* Ticks */}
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
          {t}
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
        y={pad.top + plotH + 42}
        textAnchor="middle"
        fontSize="12.5"
        fontWeight="600"
        fill={ink}
      >
        step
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
        loss
      </text>

      {/* Footnote */}
      <text x="20" y="384" fontSize="11.5" fill={quiet}>
        Lab 1.1, start (0, 0, 0). lr 0.7 is drawn at every step up to 950; the others every step to 50, then every 25th.
      </text>
    </svg>
  );
}
