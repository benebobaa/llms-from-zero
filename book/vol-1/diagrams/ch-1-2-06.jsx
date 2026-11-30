export default function Ch1206StepTime({ series = [], speedups = [], note = '' }) {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const tint = 'var(--cds-chart-reference-tint)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const pad = { top: 58, right: 168, bottom: 84, left: 74 };
  const plotW = 760 - pad.left - pad.right;
  const plotH = 410 - pad.top - pad.bottom;

  // Log-log axes: n from 1 to 1024 (powers of two), time from 0.1 ms to 1000 ms
  const lx0 = 0;
  const lx1 = 10;
  const ly0 = -1;
  const ly1 = 3;
  const toX = (n) => pad.left + ((Math.log2(n) - lx0) / (lx1 - lx0)) * plotW;
  const toY = (ms) => pad.top + ((ly1 - Math.log10(ms)) / (ly1 - ly0)) * plotH;

  const num = series.find((s) => s.id === 'numerical');
  const bp = series.find((s) => s.id === 'backprop');
  if (!num || !bp) return null;

  const xTicks = num.points.map((p) => p.n);
  const yTicks = [0.1, 1, 10, 100, 1000];
  const yLabel = (t) => (t < 1 ? t.toFixed(1) : String(t));

  // Crossover: the interval where numerical stops being faster than backprop
  let cross = null;
  for (let i = 1; i < num.points.length; i += 1) {
    const before = num.points[i - 1].ms - bp.points[i - 1].ms;
    const after = num.points[i].ms - bp.points[i].ms;
    if (before < 0 && after >= 0) {
      cross = { from: num.points[i - 1].n, to: num.points[i].n };
      break;
    }
  }

  const path = (s) =>
    s.points
      .map((p, i) => `${i === 0 ? 'M' : 'L'}${toX(p.n).toFixed(1)} ${toY(p.ms).toFixed(1)}`)
      .join(' ');

  const lastNum = num.points[num.points.length - 1];
  const lastBp = bp.points[bp.points.length - 1];
  const firstSpeed = speedups[0];
  const lastSpeed = speedups[speedups.length - 1];
  const fmtMs = (v) => (v >= 100 ? v.toFixed(0) : v.toFixed(1));
  const xEnd = toX(lastNum.n);
  const xLab = pad.left + plotW + 18;
  const midY = (toY(lastNum.ms) + toY(lastBp.ms)) / 2;

  return (
    <svg
      viewBox="0 0 760 410"
      role="img"
      aria-label="Measured time per training step against number of inputs on log-log axes: numerical gradient grows roughly with n squared, backpropagation roughly with n; backprop is slower at 2 inputs, the lines cross between 32 and 128 inputs, and backprop is 7.51 times faster at 512 inputs"
      fontSize="13"
    >
      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        Time per training step, measured: nudging vs backprop
      </text>

      {/* Crossover band */}
      {cross && (
        <g>
          <rect
            x={toX(cross.from)}
            y={pad.top}
            width={toX(cross.to) - toX(cross.from)}
            height={plotH}
            fill={tint}
          />
          <text x={(toX(cross.from) + toX(cross.to)) / 2} y={pad.top + 20} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
            crossover
          </text>
          <text x={(toX(cross.from) + toX(cross.to)) / 2} y={pad.top + 36} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
            n = {cross.from} … {cross.to}
          </text>
        </g>
      )}

      {/* Grid */}
      {yTicks.map((t) => (
        <line key={`yg-${t}`} x1={pad.left} y1={toY(t)} x2={pad.left + plotW} y2={toY(t)} stroke={grid} strokeWidth="1" />
      ))}
      {xTicks.map((t) => (
        <line key={`xg-${t}`} x1={toX(t)} y1={pad.top} x2={toX(t)} y2={pad.top + plotH} stroke={grid} strokeWidth="1" />
      ))}

      {/* Plot border */}
      <rect x={pad.left} y={pad.top} width={plotW} height={plotH} fill="none" stroke={edge} strokeWidth="1.15" />

      {/* Series */}
      <path d={path(num)} fill="none" stroke={cat2} strokeWidth="2.2" strokeDasharray="7 3.5" strokeLinejoin="round" />
      <path d={path(bp)} fill="none" stroke={accent} strokeWidth="2.6" strokeLinejoin="round" />

      {/* Markers: squares for numerical, circles for backprop */}
      {num.points.map((p) => (
        <rect key={`n-${p.n}`} x={toX(p.n) - 4.5} y={toY(p.ms) - 4.5} width="9" height="9" fill={bg} stroke={cat2} strokeWidth="2" />
      ))}
      {bp.points.map((p) => (
        <circle key={`b-${p.n}`} cx={toX(p.n)} cy={toY(p.ms)} r="4.5" fill={accent} stroke={bg} strokeWidth="1.4" />
      ))}

      {/* Overhead note at the smallest n */}
      {firstSpeed && (
        <g>
          <text x={pad.left + 12} y={toY(300)} fontSize="11.5" fill={quiet}>
            n = {firstSpeed.n}: speed-up {firstSpeed.speedup.toFixed(2)}×
          </text>
          <text x={pad.left + 12} y={toY(300) + 15} fontSize="11.5" fill={quiet}>
            (Python object overhead)
          </text>
        </g>
      )}

      {/* Direct labels at the right end */}
      <g stroke={edge} strokeWidth="1" strokeDasharray="2 3">
        <line x1={xEnd + 7} y1={toY(lastNum.ms)} x2={xLab - 6} y2={toY(lastNum.ms)} />
        <line x1={xEnd + 7} y1={toY(lastBp.ms)} x2={xLab - 6} y2={toY(lastBp.ms)} />
      </g>
      <text x={xLab} y={toY(lastNum.ms) + 4} fontSize="12" fontWeight="600" fill={ink}>
        numerical gradient
      </text>
      <text x={xLab} y={toY(lastNum.ms) + 19} fontSize="11.5" fontFamily={mono} fill={quiet}>
        {fmtMs(lastNum.ms)} ms
      </text>
      <text x={xLab} y={toY(lastBp.ms) + 4} fontSize="12" fontWeight="700" fill={ink}>
        backprop (Value)
      </text>
      <text x={xLab} y={toY(lastBp.ms) + 19} fontSize="11.5" fontFamily={mono} fill={quiet}>
        {fmtMs(lastBp.ms)} ms
      </text>
      {lastSpeed && (
        <g>
          <line x1={xLab - 6} y1={toY(lastNum.ms)} x2={xLab - 6} y2={toY(lastBp.ms)} stroke={edge} strokeWidth="1.3" />
          <text x={xLab} y={midY + 12} fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
            {lastSpeed.speedup.toFixed(2)}× faster
          </text>
        </g>
      )}

      {/* Ticks */}
      {xTicks.map((t) => (
        <text key={`xt-${t}`} x={toX(t)} y={pad.top + plotH + 18} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          {t}
        </text>
      ))}
      {yTicks.map((t) => (
        <text key={`yt-${t}`} x={pad.left - 10} y={toY(t) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
          {yLabel(t)}
        </text>
      ))}

      {/* Axis titles */}
      <text x={pad.left + plotW / 2} y={pad.top + plotH + 42} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
        number of inputs n (log scale)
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
        ms per step (log scale)
      </text>

      {/* Provenance */}
      <text x="20" y="398" fontSize="11.5" fill={quiet}>
        {note}
      </text>
    </svg>
  );
}
