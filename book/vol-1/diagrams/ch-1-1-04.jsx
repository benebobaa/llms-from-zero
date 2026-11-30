export default function Ch1104DecisionBoundary({
  students = [],
  weights = { w1: 1, w2: 1, b: -10 },
}) {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const tint = 'var(--cds-chart-reference-tint)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const pad = { top: 52, right: 224, bottom: 56, left: 68 };
  const plotW = 760 - pad.left - pad.right;
  const plotH = 400 - pad.top - pad.bottom;

  const dMin = 0;
  const dMax = 10;
  const toX = (x1) => pad.left + ((x1 - dMin) / (dMax - dMin)) * plotW;
  const toY = (x2) => pad.top + ((dMax - x2) / (dMax - dMin)) * plotH;

  const { w1, w2, b } = weights;

  // Clip [0, 10] x [0, 10] to the half-plane w1*x1 + w2*x2 + b >= 0
  function clipPassPoly() {
    const poly = [
      [dMin, dMin],
      [dMax, dMin],
      [dMax, dMax],
      [dMin, dMax],
    ];
    const fn = ([x1, x2]) => w1 * x1 + w2 * x2 + b;
    const out = [];
    for (let i = 0; i < poly.length; i += 1) {
      const a = poly[i];
      const c = poly[(i + 1) % poly.length];
      const fa = fn(a);
      const fc = fn(c);
      if (fa >= 0 && fc >= 0) {
        out.push(c);
      } else if (fa >= 0 && fc < 0) {
        const t = fa / (fa - fc);
        out.push([a[0] + t * (c[0] - a[0]), a[1] + t * (c[1] - a[1])]);
      } else if (fa < 0 && fc >= 0) {
        const t = fa / (fa - fc);
        out.push([a[0] + t * (c[0] - a[0]), a[1] + t * (c[1] - a[1])]);
        out.push(c);
      }
    }
    return out;
  }

  // Intersection of w1*x1 + w2*x2 + b = 0 with [0, 10] x [0, 10]
  function boundaryLine() {
    const eps = 1e-9;
    const hits = [];
    const add = (pt) => {
      if (pt[0] < dMin - eps || pt[0] > dMax + eps) return;
      if (pt[1] < dMin - eps || pt[1] > dMax + eps) return;
      const clamped = [
        Math.min(dMax, Math.max(dMin, pt[0])),
        Math.min(dMax, Math.max(dMin, pt[1])),
      ];
      if (!hits.some((h) => Math.hypot(h[0] - clamped[0], h[1] - clamped[1]) < 1e-6)) {
        hits.push(clamped);
      }
    };
    if (Math.abs(w2) >= eps) {
      add([dMin, -(w1 * dMin + b) / w2]);
      add([dMax, -(w1 * dMax + b) / w2]);
    }
    if (Math.abs(w1) >= eps) {
      add([-(w2 * dMin + b) / w1, dMin]);
      add([-(w2 * dMax + b) / w1, dMax]);
    }
    return hits.length === 2 ? hits : null;
  }

  const passPoly = clipPassPoly();
  const boundary = boundaryLine();
  const ticks = [0, 2, 4, 6, 8, 10];

  const passedCount = students.filter((s) => s.passed === 1).length;
  const failedCount = students.length - passedCount;
  const correctCount = students.filter((s) => {
    const z = w1 * s.x1 + w2 * s.x2 + b;
    return (z >= 0 ? 1 : 0) === s.passed;
  }).length;

  const fmtSigned = (v) => (v < 0 ? `−${Math.abs(v).toFixed(3)}` : v.toFixed(3));

  // Position "boundary: z = 0" along the upper-middle segment of the line
  const labelPt = boundary
    ? [
        boundary[0][0] * 0.45 + boundary[1][0] * 0.55,
        boundary[0][1] * 0.45 + boundary[1][1] * 0.55,
      ]
    : [5, 5];

  return (
    <svg
      viewBox="0 0 760 400"
      role="img"
      aria-label={`Static decision boundary for ${students.length} students plotted by hours studied and hours slept, separating passed circles and failed crosses with ${correctCount} of ${students.length} correct`}
      fontSize="13"
    >
      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        Decision boundary learned after 3000 steps (Lab 1.1)
      </text>

      {/* Background and shaded "predict passed" half-plane */}
      <rect x={pad.left} y={pad.top} width={plotW} height={plotH} fill={bg} />
      {passPoly.length >= 3 && (
        <polygon
          points={passPoly.map(([x, y]) => `${toX(x).toFixed(1)},${toY(y).toFixed(1)}`).join(' ')}
          fill={tint}
        />
      )}

      {/* Grid lines */}
      {ticks.map((t) => (
        <g key={`g-${t}`}>
          <line x1={toX(t)} y1={pad.top} x2={toX(t)} y2={pad.top + plotH} stroke={grid} strokeWidth="1" />
          <line x1={pad.left} y1={toY(t)} x2={pad.left + plotW} y2={toY(t)} stroke={grid} strokeWidth="1" />
        </g>
      ))}

      {/* Region labels in open corners */}
      <text x={toX(7.9)} y={toY(9.2)} textAnchor="middle" fontSize="11.5" fontWeight="600" fill={quiet}>
        predict passed
      </text>
      <text x={toX(1.9)} y={toY(1.1)} textAnchor="middle" fontSize="11.5" fill={quiet}>
        predict failed
      </text>

      {/* Decision boundary line */}
      {boundary && (
        <line
          x1={toX(boundary[0][0])}
          y1={toY(boundary[0][1])}
          x2={toX(boundary[1][0])}
          y2={toY(boundary[1][1])}
          stroke={accent}
          strokeWidth="2.2"
        />
      )}

      {/* Boundary label with crisp halo */}
      <rect
        x={toX(labelPt[0]) - 118}
        y={toY(labelPt[1]) + 4}
        width="112"
        height="20"
        rx="3"
        fill={bg}
        fillOpacity="0.9"
      />
      <text
        x={toX(labelPt[0]) - 12}
        y={toY(labelPt[1]) + 18}
        textAnchor="end"
        fontSize="11.5"
        fontFamily={mono}
        fontWeight="600"
        fill={ink}
      >
        boundary: z = 0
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

      {/* Student markers: filled circle = passed, cross = failed */}
      {students.map((s) => {
        const cx = toX(s.x1);
        const cy = toY(s.x2);
        if (s.passed === 1) {
          return (
            <circle
              key={s.id}
              cx={cx}
              cy={cy}
              r="5"
              fill={accent}
              stroke={bg}
              strokeWidth="1.4"
            />
          );
        }
        return (
          <g key={s.id} stroke={accent} strokeWidth="2" strokeLinecap="round">
            <line x1={cx - 4.3} y1={cy - 4.3} x2={cx + 4.3} y2={cy + 4.3} />
            <line x1={cx + 4.3} y1={cy - 4.3} x2={cx - 4.3} y2={cy + 4.3} />
          </g>
        );
      })}

      {/* Ticks */}
      {ticks.map((t) => (
        <g key={`t-${t}`} fontFamily={mono} fontSize="11.5" fill={quiet}>
          <text x={toX(t)} y={pad.top + plotH + 18} textAnchor="middle">
            {t}
          </text>
          <text x={pad.left - 10} y={toY(t) + 4} textAnchor="end">
            {t}
          </text>
        </g>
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
        hours studied (x1)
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
        hours slept (x2)
      </text>

      {/* Right panel: key + learned weights */}
      <g>
        <rect
          x="556"
          y="52"
          width="184"
          height="118"
          rx="8"
          fill={surface}
          stroke={edge}
          strokeWidth="1.15"
        />
        <text x="572" y="76" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={quiet}>
          STUDENTS ({students.length})
        </text>
        <circle cx="580" cy="99" r="5" fill={accent} />
        <text x="596" y="103" fontSize="12" fill={ink}>
          passed ({passedCount})
        </text>
        <g stroke={accent} strokeWidth="2" strokeLinecap="round">
          <line x1="576" y1="121" x2="584" y2="129" />
          <line x1="584" y1="121" x2="576" y2="129" />
        </g>
        <text x="596" y="129" fontSize="12" fill={ink}>
          failed ({failedCount})
        </text>
        <rect x="574" y="144" width="12" height="12" rx="2" fill={tint} stroke={edge} strokeWidth="1" />
        <text x="596" y="154" fontSize="12" fill={ink}>
          predict passed
        </text>
      </g>

      <g>
        <rect
          x="556"
          y="186"
          width="184"
          height="140"
          rx="8"
          fill={bg}
          stroke={accent}
          strokeWidth="1.4"
        />
        <text x="572" y="210" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={quiet}>
          LEARNED WEIGHTS
        </text>
        <text x="572" y="234" fontSize="12.5" fontFamily={mono} fill={ink}>
          w1 = {fmtSigned(w1)}
        </text>
        <text x="572" y="256" fontSize="12.5" fontFamily={mono} fill={ink}>
          w2 = {fmtSigned(w2)}
        </text>
        <text x="572" y="278" fontSize="12.5" fontFamily={mono} fill={ink}>
          b  = {fmtSigned(b)}
        </text>
        <line x1="572" y1="292" x2="724" y2="292" stroke={grid} strokeWidth="1" />
        <text x="572" y="312" fontSize="12" fontWeight="600" fill={ink}>
          {correctCount}/{students.length} correct
        </text>
      </g>
    </svg>
  );
}
