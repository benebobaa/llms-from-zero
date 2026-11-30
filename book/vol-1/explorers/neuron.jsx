// Interactive explorer: a single neuron with two inputs (x1 = hours studied, x2 = hours slept).
//
// Maths of one logistic neuron:
//   1. Linear combination (pre-activation / logit):
//        z = w1 * x1 + w2 * x2 + b
//   2. Sigmoid activation (predicted probability of passing):
//        sigmoid(z) = 1 / (1 + exp(-z))  in (0, 1)
//   3. Classification rule at threshold 0.5:
//        predict pass (1)  <=>  sigmoid(z) >  0.5  <=>  z >  0
//        predict fail (0)  <=>  sigmoid(z) <= 0.5  <=>  z <= 0
//        (same rule as Lab 1.1's accuracy(): p > 0.5 counts as passed)
//   4. Decision boundary:
//        the straight line w1 * x1 + w2 * x2 + b = 0 separating the two half-planes.
//        - Moving b shifts the line parallel to itself without changing its slope.
//        - Changing (w1, w2) rotates the normal vector (w1, w2) and scales how steep
//          sigmoid(z) rises across the boundary.
import { useId, useState } from 'react';

const DOMAIN_MIN = 0;
const DOMAIN_MAX = 10;

// SVG coordinate system (viewBox-based so the plot scales cleanly down to 360 px screens).
const VB_W = 480;
const VB_H = 340;
const PAD = { top: 20, right: 20, bottom: 48, left: 52 };
const PLOT_W = VB_W - PAD.left - PAD.right;
const PLOT_H = VB_H - PAD.top - PAD.bottom;

const round2 = (n) => Math.round(n * 100) / 100;
const toSvgX = (x1) => round2(PAD.left + ((x1 - DOMAIN_MIN) / (DOMAIN_MAX - DOMAIN_MIN)) * PLOT_W);
const toSvgY = (x2) => round2(PAD.top + ((DOMAIN_MAX - x2) / (DOMAIN_MAX - DOMAIN_MIN)) * PLOT_H);

// Numerically stable sigmoid(z) = 1 / (1 + e^-z).
function sigmoid(z) {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

// Clip a convex polygon (array of [x1, x2]) against the half-plane
//   sign * (w1 * x1 + w2 * x2 + b) >= 0
// using the Sutherland-Hodgman algorithm. Handles vertical (w2 = 0), horizontal (w1 = 0),
// off-screen, and degenerate (w1 = w2 = 0) cases with no division by zero.
function clipHalfPlane(poly, w1, w2, b, sign) {
  const evalFn = ([x1, x2]) => sign * (w1 * x1 + w2 * x2 + b);
  const out = [];
  for (let i = 0; i < poly.length; i += 1) {
    const a = poly[i];
    const bPt = poly[(i + 1) % poly.length];
    const fa = evalFn(a);
    const fb = evalFn(bPt);
    const inA = fa >= 0;
    const inB = fb >= 0;
    if (inA && inB) {
      out.push(bPt);
    } else if (inA && !inB) {
      const t = fa / (fa - fb);
      out.push([a[0] + t * (bPt[0] - a[0]), a[1] + t * (bPt[1] - a[1])]);
    } else if (!inA && inB) {
      const t = fa / (fa - fb);
      out.push([a[0] + t * (bPt[0] - a[0]), a[1] + t * (bPt[1] - a[1])]);
      out.push(bPt);
    }
  }
  return out;
}

// Compute the line segment where w1 * x1 + w2 * x2 + b = 0 intersects [0, 10] x [0, 10].
function boundarySegment(w1, w2, b) {
  const eps = 1e-9;
  if (Math.abs(w1) < eps && Math.abs(w2) < eps) return null;
  const hits = [];
  const pushUnique = (pt) => {
    if (pt[0] < DOMAIN_MIN - eps || pt[0] > DOMAIN_MAX + eps) return;
    if (pt[1] < DOMAIN_MIN - eps || pt[1] > DOMAIN_MAX + eps) return;
    const clamped = [
      Math.min(DOMAIN_MAX, Math.max(DOMAIN_MIN, pt[0])),
      Math.min(DOMAIN_MAX, Math.max(DOMAIN_MIN, pt[1])),
    ];
    if (!hits.some((h) => Math.hypot(h[0] - clamped[0], h[1] - clamped[1]) < 1e-6)) {
      hits.push(clamped);
    }
  };
  if (Math.abs(w2) >= eps) {
    pushUnique([DOMAIN_MIN, -(w1 * DOMAIN_MIN + b) / w2]);
    pushUnique([DOMAIN_MAX, -(w1 * DOMAIN_MAX + b) / w2]);
  }
  if (Math.abs(w1) >= eps) {
    pushUnique([-(w2 * DOMAIN_MIN + b) / w1, DOMAIN_MIN]);
    pushUnique([-(w2 * DOMAIN_MAX + b) / w1, DOMAIN_MAX]);
  }
  return hits.length === 2 ? hits : null;
}

// Area and centroid of a simple polygon (used to place region labels only when they fit).
function polygonMetrics(poly) {
  if (poly.length < 3) return { area: 0, cx: 5, cy: 5 };
  let twiceArea = 0;
  let cx = 0;
  let cy = 0;
  for (let i = 0; i < poly.length; i += 1) {
    const [x0, y0] = poly[i];
    const [x1, y1] = poly[(i + 1) % poly.length];
    const cross = x0 * y1 - x1 * y0;
    twiceArea += cross;
    cx += (x0 + x1) * cross;
    cy += (y0 + y1) * cross;
  }
  if (Math.abs(twiceArea) < 1e-9) return { area: 0, cx: 5, cy: 5 };
  return { area: Math.abs(twiceArea) / 2, cx: cx / (3 * twiceArea), cy: cy / (3 * twiceArea) };
}

const DOMAIN_BOX = [
  [DOMAIN_MIN, DOMAIN_MIN],
  [DOMAIN_MAX, DOMAIN_MIN],
  [DOMAIN_MAX, DOMAIN_MAX],
  [DOMAIN_MIN, DOMAIN_MAX],
];

const TICKS = [0, 2, 4, 6, 8, 10];
const fmt = (n, digits = 1) => (Math.abs(n) < 1e-9 ? 0 : n).toFixed(digits);
const fmtTerm = (n, digits = 1) => (n < -1e-9 ? `- ${Math.abs(n).toFixed(digits)}` : `+ ${Math.abs(n).toFixed(digits)}`);

export default function NeuronExplorer({
  students = [],
  initial = { w1: 1.0, w2: 0.8, b: -9.0 },
  initialSelected = 0,
}) {
  const idPrefix = useId();
  const [w1, setW1] = useState(initial.w1);
  const [w2, setW2] = useState(initial.w2);
  const [b, setB] = useState(initial.b);
  const [selectedIdx, setSelectedIdx] = useState(
    Math.min(Math.max(0, initialSelected), Math.max(0, students.length - 1)),
  );

  // Evaluate every student under the current parameters (w1, w2, b).
  const evaluated = students.map((s) => {
    const z = w1 * s.x1 + w2 * s.x2 + b;
    const prob = sigmoid(z);
    const pred = z > 0 ? 1 : 0;
    return { ...s, z, prob, pred, ok: pred === s.passed };
  });

  const correct = evaluated.filter((s) => s.ok).length;
  const total = evaluated.length;
  const selected = evaluated[selectedIdx] || null;

  // Predicted regions and decision boundary inside [0, 10] x [0, 10].
  const passPoly = clipHalfPlane(DOMAIN_BOX, w1, w2, b, 1);
  const failPoly = clipHalfPlane(DOMAIN_BOX, w1, w2, b, -1);
  const passMetrics = polygonMetrics(passPoly);
  const failMetrics = polygonMetrics(failPoly);
  const boundary = boundarySegment(w1, w2, b);

  const polyToPoints = (poly) => poly.map(([x, y]) => `${toSvgX(x).toFixed(1)},${toSvgY(y).toFixed(1)}`).join(' ');

  const reset = () => {
    setW1(initial.w1);
    setW2(initial.w2);
    setB(initial.b);
    setSelectedIdx(Math.min(Math.max(0, initialSelected), Math.max(0, students.length - 1)));
  };

  const w1Id = `${idPrefix}-w1`;
  const w2Id = `${idPrefix}-w2`;
  const bId = `${idPrefix}-b`;
  const selectId = `${idPrefix}-student`;

  return (
    <div className="explorer-root">
      <div className="explorer-header">
        <span className="explorer-metric" aria-live="polite">
          correct: {correct}/{total}
        </span>
        <div className="explorer-legend" aria-label="Plot legend">
          <span className="explorer-legend-item">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
              <circle cx="6" cy="6" r="4.2" fill="var(--cds-chart-categorical-1)" />
            </svg>
            passed (1)
          </span>
          <span className="explorer-legend-item">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
              <rect x="2" y="2" width="8" height="8" fill="var(--cds-bg-primary)" stroke="var(--cds-chart-categorical-1)" strokeWidth="1.6" />
            </svg>
            failed (0)
          </span>
          <span className="explorer-legend-item">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
              <rect x="1" y="1" width="10" height="10" fill="var(--cds-chart-reference-tint)" stroke="var(--cds-border)" strokeWidth="1" />
            </svg>
            predict pass
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${VB_W} ${VB_H}`}
        role="img"
        aria-label={`Scatter plot of ${total} students by hours studied and hours slept with neuron decision boundary (${correct} of ${total} correct)`}
      >
        {/* Plot background & predicted half-planes */}
        {failPoly.length >= 3 && (
          <polygon points={polyToPoints(failPoly)} fill="var(--cds-bg-primary)" />
        )}
        {passPoly.length >= 3 && (
          <polygon points={polyToPoints(passPoly)} fill="var(--cds-chart-reference-tint)" />
        )}

        {/* Grid lines */}
        {TICKS.map((t) => (
          <g key={t}>
            <line
              x1={toSvgX(t)} y1={PAD.top}
              x2={toSvgX(t)} y2={PAD.top + PLOT_H}
              stroke="var(--cds-chart-grid)" strokeWidth="1"
            />
            <line
              x1={PAD.left} y1={toSvgY(t)}
              x2={PAD.left + PLOT_W} y2={toSvgY(t)}
              stroke="var(--cds-chart-grid)" strokeWidth="1"
            />
          </g>
        ))}

        {/* Region labels (drawn only when the region has enough room) */}
        {passMetrics.area > 12 && (
          <text
            x={toSvgX(passMetrics.cx)}
            y={toSvgY(passMetrics.cy)}
            textAnchor="middle"
            fontSize="11"
            fontFamily="var(--font-mono)"
            fill="var(--cds-text-tertiary)"
            style={{ pointerEvents: 'none' }}
          >
            predict pass (z &gt; 0)
          </text>
        )}
        {failMetrics.area > 12 && (
          <text
            x={toSvgX(failMetrics.cx)}
            y={toSvgY(failMetrics.cy)}
            textAnchor="middle"
            fontSize="11"
            fontFamily="var(--font-mono)"
            fill="var(--cds-text-tertiary)"
            style={{ pointerEvents: 'none' }}
          >
            predict fail (z ≤ 0)
          </text>
        )}

        {/* Decision boundary w1*x1 + w2*x2 + b = 0 */}
        {boundary && (
          <line
            x1={toSvgX(boundary[0][0])}
            y1={toSvgY(boundary[0][1])}
            x2={toSvgX(boundary[1][0])}
            y2={toSvgY(boundary[1][1])}
            stroke="var(--cds-chart-categorical-1)"
            strokeWidth="2.2"
          />
        )}

        {/* Plot border & axes */}
        <rect
          x={PAD.left}
          y={PAD.top}
          width={PLOT_W}
          height={PLOT_H}
          fill="none"
          stroke="var(--cds-chart-axis)"
          strokeWidth="1"
        />

        {TICKS.map((t) => (
          <g key={`tick-${t}`} fontFamily="var(--font-mono)" fontSize="11" fill="var(--cds-text-secondary)">
            <text x={toSvgX(t)} y={PAD.top + PLOT_H + 17} textAnchor="middle">{t}</text>
            <text x={PAD.left - 10} y={toSvgY(t) + 4} textAnchor="end">{t}</text>
          </g>
        ))}

        <text
          x={PAD.left + PLOT_W / 2}
          y={VB_H - 8}
          textAnchor="middle"
          fontSize="12"
          fontFamily="var(--font-mono)"
          fill="var(--cds-text-primary)"
        >
          x1 · hours studied
        </text>
        <text
          x={16}
          y={PAD.top + PLOT_H / 2}
          textAnchor="middle"
          fontSize="12"
          fontFamily="var(--font-mono)"
          fill="var(--cds-text-primary)"
          transform={`rotate(-90 16 ${PAD.top + PLOT_H / 2})`}
        >
          x2 · hours slept
        </text>

        {/* Data points: filled circle = passed, hollow square = failed */}
        {evaluated.map((s, idx) => {
          const cx = toSvgX(s.x1);
          const cy = toSvgY(s.x2);
          const isSelected = idx === selectedIdx;
          const label = `Student ${s.id}: studied ${s.x1}h, slept ${s.x2}h, actual ${s.passed ? 'passed' : 'failed'}, predicted ${s.pred ? 'pass' : 'fail'}`;
          return (
            <g
              key={s.id}
              role="button"
              tabIndex={0}
              aria-label={label}
              aria-pressed={isSelected}
              onClick={() => setSelectedIdx(idx)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  setSelectedIdx(idx);
                }
              }}
            >
              {/* Generous invisible hit area for touch and mouse selection */}
              <circle cx={cx} cy={cy} r="13" fill="transparent" />
              {/* Dashed ring marks a misclassified student */}
              {!s.ok && (
                <circle
                  cx={cx}
                  cy={cy}
                  r="9.5"
                  fill="none"
                  stroke="var(--cds-chart-categorical-2)"
                  strokeWidth="1.3"
                  strokeDasharray="2.5 2.5"
                />
              )}
              {/* Solid outer ring marks the inspected student */}
              {isSelected && (
                <circle
                  cx={cx}
                  cy={cy}
                  r="12"
                  fill="none"
                  stroke="var(--cds-chart-categorical-1)"
                  strokeWidth="1.8"
                />
              )}
              {s.passed ? (
                <circle
                  cx={cx}
                  cy={cy}
                  r="5.2"
                  fill="var(--cds-chart-categorical-1)"
                  stroke="var(--cds-bg-primary)"
                  strokeWidth="1.4"
                />
              ) : (
                <rect
                  x={cx - 4.6}
                  y={cy - 4.6}
                  width="9.2"
                  height="9.2"
                  fill="var(--cds-bg-primary)"
                  stroke="var(--cds-chart-categorical-1)"
                  strokeWidth="1.8"
                />
              )}
            </g>
          );
        })}
      </svg>

      {/* Parameter sliders */}
      <div className="explorer-controls">
        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={w1Id}>w1 (studied weight)</label>
            <output htmlFor={w1Id}>{fmt(w1)}</output>
          </div>
          <input
            id={w1Id}
            type="range"
            min={-3}
            max={3}
            step={0.1}
            value={w1}
            onChange={(e) => setW1(Number(e.target.value))}
          />
        </div>

        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={w2Id}>w2 (slept weight)</label>
            <output htmlFor={w2Id}>{fmt(w2)}</output>
          </div>
          <input
            id={w2Id}
            type="range"
            min={-3}
            max={3}
            step={0.1}
            value={w2}
            onChange={(e) => setW2(Number(e.target.value))}
          />
        </div>

        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={bId}>b (bias)</label>
            <output htmlFor={bId}>{fmt(b)}</output>
          </div>
          <input
            id={bId}
            type="range"
            min={-15}
            max={15}
            step={0.5}
            value={b}
            onChange={(e) => setB(Number(e.target.value))}
          />
        </div>
      </div>

      {/* Single-point inspector */}
      {selected && (
        <div className="explorer-inspector">
          <div className="explorer-inspector-head">
            <label htmlFor={selectId}>
              Inspect point:
              <select
                id={selectId}
                className="explorer-select"
                value={selectedIdx}
                onChange={(e) => setSelectedIdx(Number(e.target.value))}
              >
                {evaluated.map((s, idx) => (
                  <option key={s.id} value={idx}>
                    #{s.id} (x1={fmt(s.x1)}, x2={fmt(s.x2)} · {s.passed ? 'passed' : 'failed'})
                  </option>
                ))}
              </select>
            </label>
            <button type="button" className="explorer-reset" onClick={reset}>
              Reset
            </button>
          </div>

          <div className="explorer-math" aria-live="polite">
            <div>
              z = ({fmt(w1)})({fmt(selected.x1)}) + ({fmt(w2)})({fmt(selected.x2)}) {fmtTerm(b)} = <strong>{fmt(selected.z, 2)}</strong>
            </div>
            <div>
              sigmoid(z) = 1 / (1 + e<sup>−({fmt(selected.z, 2)})</sup>) = <strong>{fmt(selected.prob, 3)}</strong>
              {' '}→ predict <strong>{selected.pred ? 'pass' : 'fail'}</strong>
              {' '}(actual: {selected.passed ? 'passed' : 'failed'}, {selected.ok ? 'correct' : 'wrong'})
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
