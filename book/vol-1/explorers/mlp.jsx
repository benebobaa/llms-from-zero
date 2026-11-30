// Interactive explorer: a 2-2-1 network (two inputs, two ReLU hidden units, one sigmoid output)
// on the eight XOR-like points of Lab 1.1 / Lab 1.3.
//
// Maths, evaluated exactly as Lab 1.3 does (all numbers per point):
//   z1 = w11*x1 + w21*x2 + b1      h1 = max(0, z1)
//   z2 = w12*x1 + w22*x2 + b2      h2 = max(0, z2)
//   z_out = v1*h1 + v2*h2 + c      p  = sigmoid(z_out)
//   predict class 1  <=>  z_out > 0  <=>  p > 0.5   (same rule as neuron.jsx)
//   loss = mean binary cross-entropy, in the stable form  max(z,0) - z*y + log(1 + e^-|z|)
//
// Geometry (no pixel grid): the two hidden lines w1*x1 + w2*x2 + b = 0 cut the square into up to
// four cells. Inside one cell every ReLU is either "on" (h = z) or "off" (h = 0), so z_out is a
// plain linear function of (x1, x2); clipping each cell with z_out > 0 and z_out <= 0 gives the
// exact predicted regions, and z_out = 0 inside each cell gives the (bent) output boundary.
import { useId, useState } from 'react';

const DOMAIN_MIN = 0;
const DOMAIN_MAX = 10;

// Same padding as neuron.jsx, but the plot area is exactly square (the hidden lines have slope
// +-1 in the input plane and should look it); the viewBox scales cleanly down to 360 px screens.
const VB_W = 400;
const PAD = { top: 20, right: 20, bottom: 48, left: 52 };
const PLOT_W = VB_W - PAD.left - PAD.right;
const PLOT_H = PLOT_W;
const VB_H = PAD.top + PLOT_H + PAD.bottom;

const round2 = (n) => Math.round(n * 100) / 100;
const toSvgX = (x1) => round2(PAD.left + ((x1 - DOMAIN_MIN) / (DOMAIN_MAX - DOMAIN_MIN)) * PLOT_W);
const toSvgY = (x2) => round2(PAD.top + ((DOMAIN_MAX - x2) / (DOMAIN_MAX - DOMAIN_MIN)) * PLOT_H);

const EPS = 1e-9;

// Numerically stable sigmoid(z) = 1 / (1 + e^-z).
function sigmoid(z) {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

// Binary cross-entropy of logit z against label y, stable for large |z|.
const bceWithLogits = (z, y) => Math.max(z, 0) - z * y + Math.log(1 + Math.exp(-Math.abs(z)));

// Clip a convex polygon (array of [x1, x2]) against sign * (w1*x1 + w2*x2 + b) >= 0
// (Sutherland-Hodgman, same routine as neuron.jsx). Handles vertical, horizontal, off-screen and
// all-zero cases without dividing by zero: the denominator fa - fb is only used when the signs differ.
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

// Segment where w1*x1 + w2*x2 + b = 0 crosses [0, 10] x [0, 10], or null when it misses the square.
function boundarySegment(w1, w2, b) {
  if (Math.abs(w1) < EPS && Math.abs(w2) < EPS) return null;
  const hits = [];
  const pushUnique = (pt) => {
    if (pt[0] < DOMAIN_MIN - EPS || pt[0] > DOMAIN_MAX + EPS) return;
    if (pt[1] < DOMAIN_MIN - EPS || pt[1] > DOMAIN_MAX + EPS) return;
    const clamped = [
      Math.min(DOMAIN_MAX, Math.max(DOMAIN_MIN, pt[0])),
      Math.min(DOMAIN_MAX, Math.max(DOMAIN_MIN, pt[1])),
    ];
    if (!hits.some((h) => Math.hypot(h[0] - clamped[0], h[1] - clamped[1]) < 1e-6)) {
      hits.push(clamped);
    }
  };
  if (Math.abs(w2) >= EPS) {
    pushUnique([DOMAIN_MIN, -(w1 * DOMAIN_MIN + b) / w2]);
    pushUnique([DOMAIN_MAX, -(w1 * DOMAIN_MAX + b) / w2]);
  }
  if (Math.abs(w1) >= EPS) {
    pushUnique([-(w2 * DOMAIN_MIN + b) / w1, DOMAIN_MIN]);
    pushUnique([-(w2 * DOMAIN_MAX + b) / w1, DOMAIN_MAX]);
  }
  return hits.length === 2 ? hits : null;
}

// Where the line a1*x1 + a2*x2 + a0 = 0 crosses a convex polygon (the output boundary inside one
// cell), as two [x1, x2] points, or null.
function lineThroughPoly(poly, a1, a2, a0) {
  if (poly.length < 3) return null;
  if (Math.abs(a1) < EPS && Math.abs(a2) < EPS) return null;
  const fn = ([x1, x2]) => a1 * x1 + a2 * x2 + a0;
  const pts = [];
  const add = (p) => {
    if (!pts.some((q) => Math.hypot(q[0] - p[0], q[1] - p[1]) < 1e-6)) pts.push(p);
  };
  for (let i = 0; i < poly.length; i += 1) {
    const a = poly[i];
    const b = poly[(i + 1) % poly.length];
    const fa = fn(a);
    const fb = fn(b);
    if (Math.abs(fa) < EPS) add(a);
    if ((fa > EPS && fb < -EPS) || (fa < -EPS && fb > EPS)) {
      const t = fa / (fa - fb);
      add([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
    }
  }
  if (pts.length < 2) return null;
  let best = [pts[0], pts[1]];
  let bestD = -1;
  for (let i = 0; i < pts.length; i += 1) {
    for (let j = i + 1; j < pts.length; j += 1) {
      const d = Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]);
      if (d > bestD) {
        bestD = d;
        best = [pts[i], pts[j]];
      }
    }
  }
  return bestD > 1e-6 ? best : null;
}

const DOMAIN_BOX = [
  [DOMAIN_MIN, DOMAIN_MIN],
  [DOMAIN_MAX, DOMAIN_MIN],
  [DOMAIN_MAX, DOMAIN_MAX],
  [DOMAIN_MIN, DOMAIN_MAX],
];

const TICKS = [0, 2, 4, 6, 8, 10];

// Number formatting that is identical on the server and in the browser.
const fmt1 = (n) => (Math.abs(n) < 0.05 ? 0 : n).toFixed(1);
function fmtN(n, digits = 2) {
  const v = Math.abs(n) < 0.5 * 10 ** -digits ? 0 : n;
  const s = v.toFixed(digits);
  const trimmed = s.includes('.') ? s.replace(/\.?0+$/, '') : s;
  return trimmed === '-0' || trimmed === '' ? '0' : trimmed;
}
const fmtSigned = (n, digits = 2) => {
  const s = fmtN(n, digits);
  return n > 0 && s !== '0' ? `+${s}` : s;
};
const fmtTerm = (n) => (n < -EPS ? `- ${fmtN(Math.abs(n), 1)}` : `+ ${fmtN(n, 1)}`);

const UNIT_STYLE = {
  h1: { stroke: 'var(--cds-chart-categorical-5)', dash: '9 4' },
  h2: { stroke: 'var(--cds-chart-categorical-3)', dash: '2 4' },
};

const GROUPS = [
  {
    key: 'h1',
    title: 'Hidden unit 1',
    controls: [
      { k: 'w11', label: 'w11 (x1 weight)', min: -6, max: 6 },
      { k: 'w21', label: 'w21 (x2 weight)', min: -6, max: 6 },
      { k: 'b1', label: 'b1 (bias)', min: -15, max: 15 },
    ],
  },
  {
    key: 'h2',
    title: 'Hidden unit 2',
    controls: [
      { k: 'w12', label: 'w12 (x1 weight)', min: -6, max: 6 },
      { k: 'w22', label: 'w22 (x2 weight)', min: -6, max: 6 },
      { k: 'b2', label: 'b2 (bias)', min: -15, max: 15 },
    ],
  },
  {
    key: 'out',
    title: 'Output unit',
    controls: [
      { k: 'v1', label: 'v1 (h1 weight)', min: -6, max: 6 },
      { k: 'v2', label: 'v2 (h2 weight)', min: -6, max: 6 },
      { k: 'c', label: 'c (bias)', min: -15, max: 15 },
    ],
  },
];

const FALLBACK_INITIAL = { w11: -1, w21: 1, b1: -3, w12: 1, w22: -1, b2: -3, v1: -2, v2: -2, c: 3 };

export default function MlpExplorer({
  points = [],
  initial = FALLBACK_INITIAL,
  initialSelected = 0,
}) {
  const idPrefix = useId();
  const startSelected = Math.min(Math.max(0, initialSelected), Math.max(0, points.length - 1));
  const [params, setParams] = useState({ ...initial });
  const [showLine1, setShowLine1] = useState(true);
  const [showLine2, setShowLine2] = useState(true);
  const [selectedIdx, setSelectedIdx] = useState(startSelected);
  const [active, setActive] = useState(null); // 'h1' | 'h2' | 'out' | null: which unit is highlighted

  const { w11, w21, b1, w12, w22, b2, v1, v2, c } = params;

  // Forward pass for every point.
  const evaluated = points.map((pt) => {
    const z1 = w11 * pt.x1 + w21 * pt.x2 + b1;
    const h1 = Math.max(0, z1);
    const z2 = w12 * pt.x1 + w22 * pt.x2 + b2;
    const h2 = Math.max(0, z2);
    const zOut = v1 * h1 + v2 * h2 + c;
    const p = sigmoid(zOut);
    const pred = zOut > 0 ? 1 : 0;
    return { ...pt, z1, h1, z2, h2, zOut, p, pred, ok: pred === pt.label };
  });
  const total = evaluated.length;
  const correct = evaluated.filter((e) => e.ok).length;
  const loss = total ? evaluated.reduce((sum, e) => sum + bceWithLogits(e.zOut, e.label), 0) / total : 0;
  const selected = evaluated[selectedIdx] || null;

  // Exact output regions: four cells by the signs of z1 and z2, then z_out >= 0 inside each cell.
  const classOne = [];
  const classZero = [];
  const outSegments = [];
  [1, -1].forEach((s1) => {
    [1, -1].forEach((s2) => {
      const cell = clipHalfPlane(clipHalfPlane(DOMAIN_BOX, w11, w21, b1, s1), w12, w22, b2, s2);
      if (cell.length < 3) return;
      // z_out inside the cell: a1*x1 + a2*x2 + a0 (a unit that is off contributes nothing)
      const on1 = s1 > 0 ? 1 : 0;
      const on2 = s2 > 0 ? 1 : 0;
      const a1 = v1 * w11 * on1 + v2 * w12 * on2;
      const a2 = v1 * w21 * on1 + v2 * w22 * on2;
      const a0 = v1 * b1 * on1 + v2 * b2 * on2 + c;
      if (Math.abs(a1) < EPS && Math.abs(a2) < EPS) {
        // flat output in this cell: the whole cell is one class (z_out > 0 means class 1)
        (a0 > EPS ? classOne : classZero).push(cell);
        return;
      }
      const one = clipHalfPlane(cell, a1, a2, a0, 1);
      const zero = clipHalfPlane(cell, a1, a2, a0, -1);
      if (one.length >= 3) classOne.push(one);
      if (zero.length >= 3) classZero.push(zero);
      const seg = lineThroughPoly(cell, a1, a2, a0);
      if (seg) outSegments.push(seg);
    });
  });

  const polyToPoints = (poly) => poly.map(([x, y]) => `${toSvgX(x).toFixed(1)},${toSvgY(y).toFixed(1)}`).join(' ');

  // Hidden lines, their end labels and the tick pointing toward the side where the unit fires.
  const hiddenLine = (w1, w2, b, key, label, shown) => {
    const seg = boundarySegment(w1, w2, b);
    if (!seg) return { key, label, seg: null, shown };
    const [p0, p1] = seg;
    const a = [toSvgX(p0[0]), toSvgY(p0[1])];
    const e = [toSvgX(p1[0]), toSvgY(p1[1])];
    const mid = [(a[0] + e[0]) / 2, (a[1] + e[1]) / 2];
    // normal of the line in pixel space: gradient (w1, w2) divided by the pixel-per-unit scales
    const sx = PLOT_W / (DOMAIN_MAX - DOMAIN_MIN);
    const sy = PLOT_H / (DOMAIN_MAX - DOMAIN_MIN);
    const nx = w1 / sx;
    const ny = -w2 / sy;
    const nl = Math.hypot(nx, ny) || 1;
    const n = [nx / nl, ny / nl];
    // label at the endpoint nearer the top of the plot (right end for a horizontal line)
    const top = a[1] < e[1] - 0.5 || (Math.abs(a[1] - e[1]) <= 0.5 && a[0] > e[0]) ? a : e;
    const other = top === a ? e : a;
    const dl = Math.hypot(top[0] - other[0], top[1] - other[1]) || 1;
    const along = [(other[0] - top[0]) / dl, (other[1] - top[1]) / dl];
    const lx = Math.min(PAD.left + PLOT_W - 12, Math.max(PAD.left + 12, top[0] + along[0] * 14 - n[0] * 12));
    const ly = Math.min(PAD.top + PLOT_H - 6, Math.max(PAD.top + 12, top[1] + along[1] * 14 - n[1] * 12 + 4));
    return { key, label, seg: [a, e], mid, n, lx, ly, shown };
  };
  const lines = [
    hiddenLine(w11, w21, b1, 'h1', 'h1', showLine1),
    hiddenLine(w12, w22, b2, 'h2', 'h2', showLine2),
  ];

  const setParam = (k, v) => setParams((prev) => ({ ...prev, [k]: v }));
  const reset = () => {
    setParams({ ...initial });
    setShowLine1(true);
    setShowLine2(true);
    setSelectedIdx(startSelected);
    setActive(null);
  };

  const selectId = `${idPrefix}-point`;
  const outStroke = active === 'out' ? 3.8 : 2.4;

  const legendMarker = (kind) => (
    <svg width="12" height="12" viewBox="0 0 12 12" style={{ width: 12, height: 12 }} aria-hidden="true">
      {kind === 'one' && <circle cx="6" cy="6" r="4.2" fill="var(--cds-chart-categorical-1)" />}
      {kind === 'zero' && (
        <rect x="2" y="2" width="8" height="8" fill="var(--cds-bg-primary)" stroke="var(--cds-chart-categorical-1)" strokeWidth="1.6" />
      )}
      {kind === 'tint' && (
        <rect x="1" y="1" width="10" height="10" fill="var(--cds-chart-reference-tint)" stroke="var(--cds-border)" strokeWidth="1" />
      )}
    </svg>
  );

  const groupStyle = {
    border: '1px solid var(--cds-border)',
    borderRadius: 6,
    padding: '0.55rem 0.7rem 0.7rem',
    display: 'flex',
    flexDirection: 'column',
    gap: '0.5rem',
    minWidth: 0,
    background: 'var(--cds-bg-primary)',
  };
  const headStyle = (isActive) => ({
    display: 'flex',
    alignItems: 'center',
    gap: '0.45rem',
    font: 'inherit',
    fontFamily: 'var(--font-mono)',
    fontSize: '0.78rem',
    fontWeight: 700,
    color: 'var(--cds-text-primary)',
    background: isActive ? 'var(--cds-chart-reference-tint)' : 'transparent',
    border: 'none',
    borderBottom: `2px solid ${isActive ? 'var(--cds-chart-categorical-1)' : 'var(--cds-border)'}`,
    padding: '0.15rem 0.1rem',
    textAlign: 'left',
    cursor: 'pointer',
    width: '100%',
  });

  const groupSwatch = (key) => {
    if (key === 'out') {
      return (
        <svg width="26" height="10" viewBox="0 0 26 10" style={{ width: 26, height: 10, flex: 'none' }} aria-hidden="true">
          <line x1="1" y1="5" x2="25" y2="5" stroke="var(--cds-chart-categorical-1)" strokeWidth="2.4" />
        </svg>
      );
    }
    const u = UNIT_STYLE[key];
    return (
      <svg width="26" height="10" viewBox="0 0 26 10" style={{ width: 26, height: 10, flex: 'none' }} aria-hidden="true">
        <line x1="1" y1="5" x2="25" y2="5" stroke={u.stroke} strokeWidth="2.4" strokeDasharray={u.dash} />
      </svg>
    );
  };

  const toggleLabel = (idx) => {
    const l = lines[idx];
    return `Show hidden line ${idx + 1}${l.seg ? '' : ' (off-screen)'}`;
  };

  return (
    <div className="explorer-root">
      <div className="explorer-header">
        <span style={{ display: 'inline-flex', gap: '1rem', flexWrap: 'wrap' }}>
          <span className="explorer-metric" aria-live="polite">
            correct: {correct}/{total}
          </span>
          <span className="explorer-metric">loss {loss.toFixed(4)}</span>
        </span>
        <div className="explorer-legend" aria-label="Plot legend">
          <span className="explorer-legend-item">{legendMarker('one')} class 1 (passed)</span>
          <span className="explorer-legend-item">{legendMarker('zero')} class 0 (failed)</span>
          <span className="explorer-legend-item">{legendMarker('tint')} predicted class 1</span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${VB_W} ${VB_H}`}
        style={{ maxWidth: 520, margin: '0 auto' }}
        role="img"
        aria-label={`Plot of the ${total} XOR-like points with the hidden lines and the output regions of a 2-2-1 network (${correct} of ${total} correct)`}
      >
        {/* Predicted regions: class 0 plain, class 1 tinted */}
        {classZero.map((poly, i) => (
          <polygon key={`z-${i}`} points={polyToPoints(poly)} fill="var(--cds-bg-primary)" />
        ))}
        {classOne.map((poly, i) => (
          <polygon
            key={`o-${i}`}
            points={polyToPoints(poly)}
            fill="var(--cds-chart-reference-tint)"
            stroke="var(--cds-chart-reference-tint)"
            strokeWidth="0.6"
            strokeLinejoin="round"
          />
        ))}

        {TICKS.map((t) => (
          <g key={t}>
            <line x1={toSvgX(t)} y1={PAD.top} x2={toSvgX(t)} y2={PAD.top + PLOT_H} stroke="var(--cds-chart-grid)" strokeWidth="1" />
            <line x1={PAD.left} y1={toSvgY(t)} x2={PAD.left + PLOT_W} y2={toSvgY(t)} stroke="var(--cds-chart-grid)" strokeWidth="1" />
          </g>
        ))}

        {/* Hidden lines (dashed), each with a tick toward the side where its unit fires */}
        {lines.map((l) => {
          if (!l.seg || !l.shown) return null;
          const u = UNIT_STYLE[l.key];
          const thick = active === l.key;
          const tip = [l.mid[0] + l.n[0] * 14, l.mid[1] + l.n[1] * 14];
          return (
            <g key={`line-${l.key}`}>
              <line
                x1={l.seg[0][0]}
                y1={l.seg[0][1]}
                x2={l.seg[1][0]}
                y2={l.seg[1][1]}
                stroke={u.stroke}
                strokeWidth={thick ? 3.6 : 1.9}
                strokeDasharray={u.dash}
              />
              <line x1={l.mid[0]} y1={l.mid[1]} x2={tip[0]} y2={tip[1]} stroke={u.stroke} strokeWidth={thick ? 3 : 1.8} />
              <circle cx={tip[0]} cy={tip[1]} r="2.6" fill={u.stroke} />
              <text
                x={l.lx}
                y={l.ly}
                textAnchor="middle"
                fontSize="11.5"
                fontFamily="var(--font-mono)"
                fontWeight="700"
                fill="var(--cds-text-primary)"
                stroke="var(--cds-bg-primary)"
                strokeWidth="3"
                paintOrder="stroke"
                style={{ pointerEvents: 'none' }}
              >
                {l.label}
              </text>
            </g>
          );
        })}

        {/* Output boundary z_out = 0: bent, one piece per cell */}
        {outSegments.map((seg, i) => (
          <line
            key={`out-${i}`}
            x1={toSvgX(seg[0][0])}
            y1={toSvgY(seg[0][1])}
            x2={toSvgX(seg[1][0])}
            y2={toSvgY(seg[1][1])}
            stroke="var(--cds-chart-categorical-1)"
            strokeWidth={outStroke}
            strokeLinecap="round"
          />
        ))}

        <rect x={PAD.left} y={PAD.top} width={PLOT_W} height={PLOT_H} fill="none" stroke="var(--cds-chart-axis)" strokeWidth="1" />

        {TICKS.map((t) => (
          <g key={`tick-${t}`} fontFamily="var(--font-mono)" fontSize="11" fill="var(--cds-text-secondary)">
            <text x={toSvgX(t)} y={PAD.top + PLOT_H + 17} textAnchor="middle">{t}</text>
            <text x={PAD.left - 10} y={toSvgY(t) + 4} textAnchor="end">{t}</text>
          </g>
        ))}
        <text x={PAD.left + PLOT_W / 2} y={VB_H - 8} textAnchor="middle" fontSize="12" fontFamily="var(--font-mono)" fill="var(--cds-text-primary)">
          x1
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
          x2
        </text>

        {/* Points: filled circle = class 1, hollow square = class 0, ring = misclassified */}
        {evaluated.map((e, idx) => {
          const cx = toSvgX(e.x1);
          const cy = toSvgY(e.x2);
          const isSelected = idx === selectedIdx;
          const label = `Point (${e.x1}, ${e.x2}): actual class ${e.label}, predicted class ${e.pred}, ${e.ok ? 'correct' : 'wrong'}`;
          return (
            <g
              key={`${e.x1}-${e.x2}`}
              role="button"
              tabIndex={0}
              aria-label={label}
              aria-pressed={isSelected}
              onClick={() => setSelectedIdx(idx)}
              onKeyDown={(ev) => {
                if (ev.key === 'Enter' || ev.key === ' ') {
                  ev.preventDefault();
                  setSelectedIdx(idx);
                }
              }}
            >
              <circle cx={cx} cy={cy} r="13" fill="transparent" />
              {!e.ok && (
                <circle
                  cx={cx}
                  cy={cy}
                  r="9.5"
                  fill="none"
                  stroke="var(--cds-chart-status-critical)"
                  strokeWidth="1.5"
                  strokeDasharray="2.5 2.5"
                />
              )}
              {isSelected && (
                <circle cx={cx} cy={cy} r="12.5" fill="none" stroke="var(--cds-chart-categorical-1)" strokeWidth="1.8" />
              )}
              {e.label === 1 ? (
                <circle cx={cx} cy={cy} r="5.2" fill="var(--cds-chart-categorical-1)" stroke="var(--cds-bg-primary)" strokeWidth="1.4" />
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

      {/* Toggles for the two hidden lines */}
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem 1.25rem', fontFamily: 'var(--font-mono)', fontSize: '0.75rem' }}>
        <label style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem', color: 'var(--cds-text-secondary)' }}>
          <input type="checkbox" checked={showLine1} onChange={(e) => setShowLine1(e.target.checked)} />
          {toggleLabel(0)}
        </label>
        <label style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem', color: 'var(--cds-text-secondary)' }}>
          <input type="checkbox" checked={showLine2} onChange={(e) => setShowLine2(e.target.checked)} />
          {toggleLabel(1)}
        </label>
      </div>

      {/* Nine sliders in three labelled groups */}
      <div className="explorer-controls">
        {GROUPS.map((g) => {
          const isActive = active === g.key;
          return (
            <div
              key={g.key}
              role="group"
              aria-label={g.title}
              style={groupStyle}
              onFocus={() => setActive(g.key)}
            >
              <button
                type="button"
                style={headStyle(isActive)}
                aria-pressed={isActive}
                onClick={() => setActive(isActive ? null : g.key)}
              >
                {groupSwatch(g.key)}
                {g.title}
              </button>
              {g.controls.map((ctl) => {
                const id = `${idPrefix}-${ctl.k}`;
                return (
                  <div className="explorer-control" key={ctl.k}>
                    <div className="explorer-control-head">
                      <label htmlFor={id}>{ctl.label}</label>
                      <output htmlFor={id}>{fmt1(params[ctl.k])}</output>
                    </div>
                    <input
                      id={id}
                      type="range"
                      min={ctl.min}
                      max={ctl.max}
                      step={0.1}
                      value={params[ctl.k]}
                      onChange={(e) => setParam(ctl.k, Number(e.target.value))}
                    />
                  </div>
                );
              })}
            </div>
          );
        })}
      </div>

      {/* Single-point inspector: the chapter's trace for the selected point */}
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
                {evaluated.map((e, idx) => (
                  <option key={`${e.x1}-${e.x2}`} value={idx}>
                    ({e.x1}, {e.x2}) · class {e.label}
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
              z1 = ({fmtN(w11, 1)})({fmtN(selected.x1, 1)}) + ({fmtN(w21, 1)})({fmtN(selected.x2, 1)}) {fmtTerm(b1)} = <strong>{fmtSigned(selected.z1)}</strong>
            </div>
            <div>
              h1 = ReLU({fmtN(selected.z1)}) = <strong>{fmtN(selected.h1)}</strong>
            </div>
            <div>
              z2 = ({fmtN(w12, 1)})({fmtN(selected.x1, 1)}) + ({fmtN(w22, 1)})({fmtN(selected.x2, 1)}) {fmtTerm(b2)} = <strong>{fmtSigned(selected.z2)}</strong>
            </div>
            <div>
              h2 = ReLU({fmtN(selected.z2)}) = <strong>{fmtN(selected.h2)}</strong>
            </div>
            <div>
              z_out = ({fmtN(v1, 1)})({fmtN(selected.h1)}) + ({fmtN(v2, 1)})({fmtN(selected.h2)}) {fmtTerm(c)} = <strong>{fmtSigned(selected.zOut)}</strong>
            </div>
            <div>
              p = σ({fmtN(selected.zOut)}) = <strong>{selected.p.toFixed(3)}</strong>
              {' '}→ predict <strong>{selected.pred}</strong>
              {' '}(actual: {selected.label}, {selected.ok ? 'correct' : 'wrong'})
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
