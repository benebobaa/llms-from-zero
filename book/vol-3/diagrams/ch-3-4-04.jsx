// Loss per position on 64 random tokens written twice. Reads ch-3-4-04.props.json (data/make-props.py, from
// data/lab-3-4-inside/induction-loss-by-position.csv and induction-variants.csv). No measured number is typed here.
import { C, halo, mono, Lines } from './kit-3-4.jsx';

export default function Ch3404RepeatLoss({
  first = [],
  second = [],
  boundary = [],
  firstMean = 0,
  secondMean = 0,
  firstMeanLabel = '',
  secondMeanLabel = '',
  logV = 0,
  logVLabel = '',
  drop = '',
  controlDrop = '',
  stdAbout = 0,
  table = [],
}) {
  const { edge, grid, accent, ink, quiet, bg, surface, cat2, cat3, border } = C;

  const yMin = 9.5;
  const yMax = 14;
  const pxL = 72;
  const pxR = 520;
  const pyT = 82;
  const pyB = 342;
  const xMax = second.length ? second[second.length - 1][0] : 126;
  const X = (p) => pxL + (p / xMax) * (pxR - pxL);
  const Y = (v) => pyB - ((v - yMin) / (yMax - yMin)) * (pyB - pyT);
  const path = (pts) => pts.map(([p, v], i) => `${i ? 'L' : 'M'}${X(p).toFixed(1)} ${Y(v).toFixed(1)}`).join(' ');

  const yTicks = [10, 11, 12, 13, 14];
  const xTicks = [0, 20, 40, 60, 80, 100, 120];
  const bX = boundary.length ? X(boundary[0]) : X(63);

  // table
  const tY = 408;
  const colX = [24, 330, 450, 560];
  const rowH = 20;

  return (
    <svg
      viewBox="0 0 760 582"
      role="img"
      aria-label={`Loss per position for 64 uniformly random tokens written twice in a row. The first copy, positions 0 to 62, averages ${firstMeanLabel} nats; the second copy, positions 64 to 126, averages ${secondMeanLabel}; the drop is ${drop} (control with a fresh second half: ${controlDrop}). The uniform-guess loss log V is ${logVLabel}. The second copy is only a little cheaper. Position 63, which predicts the first token of the repeat, is not counted. The y axis starts at ${yMin}, not 0. Per-position standard deviation is about ${stdAbout}. A table lists first half, second half and drop for the uniform, frequency-weighted and natural-text versions, each with a control.`}
      fontSize="13"
    >
      <title>The second copy is only a little cheaper</title>
      <defs>
        <marker id="c3404-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M0 0L10 5L0 10z" fill={ink} />
        </marker>
      </defs>

      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        The second copy is only a little cheaper
      </text>

      {/* the boundary note */}
      <text x={bX} y="52" textAnchor="middle" fontSize="12" fill={quiet}>
        position {boundary[0]} predicts the first token of the repeat: not counted
      </text>
      <line x1={bX} y1="57" x2={bX} y2={pyT + 14} stroke={quiet} strokeWidth="1.2" markerEnd="url(#c3404-arrow)" />

      {/* grid + axes */}
      {yTicks.map((t) => (
        <g key={t}>
          <line x1={pxL} y1={Y(t)} x2={pxR} y2={Y(t)} stroke={grid} strokeWidth="1" />
          <text x={pxL - 8} y={Y(t) + 4} textAnchor="end" fontSize="11.5" fill={quiet}>
            {t}
          </text>
        </g>
      ))}
      <text x={pxL - 8} y={pyB + 4} textAnchor="end" fontSize="11.5" fill={quiet}>
        {yMin}
      </text>
      {xTicks.map((t) => (
        <g key={t}>
          <line x1={X(t)} y1={pyB} x2={X(t)} y2={pyB + 4} stroke={edge} strokeWidth="1" />
          <text x={X(t)} y={pyB + 17} textAnchor="middle" fontSize="11.5" fill={quiet}>
            {t}
          </text>
        </g>
      ))}
      <line x1={pxL} y1={pyB} x2={pxR} y2={pyB} stroke={edge} strokeWidth="1.2" />
      <line x1={pxL} y1={pyT} x2={pxL} y2={pyB} stroke={edge} strokeWidth="1.2" />
      <text x={(pxL + pxR) / 2} y={pyB + 36} textAnchor="middle" fontSize="12.5" fill={ink}>
        position of the current token
      </text>
      <text transform={`translate(22 ${(pyT + pyB) / 2}) rotate(-90)`} textAnchor="middle" fontSize="12.5" fill={ink}>
        loss (nats)
      </text>
      <text x={pxL + 6} y={pyB - 6} fontSize="11.5" fill={quiet}>
        {`axis starts at ${yMin}, not 0`}
      </text>

      {/* log V */}
      <line x1={pxL} y1={Y(logV)} x2={pxR} y2={Y(logV)} stroke={ink} strokeWidth="1.5" strokeDasharray="7 4" />
      <text x={pxR - 4} y={Y(logV) - 6} textAnchor="end" fontSize="12" fill={ink} style={halo}>
        {`log V = ${logVLabel}: guessing uniformly`}
      </text>

      {/* the boundary gap */}
      <line x1={bX} y1={pyT + 14} x2={bX} y2={pyB} stroke={grid} strokeWidth="4" />

      {/* means */}
      <line x1={X(first[0][0])} y1={Y(firstMean)} x2={pxR} y2={Y(firstMean)} stroke={cat2} strokeWidth="1.2" strokeDasharray="2 3" />
      <line x1={X(second[0][0])} y1={Y(secondMean)} x2={pxR} y2={Y(secondMean)} stroke={accent} strokeWidth="1.2" strokeDasharray="2 3" />

      {/* series */}
      <path d={path(first)} fill="none" stroke={cat3} strokeWidth="1.5" strokeLinejoin="round" />
      <path d={path(second)} fill="none" stroke={accent} strokeWidth="1.7" strokeLinejoin="round" />

      <text x={X(31)} y={Y(13.55)} textAnchor="middle" fontSize="12.5" fontWeight="700" fill={cat2}>
        first copy: 64 random tokens
      </text>
      <text x={X(95)} y={Y(13.55)} textAnchor="middle" fontSize="12.5" fontWeight="700" fill={accent}>
        second copy: the same 64 again
      </text>

      {/* bracket between the two means, in the right margin */}
      {(() => {
        const bx = pxR + 56;
        const y1 = Y(firstMean);
        const y2 = Y(secondMean);
        return (
          <g>
            <text x={pxR + 5} y={y1 + 4} fontSize="11.5" fill={cat2} fontFamily={mono}>
              {firstMeanLabel}
            </text>
            <text x={pxR + 5} y={y2 + 4} fontSize="11.5" fill={ink} fontFamily={mono}>
              {secondMeanLabel}
            </text>
            <path d={`M${bx - 6} ${y1} H${bx} V${y2} H${bx - 6}`} fill="none" stroke={ink} strokeWidth="1.4" />
            <Lines x={bx + 10} y={(y1 + y2) / 2 - 8} lines={[`drop ${drop}`, '(control with a fresh', `second half: ${controlDrop})`]} size="12" fill={ink} weight="600" lh="15" />
          </g>
        );
      })()}

      {/* table */}
      <rect x="20" y={tY - 24} width="720" height={rowH * (table.length + 1) + 12} rx="8" fill={surface} stroke={border} strokeWidth="1" />
      <text x={colX[0]} y={tY - 6} fontSize="12" fontWeight="700" fill={ink}>
        the test, three kinds of token
      </text>
      {['first half', 'second half', 'drop (± se)'].map((h, i) => (
        <text key={h} x={colX[i + 1] + 70} y={tY - 6} textAnchor="end" fontSize="12" fontWeight="700" fill={ink}>
          {h}
        </text>
      ))}
      {table.map((r, i) => {
        const y = tY + 16 + i * rowH;
        const ctl = r.label.endsWith('control');
        return (
          <g key={r.label}>
            {i % 2 === 1 && <rect x="26" y={y - 14} width="708" height={rowH} fill={bg} opacity="0.7" />}
            <text x={colX[0] + (ctl ? 14 : 0)} y={y} fontSize="12" fill={ctl ? quiet : ink} fontStyle={ctl ? 'italic' : undefined} fontWeight={ctl ? 400 : 600}>
              {r.label}
            </text>
            <text x={colX[1] + 70} y={y} textAnchor="end" fontSize="12" fontFamily={mono} fill={ink}>
              {r.first}
            </text>
            <text x={colX[2] + 70} y={y} textAnchor="end" fontSize="12" fontFamily={mono} fill={ink}>
              {r.second}
            </text>
            <text x={colX[3] + 70} y={y} textAnchor="end" fontSize="12" fontFamily={mono} fill={ink}>
              {`${r.drop} ± ${r.se}`}
            </text>
          </g>
        );
      })}

      <text x="20" y="568" fontSize="12" fill={quiet}>
        {`per-position std about ${stdAbout} (not drawn: it would swamp the chart)`}
      </text>
    </svg>
  );
}
