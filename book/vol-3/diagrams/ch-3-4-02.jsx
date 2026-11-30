// Attention of four heads on the same 80-token story. Reads ch-3-4-02.props.json (data/make-props.py, from
// data/lab-3-4-inside/attention-fixed-story.json and heads.csv): the weights and every score come from there.
// Grey ramp: opacity of the accent colour over white, on a square-root scale of the weight (0 to 1), in 12 steps;
// runs of equal steps in a row are merged into one rectangle.
import { C, halo, Lines } from './kit-3-4.jsx';

export default function Ch3402AttentionFourHeads({ tokens = [], panels = [], nameKey = 0, nameRow = 0, nameWeight = '', windows = 0 }) {
  const { edge, grid, accent, ink, quiet, bg, surface } = C;
  const STEPS = 12;
  const cs = 3.3; // cell size
  const T = tokens.length;
  const M = T * cs;

  const colX = [20, 392];
  const rowTop = [92, 458];
  const left = 38; // room for the y tick labels
  const matTop = 66; // title block + marker band

  const r2 = (v) => Math.round(v * 100) / 100;
  const level = (w) => Math.round(Math.sqrt(Math.max(0, w)) * STEPS);

  // Merge runs of equal level in each row (level 0 stays blank).
  const rects = (matrix) => {
    const out = [];
    matrix.forEach((row, r) => {
      let c = 0;
      while (c < row.length) {
        const lv = level(row[c]);
        let e = c;
        while (e + 1 < row.length && level(row[e + 1]) === lv) e += 1;
        if (lv > 0) out.push({ r, c, n: e - c + 1, lv });
        c = e + 1;
      }
    });
    return out;
  };

  const titleLines = (p) => {
    const text = p.id === 'L1H2' ? `previous-token ${p.prev} | entropy ${p.entropy}`
      : p.id === 'L1H0' ? `name score ${p.name} | previous-token ${p.prev}`
      : p.id === 'L0H2' ? `entropy ${p.entropy}`
      : `previous-token ${p.prev} | natural-text induction score ${p.inductionNatural}`;
    const parts = text.split(' | ');
    return parts.length > 1 && text.length > 46 ? [parts[0] + ' |', parts[1]] : [text];
  };

  const ticks = [];
  for (let t = 0; t < T; t += 10) ticks.push(t);

  const scaleTicks = [0, 0.05, 0.25, 0.5, 1];
  const scaleX0 = 262;
  const scaleW = 168;

  const stripTokens = tokens.slice(0, nameRow + 1);
  const stripX0 = 20;
  const stripW = 720;
  const stripPitch = stripW / stripTokens.length;
  const stripY = 862;

  const label = (t) => (t.startsWith(' ') ? t.slice(1) : t).replace('<|endoftext|>', '<eot>');

  return (
    <svg
      viewBox="0 0 760 936"
      role="img"
      aria-label={`Attention weights of four heads on the same ${T}-token story, one lower-triangular heatmap each, query position down and key position across, darker meaning more weight. L1H2: ${titleLines(panels[0] || { id: '', prev: '', entropy: '' }).join(' ')} shows a bright diagonal one step below the main one. L1H0 puts a bright vertical stripe on key position ${nameKey}, the token Lily; from the full stop at position ${nameRow} it puts ${nameWeight} of its weight on Lily. L0H2 is nearly uniform and pale. L3H1 is diffuse with a few spots. One story only; the lab measures every head on ${windows} windows.`}
      fontSize="13"
    >
      <title>Attention of four heads on the same story</title>

      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Attention of four heads on the same {T}-token story
      </text>

      {/* scale */}
      <text x="20" y="53" fontSize="12" fill={quiet}>
        weight on a key position
      </text>
      <text x={scaleX0 - 8} y="53" fontSize="11.5" textAnchor="end" fill={quiet}>
        none
      </text>
      <g>
        {Array.from({ length: 40 }, (_, i) => {
          const w = (i / 39) ** 2;
          const lv = level(w);
          return (
            <rect key={i} x={scaleX0 + (i * scaleW) / 40} y="43" width={scaleW / 40 + 0.4} height="12" fill={accent} fillOpacity={lv / STEPS} shapeRendering="crispEdges" />
          );
        })}
        <rect x={scaleX0} y="43" width={scaleW} height="12" fill="none" stroke={edge} strokeWidth="1" />
        {scaleTicks.map((w) => (
          <g key={w}>
            <line x1={scaleX0 + Math.sqrt(w) * scaleW} y1="55" x2={scaleX0 + Math.sqrt(w) * scaleW} y2="60" stroke={edge} strokeWidth="1" />
            <text x={scaleX0 + Math.sqrt(w) * scaleW} y="73" textAnchor="middle" fontSize="11.5" fill={quiet}>
              {w}
            </text>
          </g>
        ))}
      </g>
      <text x={scaleX0 + scaleW + 10} y="53" fontSize="11.5" fill={quiet}>
        all (square-root scale)
      </text>
      <rect x="610" y="43" width="12" height="12" fill={surface} stroke={edge} strokeWidth="1" />
      <text x="628" y="53" fontSize="11.5" fill={quiet}>
        future (masked)
      </text>

      {panels.map((p, k) => {
        const x0 = colX[k % 2];
        const y0 = rowTop[Math.floor(k / 2)];
        const mx = x0 + left;
        const my = y0 + matTop;
        const tl = titleLines(p);
        return (
          <g key={p.id}>
            <text x={x0} y={y0 + 14} fontSize="14" fontWeight="700" fill={ink}>
              {p.id}
            </text>
            <Lines x={x0} y={y0 + 31} lines={tl} lh={15} size="12" fill={ink} />

            {/* frame, ticks */}
            <rect x={mx} y={my} width={M} height={M} fill={bg} stroke={edge} strokeWidth="1" />
            {/* blank upper triangle */}
            <polygon points={`${mx},${my} ${mx + M},${my} ${mx + M},${my + M}`} fill={surface} stroke="none" />
            <line x1={mx} y1={my} x2={mx + M} y2={my + M} stroke={edge} strokeWidth="0.6" strokeDasharray="2 2" opacity="0.6" />
            {ticks.map((t) => (
              <g key={t}>
                <line x1={mx + (t + 0.5) * cs} y1={my + M} x2={mx + (t + 0.5) * cs} y2={my + M + 4} stroke={edge} strokeWidth="1" />
                <text x={mx + (t + 0.5) * cs} y={my + M + 16} textAnchor="middle" fontSize="11.5" fill={quiet}>
                  {t}
                </text>
                <line x1={mx - 4} y1={my + (t + 0.5) * cs} x2={mx} y2={my + (t + 0.5) * cs} stroke={edge} strokeWidth="1" />
                <text x={mx - 7} y={my + (t + 0.5) * cs + 4} textAnchor="end" fontSize="11.5" fill={quiet}>
                  {t}
                </text>
              </g>
            ))}

            {/* the weights */}
            <g fill={accent} shapeRendering="crispEdges">
              {rects(p.matrix).map((q, i) => (
                <rect key={i} x={r2(mx + q.c * cs)} y={r2(my + q.r * cs)} width={r2(q.n * cs)} height={r2(cs)} fillOpacity={r2(q.lv / STEPS)} />
              ))}
            </g>

            {k >= 2 && (
              <text x={mx + M / 2} y={my + M + 33} textAnchor="middle" fontSize="12" fill={quiet}>
                key position (the token looked at)
              </text>
            )}

            {/* L1H0: the Lily stripe and the callout */}
            {p.id === 'L1H0' && (
              <g>
                <polygon points={`${mx + (nameKey + 0.5) * cs - 4},${my - 9} ${mx + (nameKey + 0.5) * cs + 4},${my - 9} ${mx + (nameKey + 0.5) * cs},${my - 2}`} fill={accent} />
                <text x={mx + (nameKey + 0.5) * cs} y={my - 13} textAnchor="middle" fontSize="12" fontWeight="700" fill={ink}>
                  {`"${label(tokens[nameKey])}" (key ${nameKey})`}
                </text>
                <line x1={mx + (nameKey + 0.5) * cs} y1={my} x2={mx + (nameKey + 0.5) * cs} y2={my + M} stroke={accent} strokeWidth="0.8" strokeDasharray="1.5 2.5" opacity="0.5" />
                <Lines
                  x={mx + 112}
                  y={my + 44}
                  lines={[`from the full stop at position ${nameRow}:`, `${nameWeight} of the weight on ${label(tokens[nameKey])}`]}
                  size="12"
                  fill={ink}
                  weight="600"
                />
                <path
                  d={`M ${mx + 110} ${my + 40} L ${mx + (nameKey + 0.5) * cs + 5} ${my + (nameRow + 0.5) * cs - 2}`}
                  fill="none"
                  stroke={ink}
                  strokeWidth="1.2"
                  markerEnd="url(#c3402-arrow)"
                />
              </g>
            )}
          </g>
        );
      })}

      <text transform={`translate(${colX[0] - 4} ${rowTop[0] + matTop + M / 2}) rotate(-90)`} textAnchor="middle" fontSize="12" fill={quiet}>
        query position (the token reading)
      </text>
      <text transform={`translate(${colX[0] - 4} ${rowTop[1] + matTop + M / 2}) rotate(-90)`} textAnchor="middle" fontSize="12" fill={quiet}>
        query position (the token reading)
      </text>

      <defs>
        <marker id="c3402-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M0 0L10 5L0 10z" fill={ink} />
        </marker>
      </defs>

      {/* strip: the first words of the story, aligned with key positions 0..nameRow */}
      <text x="20" y={stripY - 8} fontSize="12" fill={quiet}>
        {`the story's first words, key positions 0 to ${nameRow}`}
      </text>
      {stripTokens.map((t, i) => {
        const hot = i === nameKey;
        return (
          <g key={i}>
            <rect x={stripX0 + i * stripPitch} y={stripY} width={stripPitch - 2} height="26" rx="4" fill={hot ? accent : bg} stroke={hot ? accent : edge} strokeWidth="1" />
            <text x={stripX0 + i * stripPitch + (stripPitch - 2) / 2} y={stripY + 17} textAnchor="middle" fontSize="12" fontWeight={hot ? 700 : 400} fill={hot ? bg : ink}>
              {label(t)}
            </text>
            <text x={stripX0 + i * stripPitch + (stripPitch - 2) / 2} y={stripY + 40} textAnchor="middle" fontSize="11.5" fill={quiet}>
              {i}
            </text>
          </g>
        );
      })}

      <text x="20" y="926" fontSize="12" fill={quiet}>
        {`one story; the lab measures every head on ${windows} windows`}
      </text>
    </svg>
  );
}
