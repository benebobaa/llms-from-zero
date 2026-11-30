// Linear probe accuracy by layer for two properties. Reads ch-3-4-06.props.json (data/make-props.py, from
// data/lab-3-4-inside/probe-by-layer.csv). No measured number is typed here.
import { C, halo, mono, Marker } from './kit-3-4.jsx';

export default function Ch3406ProbeByLayer({ properties = [] }) {
  const { edge, grid, accent, ink, quiet, bg, cat2, cat3 } = C;

  const yMin = 0.4;
  const yMax = 1.0;
  const pyT = 112;
  const pyB = 340;
  const Y = (v) => pyB - ((v - yMin) / (yMax - yMin)) * (pyB - pyT);
  const yTicks = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

  const panels = [
    { x0: 66, w: 300 },
    { x0: 440, w: 300 },
  ];

  const twoLine = (where) => (where === 'embedding' ? ['embedding'] : ['after', where.replace('after ', '')]);

  const summary = properties
    .map((p) => `${p.property}: ${p.points[0].accLabel} at the embedding to ${p.points[p.points.length - 1].accLabel} after block 4, token only ${p.tokenOnlyLabel}`)
    .join('; ');

  return (
    <svg
      viewBox="0 0 760 436"
      role="img"
      aria-label={`Linear probe accuracy on the embedding and after each of four blocks, for two properties, balanced sets split by story. ${summary}. Probes on shuffled labels stay near 0.5 (chance) at every layer.`}
      fontSize="13"
    >
      <title>Linear probe accuracy by layer, with the shuffled-label control and the token-only baseline</title>

      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        A property becomes easy to read as the layers mix context
      </text>
      <text x="20" y="46" fontSize="12" fill={quiet}>
        balanced sets, split by story; a linear probe on the residual stream
      </text>

      {panels.map((pn, k) => {
        const p = properties[k];
        if (!p) return null;
        const n = p.points.length;
        const X = (i) => pn.x0 + 28 + (i * (pn.w - 56)) / (n - 1);
        const line = (key) => p.points.map((q, i) => `${i ? 'L' : 'M'}${X(i).toFixed(1)} ${Y(q[key]).toFixed(1)}`).join(' ');
        const first = p.points[0];
        const last = p.points[n - 1];
        return (
          <g key={p.property}>
            <text x={pn.x0} y="84" fontSize="14" fontWeight="700" fill={ink}>
              {p.property}
            </text>

            {yTicks.map((t) => (
              <g key={t}>
                <line x1={pn.x0} y1={Y(t)} x2={pn.x0 + pn.w} y2={Y(t)} stroke={grid} strokeWidth="1" />
                {k === 0 && (
                  <text x={pn.x0 - 8} y={Y(t) + 4} textAnchor="end" fontSize="11.5" fill={quiet}>
                    {t.toFixed(1)}
                  </text>
                )}
              </g>
            ))}
            {k === 1 && (
              <g>
                {yTicks.map((t) => (
                  <text key={t} x={pn.x0 - 8} y={Y(t) + 4} textAnchor="end" fontSize="11.5" fill={quiet}>
                    {t.toFixed(1)}
                  </text>
                ))}
              </g>
            )}
            <line x1={pn.x0} y1={pyT} x2={pn.x0} y2={pyB} stroke={edge} strokeWidth="1.2" />
            <line x1={pn.x0} y1={pyB} x2={pn.x0 + pn.w} y2={pyB} stroke={edge} strokeWidth="1.2" />

            {/* chance */}
            <line x1={pn.x0} y1={Y(0.5)} x2={pn.x0 + pn.w} y2={Y(0.5)} stroke={edge} strokeWidth="1.1" />
            <text x={pn.x0 + pn.w - 2} y={Y(0.5) + 15} textAnchor="end" fontSize="11.5" fill={quiet}>
              chance
            </text>

            {/* token only */}
            <line x1={pn.x0} y1={Y(p.tokenOnly)} x2={pn.x0 + pn.w} y2={Y(p.tokenOnly)} stroke={cat2} strokeWidth="1.6" strokeDasharray="1.5 3.5" strokeLinecap="round" />
            <text x={pn.x0 + pn.w - 2} y={Y(p.tokenOnly) + 15} textAnchor="end" fontSize="11.5" fill={cat2} style={halo}>
              {`token only ${p.tokenOnlyLabel}`}
            </text>

            {/* shuffled labels */}
            <path d={line('shuffled')} fill="none" stroke={cat3} strokeWidth="1.6" strokeDasharray="6 3.5" />
            {p.points.map((q, i) => (
              <Marker key={`s${i}`} shape="square" filled={false} cx={X(i)} cy={Y(q.shuffled)} r="3.4" stroke={cat3} sw="1.3" />
            ))}
            <text x={X(2)} y={Y(0.5) - 8} textAnchor="middle" fontSize="11.5" fill={cat2} style={halo}>
              shuffled labels
            </text>

            {/* probe accuracy with error bars */}
            {p.points.map((q, i) => (
              <line key={`e${i}`} x1={X(i)} y1={Y(q.acc - q.std)} x2={X(i)} y2={Y(q.acc + q.std)} stroke={accent} strokeWidth="1.6" />
            ))}
            {p.points.map((q, i) => (
              <g key={`c${i}`}>
                <line x1={X(i) - 3} y1={Y(q.acc - q.std)} x2={X(i) + 3} y2={Y(q.acc - q.std)} stroke={accent} strokeWidth="1.4" />
                <line x1={X(i) - 3} y1={Y(q.acc + q.std)} x2={X(i) + 3} y2={Y(q.acc + q.std)} stroke={accent} strokeWidth="1.4" />
              </g>
            ))}
            <path d={line('acc')} fill="none" stroke={accent} strokeWidth="2.4" strokeLinejoin="round" />
            {p.points.map((q, i) => (
              <Marker key={`m${i}`} shape="circle" filled cx={X(i)} cy={Y(q.acc)} r="4" stroke={accent} sw="1.5" />
            ))}
             <text x={X(0) - 6} y={Y(first.acc) - 12} textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink} fontFamily={mono}>
              {first.accLabel}
            </text>
            <text x={X(n - 1) + 4} y={Y(last.acc) - 12} textAnchor="end" fontSize="12.5" fontWeight="700" fill={ink} fontFamily={mono}>
              {last.accLabel}
            </text>
            <text x={X(2) - 10} y={Y(p.points[2].acc) - 9} textAnchor="end" fontSize="12" fontWeight="700" fill={ink} style={halo}>
              probe
            </text>

            {/* x labels */}
            {p.points.map((q, i) => (
              <g key={`x${i}`}>
                {twoLine(q.where).map((t, j) => (
                  <text key={j} x={X(i)} y={pyB + 17 + j * 14} textAnchor="middle" fontSize="11.5" fill={quiet}>
                    {t}
                  </text>
                ))}
              </g>
            ))}
            {k === 0 && (
              <text transform={`translate(18 ${(pyT + pyB) / 2}) rotate(-90)`} textAnchor="middle" fontSize="12" fill={ink}>
                accuracy on unseen stories
              </text>
            )}
          </g>
        );
      })}

      {/* key */}
      <g>
        <line x1="20" y1="408" x2="48" y2="408" stroke={accent} strokeWidth="2.4" />
        <Marker shape="circle" filled cx="34" cy="408" r="4" stroke={accent} sw="1.5" />
        <text x="56" y="412" fontSize="12" fill={ink}>
          linear probe (mean of {properties[0] ? properties[0].splits : ''} story splits, bars: std)
        </text>
        <line x1="400" y1="408" x2="428" y2="408" stroke={cat3} strokeWidth="1.6" strokeDasharray="6 3.5" />
        <Marker shape="square" filled={false} cx="414" cy="408" r="3.4" stroke={cat3} sw="1.3" />
        <text x="436" y="412" fontSize="12" fill={ink}>
          same probe, shuffled labels
        </text>
        <line x1="620" y1="408" x2="648" y2="408" stroke={cat2} strokeWidth="1.6" strokeDasharray="1.5 3.5" strokeLinecap="round" />
        <text x="656" y="412" fontSize="12" fill={ink}>
          token only
        </text>
      </g>
    </svg>
  );
}
