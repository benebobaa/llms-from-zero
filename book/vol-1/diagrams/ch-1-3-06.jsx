export default function Ch1306Activations() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const shade = 'var(--cds-chart-categorical-4)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const Z_MIN = -6;
  const Z_MAX = 6;
  const plotW = 190;
  const plotH = 88;
  const colX = [58, 298, 538];
  const rowY = [94, 246];
  const dotZ = [-4, -2, 0, 2, 4];

  const sigmoid = (z) => 1 / (1 + Math.exp(-z));
  const sigmoidSlope = (z) => sigmoid(z) * (1 - sigmoid(z));
  const tanhSlope = (z) => 1 - Math.tanh(z) ** 2;
  const relu = (z) => Math.max(0, z);
  const reluSlope = (z) => (z > 0 ? 1 : 0);

  // One entry per activation: the curve, its slope, and the y range / ticks of each plot.
  const acts = [
    {
      key: 'sigmoid',
      name: 'sigmoid',
      formula: '1 / (1 + e^−z)',
      range: 'range (0, 1)',
      f: sigmoid,
      d: sigmoidSlope,
      fDom: [-0.08, 1.08],
      fTicks: [0, 0.5, 1],
      dDom: [-0.02, 0.42],
      dTicks: [0, 0.25],
    },
    {
      key: 'tanh',
      name: 'tanh',
      formula: 'tanh z',
      range: 'range (−1, 1)',
      f: Math.tanh,
      d: tanhSlope,
      fDom: [-1.15, 1.15],
      fTicks: [-1, 0, 1],
      dDom: [-0.1, 1.5],
      dTicks: [0, 0.5, 1],
    },
    {
      key: 'relu',
      name: 'ReLU',
      formula: 'max(0, z)',
      range: 'range [0, ∞)',
      f: relu,
      d: reluSlope,
      fDom: [-0.4, 6.4],
      fTicks: [0, 3, 6],
      dDom: [-0.15, 1.4],
      dTicks: [0, 1],
    },
  ];

  const toX = (c, z) => colX[c] + ((z - Z_MIN) / (Z_MAX - Z_MIN)) * plotW;
  const toY = (r, dom, v) => rowY[r] + ((dom[1] - v) / (dom[1] - dom[0])) * plotH;

  const curvePath = (c, r, dom, fn) => {
    const pts = [];
    for (let i = 0; i <= 120; i += 1) {
      const z = Z_MIN + (i * (Z_MAX - Z_MIN)) / 120;
      pts.push(`${i === 0 ? 'M' : 'L'}${toX(c, z).toFixed(1)} ${toY(r, dom, fn(z)).toFixed(1)}`);
    }
    return pts.join(' ');
  };

  const fmt4 = (v) => v.toFixed(4);
  const withCommas = (n) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  const tenLayers = 4 ** 10;
  const tableRows = [-4, -2, 0, 2, 4].map((z) => ({
    z: z > 0 ? `+${z}` : `${z}`.replace('-', '−'),
    s: fmt4(sigmoidSlope(z)),
    t: fmt4(tanhSlope(z)),
    r: z === 0 ? '0 (convention)' : String(reluSlope(z)),
  }));

  const Frame = ({ c, r, dom, ticks, showX }) => (
    <g>
      {ticks.map((t) => (
        <g key={`yt-${t}`}>
          <line
            x1={colX[c]}
            y1={toY(r, dom, t)}
            x2={colX[c] + plotW}
            y2={toY(r, dom, t)}
            stroke={grid}
            strokeWidth="1"
          />
          <text x={colX[c] - 6} y={toY(r, dom, t) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {String(t).replace('-', '−')}
          </text>
        </g>
      ))}
      <line x1={toX(c, 0)} y1={rowY[r]} x2={toX(c, 0)} y2={rowY[r] + plotH} stroke={grid} strokeWidth="1.2" />
      {[-6, -3, 0, 3, 6].map((z) => (
        <text
          key={`xt-${z}`}
          x={toX(c, z)}
          y={rowY[r] + plotH + 16}
          textAnchor="middle"
          fontSize="11.5"
          fontFamily={mono}
          fill={quiet}
        >
          {String(z).replace('-', '−')}
        </text>
      ))}
      <rect x={colX[c]} y={rowY[r]} width={plotW} height={plotH} fill="none" stroke={edge} strokeWidth="1.15" />
      {showX && (
        <text x={colX[c] + plotW / 2} y={rowY[r] + plotH + 32} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
          z
        </text>
      )}
    </g>
  );

  return (
    <svg
      viewBox="0 0 760 612"
      role="img"
      aria-label="Sigmoid, tanh and ReLU with their slopes for z from minus 6 to 6. Sigmoid slope peaks at 0.25 and tanh slope at 1.00, both near zero for absolute z of 4 or more; ReLU slope is 1 for z above 0 and 0 below"
      fontSize="13"
    >
      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Activations and their slopes: where learning signal survives
      </text>

      {/* Row labels */}
      <text x="16" y={rowY[0] + plotH / 2} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink} transform={`rotate(-90 16 ${rowY[0] + plotH / 2})`}>
        f(z)
      </text>
      <text x="16" y={rowY[1] + plotH / 2} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink} transform={`rotate(-90 16 ${rowY[1] + plotH / 2})`}>
        slope f′(z)
      </text>

      {acts.map((a, c) => (
        <g key={a.key}>
          {/* Column heading */}
          <text x={colX[c] + plotW / 2} y="50" textAnchor="middle" fontSize="13.5" fontWeight="600" fill={ink}>
            {a.name}
          </text>
          <text x={colX[c] + plotW / 2} y="66" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
            {a.formula}
          </text>
          <text x={colX[c] + plotW / 2} y="81" textAnchor="middle" fontSize="11.5" fill={quiet}>
            {a.range}
          </text>

          {/* Top: f(z) */}
          <Frame c={c} r={0} dom={a.fDom} ticks={a.fTicks} />
          <path d={curvePath(c, 0, a.fDom, a.f)} fill="none" stroke={accent} strokeWidth="2.3" strokeLinejoin="round" />

          {/* Bottom: f'(z) */}
          {/* shaded regions first, so the curve and dots sit on top */}
          {a.key !== 'relu' && (
            <g>
              <rect x={toX(c, -6)} y={rowY[1]} width={toX(c, -4) - toX(c, -6)} height={plotH} fill={shade} fillOpacity="0.32" />
              <rect x={toX(c, 4)} y={rowY[1]} width={toX(c, 6) - toX(c, 4)} height={plotH} fill={shade} fillOpacity="0.32" />
            </g>
          )}
          {a.key === 'relu' && (
            <rect x={toX(c, -6)} y={rowY[1]} width={toX(c, 0) - toX(c, -6)} height={plotH} fill={shade} fillOpacity="0.32" />
          )}
          <Frame c={c} r={1} dom={a.dDom} ticks={a.dTicks} showX />

          {a.key === 'relu' ? (
            <g>
              <path
                d={`M${toX(c, -6)} ${toY(1, a.dDom, 0)}H${toX(c, 0)}`}
                fill="none"
                stroke={cat2}
                strokeWidth="2.3"
                strokeDasharray="7 3.5"
              />
              <path
                d={`M${toX(c, 0)} ${toY(1, a.dDom, 1)}H${toX(c, 6)}`}
                fill="none"
                stroke={cat2}
                strokeWidth="2.3"
                strokeDasharray="7 3.5"
              />
              <circle cx={toX(c, 0)} cy={toY(1, a.dDom, 1)} r="4" fill={bg} stroke={cat2} strokeWidth="1.8" />
            </g>
          ) : (
            <path
              d={curvePath(c, 1, a.dDom, a.d)}
              fill="none"
              stroke={cat2}
              strokeWidth="2.3"
              strokeDasharray="7 3.5"
              strokeLinejoin="round"
            />
          )}

          {/* five marked z values on the slope plot */}
          {dotZ.map((z) => (
            <circle
              key={`dot-${z}`}
              cx={toX(c, z)}
              cy={toY(1, a.dDom, a.d(z))}
              r="3.6"
              fill={cat2}
              stroke={bg}
              strokeWidth="1.2"
            />
          ))}
        </g>
      ))}

      {/* Sigmoid annotations */}
      <circle cx={toX(0, 0)} cy={toY(1, acts[0].dDom, 0.25)} r="7" fill="none" stroke={accent} strokeWidth="1.5" />
      <text x={toX(0, 0)} y={toY(1, acts[0].dDom, 0.25) - 12} textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
        max slope 0.25
      </text>
      <text x={toX(0, -5.8)} y={toY(1, acts[0].dDom, 0.17)} fontSize="11.5" fill={ink}>
        saturated
      </text>
      <text x={toX(0, 5.8)} y={toY(1, acts[0].dDom, 0.17)} textAnchor="end" fontSize="11.5" fill={ink}>
        saturated
      </text>

      {/* tanh annotations */}
      <circle cx={toX(1, 0)} cy={toY(1, acts[1].dDom, 1)} r="7" fill="none" stroke={accent} strokeWidth="1.5" />
      <text x={toX(1, 0)} y={toY(1, acts[1].dDom, 1) - 12} textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
        max slope 1.00
      </text>
      <text x={toX(1, -5.8)} y={toY(1, acts[1].dDom, 0.45)} fontSize="11.5" fill={ink}>
        saturated
      </text>
      <text x={toX(1, 5.8)} y={toY(1, acts[1].dDom, 0.45)} textAnchor="end" fontSize="11.5" fill={ink}>
        saturated
      </text>

      {/* ReLU annotations */}
      {['dead if every', 'example lands', 'here'].map((t, i) => (
        <text key={t} x={toX(2, -5.7)} y={toY(1, acts[2].dDom, 1.08 - i * 0.2)} fontSize="11.5" fill={ink}>
          {t}
        </text>
      ))}
      {['slope 1 for', 'all z > 0,', '0 for z < 0'].map((t, i) => (
        <text key={t} x={toX(2, 5.8)} y={toY(1, acts[2].dDom, 0.75 - i * 0.2)} textAnchor="end" fontSize="11.5" fontWeight="600" fill={ink}>
          {t}
        </text>
      ))}
      <text x={toX(2, 0.4)} y={toY(1, acts[2].dDom, -0.05)} fontSize="11.5" fill={quiet}>
        0 by convention
      </text>

      {/* Callout under the sigmoid column */}
      <rect x={colX[0]} y="384" width={plotW} height="46" rx="8" fill={surface} stroke={accent} strokeWidth="1.3" />
      <text x={colX[0] + plotW / 2} y="404" textAnchor="middle" fontSize="11.5" fill={ink}>
        10 layers at best slope:
      </text>
      <text x={colX[0] + plotW / 2} y="421" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        0.25^10 = 1 / {withCommas(tenLayers)}
      </text>

      {/* Key for the shaded bands, to the right of the callout */}
      <g fontSize="11.5" fill={quiet}>
        <rect x="298" y="392" width="22" height="14" fill={shade} fillOpacity="0.32" stroke={edge} strokeWidth="1" />
        <text x="328" y="403">shaded: slope almost 0 (saturated) or exactly 0 (dead)</text>
        <line x1="298" y1="420" x2="320" y2="420" stroke={accent} strokeWidth="2.3" />
        <text x="328" y="424">f(z), solid</text>
        <line x1="418" y1="420" x2="440" y2="420" stroke={cat2} strokeWidth="2.3" strokeDasharray="5 3" />
        <text x="448" y="424">f′(z), dashed; dots at z = −4, −2, 0, +2, +4</text>
      </g>

      {/* Table of slopes */}
      <text x="20" y="460" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        SLOPE AT THE FIVE MARKED POINTS
      </text>
      <rect x="20" y="470" width="720" height="130" rx="8" fill={surface} stroke={edge} strokeWidth="1.15" />
      <g fontSize="11.5" fontFamily={mono} fontWeight="600" fill={quiet}>
        <text x="120" y="492" textAnchor="end">z</text>
        <text x="300" y="492" textAnchor="end">σ′(z)</text>
        <text x="460" y="492" textAnchor="end">tanh′(z)</text>
        <text x="670" y="492" textAnchor="end">ReLU′(z)</text>
      </g>
      <line x1="36" y1="499" x2="724" y2="499" stroke={edge} strokeWidth="1" />
      {tableRows.map((row, i) => (
        <g key={row.z} fontSize="12" fontFamily={mono} fill={ink}>
          <text x="120" y={519 + i * 17.5} textAnchor="end" fontWeight="700">{row.z}</text>
          <text x="300" y={519 + i * 17.5} textAnchor="end">{row.s}</text>
          <text x="460" y={519 + i * 17.5} textAnchor="end">{row.t}</text>
          <text x="670" y={519 + i * 17.5} textAnchor="end">{row.r}</text>
        </g>
      ))}
    </svg>
  );
}
