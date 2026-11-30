export default function Ch1302HiddenLines() {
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

  const pad = { top: 52, left: 64 };
  const plotW = 380;
  const plotH = 380;
  const toX = (x1) => pad.left + (x1 / 10) * plotW;
  const toY = (x2) => pad.top + ((10 - x2) / 10) * plotH;
  const ticks = [0, 2, 4, 6, 8, 10];
  const unit = plotW / 10;
  const poly = (pts) => pts.map(([x, y]) => `${toX(x).toFixed(1)},${toY(y).toFixed(1)}`).join(' ');

  // The eight XOR_LIKE points: [x1, x2, class]. dx/anchor place the little coordinate label.
  const points = [
    { x1: 2, x2: 2, c: 1, dx: 9, anchor: 'start' },
    { x1: 2, x2: 8, c: 0, dx: 9, anchor: 'start' },
    { x1: 8, x2: 2, c: 0, dx: -9, anchor: 'end' },
    { x1: 8, x2: 8, c: 1, dx: 9, anchor: 'start' },
    { x1: 1, x2: 1, c: 1, dx: 9, anchor: 'start' },
    { x1: 1, x2: 9, c: 0, dx: 9, anchor: 'start' },
    { x1: 9, x2: 1, c: 0, dx: -9, anchor: 'end' },
    { x1: 9, x2: 9, c: 1, dx: -9, anchor: 'end' },
  ];

  // Place text along a 45-degree line: (cx, cy) in data units, `off` is the offset (px)
  // perpendicular to the line inside the rotated frame (negative = up-left side).
  const alongLine = (cx, cy, off, lines, props) => (
    <g transform={`translate(${toX(cx)} ${toY(cy)}) rotate(-45)`}>
      {lines.map((t, i) => (
        <text key={t} x="0" y={off + i * 15} textAnchor="middle" {...props}>
          {t}
        </text>
      ))}
    </g>
  );

  return (
    <svg
      viewBox="0 0 760 488"
      role="img"
      aria-label="Two hidden lines, x2 minus x1 equals 3 and x1 minus x2 equals 3, slice off the two class 0 corners of the XOR-like points and leave the diagonal band between them for class 1"
      fontSize="13"
    >
      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        Two hidden lines carve out the XOR-like corners
      </text>

      <rect x={pad.left} y={pad.top} width={plotW} height={plotH} fill={bg} />

      {/* Half-planes where a hidden unit fires */}
      <polygon points={poly([[0, 3], [0, 10], [7, 10]])} fill={shade} fillOpacity="0.28" />
      <polygon points={poly([[3, 0], [10, 0], [10, 7]])} fill={shade} fillOpacity="0.28" />

      {ticks.map((t) => (
        <g key={`g-${t}`}>
          <line x1={toX(t)} y1={pad.top} x2={toX(t)} y2={pad.top + plotH} stroke={grid} strokeWidth="1" />
          <line x1={pad.left} y1={toY(t)} x2={pad.left + plotW} y2={toY(t)} stroke={grid} strokeWidth="1" />
        </g>
      ))}

      {/* Hidden line 1 (solid) and hidden line 2 (dashed) */}
      <line x1={toX(0)} y1={toY(3)} x2={toX(7)} y2={toY(10)} stroke={accent} strokeWidth="2.4" />
      <line
        x1={toX(3)}
        y1={toY(0)}
        x2={toX(10)}
        y2={toY(7)}
        stroke={cat2}
        strokeWidth="2.4"
        strokeDasharray="8 4"
      />

      {/* Line labels, rotated along each line */}
      {alongLine(3.5, 6.5, -8, ['hidden 1: z1 = −x1 + x2 − 3 = 0'], {
        fontSize: '11.5',
        fontFamily: mono,
        fontWeight: 600,
        fill: ink,
      })}
      {alongLine(6.5, 3.5, 17, ['hidden 2: z2 = x1 − x2 − 3 = 0'], {
        fontSize: '11.5',
        fontFamily: mono,
        fontWeight: 600,
        fill: ink,
      })}

      {/* Region labels */}
      <text x={toX(1.35)} y={toY(6.2)} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        h1 fires
      </text>
      <text x={toX(9.0)} y={toY(3.3)} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        h2 fires
      </text>
      {alongLine(5, 5, -2, ['class 1 region:', 'h1 = h2 = 0, z_out = +3'], {
        fontSize: '11.5',
        fill: ink,
        fontWeight: 600,
      })}
      <text x={toX(4.05)} y={toY(9.45)} textAnchor="middle" fontSize="11.5" fill={quiet}>
        class 0: z_out = −3 or −7
      </text>
      <text x={toX(9.9)} y={toY(0.38)} textAnchor="end" fontSize="11.5" fill={quiet}>
        class 0: z_out = −3 or −7
      </text>

      <rect x={pad.left} y={pad.top} width={plotW} height={plotH} fill="none" stroke={edge} strokeWidth="1.15" />

      {/* Points: filled circle = class 1, open square = class 0 */}
      {points.map((p) => {
        const cx = toX(p.x1);
        const cy = toY(p.x2);
        return (
          <g key={`${p.x1}-${p.x2}`}>
            {p.c === 1 ? (
              <circle cx={cx} cy={cy} r="5.4" fill={accent} stroke={bg} strokeWidth="1.4" />
            ) : (
              <rect x={cx - 4.8} y={cy - 4.8} width="9.6" height="9.6" fill={bg} stroke={accent} strokeWidth="1.8" />
            )}
            <text
              x={cx + p.dx}
              y={cy + 4}
              textAnchor={p.anchor}
              fontSize="11.5"
              fontFamily={mono}
              fill={ink}
              stroke={bg}
              strokeWidth="3"
              paintOrder="stroke"
            >
              ({p.x1}, {p.x2})
            </text>
          </g>
        );
      })}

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
      <text
        x={pad.left + plotW / 2}
        y={pad.top + plotH + 42}
        textAnchor="middle"
        fontSize="12.5"
        fontWeight="600"
        fill={ink}
      >
        x1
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
        x2
      </text>

      {/* Key and the output rule */}
      <g>
        <rect x="470" y="52" width="270" height="170" rx="8" fill={surface} stroke={edge} strokeWidth="1.15" />
        <text x="486" y="76" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={quiet}>
          KEY
        </text>
        <circle cx="494" cy="98" r="5.4" fill={accent} />
        <text x="510" y="102" fontSize="12" fill={ink}>
          class 1
        </text>
        <rect x="489.2" y="117.2" width="9.6" height="9.6" fill={bg} stroke={accent} strokeWidth="1.8" />
        <text x="510" y="126" fontSize="12" fill={ink}>
          class 0
        </text>
        <line x1="486" y1="146" x2="504" y2="146" stroke={accent} strokeWidth="2.4" />
        <text x="510" y="150" fontSize="12" fill={ink}>
          hidden line 1 (solid)
        </text>
        <line x1="486" y1="168" x2="504" y2="168" stroke={cat2} strokeWidth="2.4" strokeDasharray="5 3" />
        <text x="510" y="172" fontSize="12" fill={ink}>
          hidden line 2 (dashed)
        </text>
        <rect x="486" y="184" width="18" height="14" fill={shade} fillOpacity="0.28" stroke={edge} strokeWidth="1" />
        <text x="510" y="196" fontSize="12" fill={ink}>
          that hidden unit fires (z &gt; 0)
        </text>
        <text x="486" y="214" fontSize="11.5" fill={quiet}>
          unshaded: neither fires
        </text>
      </g>

      <g>
        <rect x="470" y="238" width="270" height="108" rx="8" fill={bg} stroke={accent} strokeWidth="1.4" />
        <text x="486" y="262" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={quiet}>
          OUTPUT RULE
        </text>
        <text x="486" y="286" fontSize="12.5" fontFamily={mono} fill={ink}>
          z_out = −2·h1 − 2·h2 + 3
        </text>
        <text x="486" y="310" fontSize="12" fill={ink}>
          both quiet: z_out = +3, class 1
        </text>
        <text x="486" y="330" fontSize="12" fill={ink}>
          corners: one unit fires, class 0
        </text>
      </g>
    </svg>
  );
}
