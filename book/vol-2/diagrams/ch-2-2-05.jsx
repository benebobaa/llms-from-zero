export default function Ch2205CosineWorked() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const cat3 = 'var(--cds-chart-categorical-3)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // Left panel: schematic unit directions. Angles are for drawing only (cat 62, dog 5 degrees from cat,
  // car about 116 degrees from cat); the cosine values are the worked ones from the chapter.
  const ox = 132;
  const oy = 214;
  const R = 100;
  const deg = (a) => (a * Math.PI) / 180;
  const pt = (a, r) => [ox + r * Math.cos(deg(a)), oy - r * Math.sin(deg(a))];
  const aCat = 62;
  const aDog = 57;
  const aCar = 178;
  const tip = { cat: pt(aCat, R), dog: pt(aDog, R), car: pt(aCar, R) };
  const arc = (a1, a2, r) => {
    const [x1, y1] = pt(a1, r);
    const [x2, y2] = pt(a2, r);
    const large = Math.abs(a2 - a1) > 180 ? 1 : 0;
    const sweep = a2 > a1 ? 0 : 1;
    return `M${x1.toFixed(1)} ${y1.toFixed(1)}A${r} ${r} 0 ${large} ${sweep} ${x2.toFixed(1)} ${y2.toFixed(1)}`;
  };

  const rows = [
    {
      y: 52,
      lines: [
        { t: 'cat · dog = 0.5·0.6 + (−1.0)(−0.8) + 2.0·1.8' },
        { t: '          = 0.3 + 0.8 + 3.6 = 4.7' },
        { t: '|cat| = 2.2913    |dog| = 2.0591' },
        { t: 'cos = 4.7 / (2.2913 × 2.0591) = +0.9962', bold: true },
      ],
    },
    {
      y: 166,
      lines: [
        { t: 'cat · car = 0.5(−1.5) + (−1.0)(2.0) + 2.0·0.1' },
        { t: '          = −0.75 − 2.0 + 0.2 = −2.55' },
        { t: '|cat| = 2.2913    |car| = 2.5020' },
        { t: 'cos = −2.55 / (2.2913 × 2.5020) = −0.4448', bold: true },
      ],
    },
  ];

  // scale bar
  const sx = 200;
  const sw = 360;
  const sy = 394;
  const sPos = (v) => sx + sw / 2 + (v * sw) / 2;

  return (
    <svg
      viewBox="0 0 760 438"
      role="img"
      aria-label="Cosine similarity worked on the table: a sketch of the directions cat, dog and car, with cat and dog about 5 degrees apart (cosine plus 0.9962) and car pointing roughly the other way (cosine cat to car minus 0.4448). On the right the arithmetic: cat dot dog is 4.7, length of cat 2.2913 and of dog 2.0591, so cosine 0.9962; cat dot car is minus 2.55, length of car 2.5020, so cosine minus 0.4448. Below: a equals 3, 4 and b equals 6, 8 have dot product 50 but cosine 1.000, and c equals 4, minus 3 has dot product 0 with a, cosine 0; the dot product grows with length, the cosine does not."
      fontSize="13"
    >
      <defs>
        <marker id="cos-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
        <marker id="cos-arrow-grey" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={cat2} />
        </marker>
        <marker id="cos-arrow-light" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={cat3} />
        </marker>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Cosine similarity, worked on the table
      </text>

      {/* ---------- Left: directions ---------- */}
      <text x="20" y="54" fontSize="12.5" fontWeight="600" fill={ink}>directions (schematic)</text>
      <path d={`M${ox - R} ${oy}A${R} ${R} 0 0 1 ${ox + R} ${oy}`} fill="none" stroke={grid} strokeWidth="1.2" strokeDasharray="4 4" />
      <line x1={ox - R - 8} y1={oy} x2={ox + R + 8} y2={oy} stroke={grid} strokeWidth="1" />
      <line x1={ox} y1={oy + 8} x2={ox} y2={oy - R - 8} stroke={grid} strokeWidth="1" />

      <path d={arc(aDog, aCat, 70)} fill="none" stroke={ink} strokeWidth="1.3" />
      <path d={arc(aCat, aCar, 34)} fill="none" stroke={ink} strokeWidth="1.3" strokeDasharray="4 3" />

      <line x1={ox} y1={oy} x2={tip.car[0]} y2={tip.car[1]} stroke={cat3} strokeWidth="2.6" markerEnd="url(#cos-arrow-light)" />
      <line x1={ox} y1={oy} x2={tip.dog[0]} y2={tip.dog[1]} stroke={cat2} strokeWidth="2.6" strokeDasharray="7 3.5" markerEnd="url(#cos-arrow-grey)" />
      <line x1={ox} y1={oy} x2={tip.cat[0]} y2={tip.cat[1]} stroke={accent} strokeWidth="2.8" markerEnd="url(#cos-arrow)" />
      <circle cx={ox} cy={oy} r="3" fill={ink} />

      <text x={tip.cat[0] - 8} y={tip.cat[1] - 8} textAnchor="end" fontSize="13" fontWeight="700" fill={ink}>cat</text>
      <text x={tip.dog[0] + 9} y={tip.dog[1] + 6} fontSize="13" fontWeight="600" fill={cat2}>dog</text>
      <text x={tip.car[0] + 2} y={tip.car[1] + 20} fontSize="13" fontWeight="600" fill={quiet}>car</text>

      <path d={`M${pt(59.5, 70)[0].toFixed(1)} ${pt(59.5, 70)[1].toFixed(1)}L${ox + 82} ${oy - 50}`} fill="none" stroke={ink} strokeWidth="1" />
      <text x={ox + 86} y={oy - 46} fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink} stroke={bg} strokeWidth="3.5" paintOrder="stroke">
        cat–dog +0.9962
      </text>
      <text x={ox - 6} y={oy - 40} textAnchor="end" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink} stroke={bg} strokeWidth="3.5" paintOrder="stroke">
        cat–car −0.4448
      </text>

      {/* ---------- Right: arithmetic ---------- */}
      {rows.map((r) => (
        <g key={r.y}>
          <rect x="340" y={r.y} width="400" height="102" rx="6" fill={surface} stroke={edge} strokeWidth="1.1" />
          <rect x="340" y={r.y} width="5" height="102" fill={accent} />
          {r.lines.map((l, i) => (
            <text
              key={l.t}
              x="356"
              y={r.y + 22 + i * 21}
              fontSize="12"
              fontFamily={mono}
              fontWeight={l.bold ? 700 : 400}
              fill={ink}
              xmlSpace="preserve"
              style={{ whiteSpace: 'pre' }}
            >
              {l.t}
            </text>
          ))}
        </g>
      ))}

      {/* ---------- Footer strip ---------- */}
      <rect x="20" y="288" width="720" height="68" rx="6" fill={bg} stroke={edge} strokeWidth="1.15" />
      <text x="36" y="312" fontSize="12" fontFamily={mono} fill={ink}>
        a = [3, 4], b = [6, 8]:  a · b = 50 but cos = 1.000
      </text>
      <text x="420" y="312" fontSize="12" fontFamily={mono} fill={ink}>
        c = [4, −3]:  a · c = 0, cos = 0
      </text>
      <text x="36" y="338" fontSize="12" fontStyle="italic" fill={ink}>
        the dot product grows with length, the cosine does not
      </text>

      {/* ---------- Scale bar ---------- */}
      <line x1={sx} y1={sy} x2={sx + sw} y2={sy} stroke={edge} strokeWidth="2" />
      {[-1, 0, 1].map((v) => (
        <line key={`tk-${v}`} x1={sPos(v)} y1={sy - 6} x2={sPos(v)} y2={sy + 6} stroke={edge} strokeWidth="1.6" />
      ))}
      <text x={sPos(-1)} y={sy + 24} textAnchor="start" fontSize="11.5" fill={quiet}>−1 opposite</text>
      <text x={sPos(0)} y={sy + 24} textAnchor="middle" fontSize="11.5" fill={quiet}>0 right angle</text>
      <text x={sPos(1)} y={sy + 24} textAnchor="end" fontSize="11.5" fill={quiet}>+1 same direction</text>
      <circle cx={sPos(0.9962)} cy={sy} r="5.2" fill={cat2} stroke={bg} strokeWidth="1.4" />
      <circle cx={sPos(-0.4448)} cy={sy} r="5.2" fill={cat3} stroke={bg} strokeWidth="1.4" />
      <text x={sPos(0.9962)} y={sy - 12} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={ink}>cat–dog</text>
      <text x={sPos(-0.4448)} y={sy - 12} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>cat–car</text>
    </svg>
  );
}
