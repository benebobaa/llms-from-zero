export default function Ch2303Float16Overflow() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const critical = 'var(--cds-chart-status-critical)';
  const good = 'var(--cds-chart-status-good)';
  const tint = 'var(--cds-chart-reference-tint)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // Top number line: z from -10 to 100
  const nlLeft = 40;
  const nlRight = 720;
  const nlW = nlRight - nlLeft;
  const nlY = 104;
  const toX = (z) => nlLeft + ((z - -10) / 110) * nlW;
  const ticks = [-10, 0, 20, 40, 60, 80, 100];

  const x0 = toX(0);
  const x16 = toX(11.09);
  const x32 = toX(88.72);

  return (
    <svg
      viewBox="0 0 760 404"
      role="img"
      aria-label="Overflow in float16 on logits [12, 14, 11] versus subtracting the maximum (m = 14). Top number line from minus 10 to 100 shows safe zone z at or below 0 where e^z is in (0, 1], float16 overflow marker at 11.0899 (e^z above 65,504), and float32 and bfloat16 overflow marker at 88.72 (e^z above 3.4 times 10 to the 38). Row 1 shows naive float16 softmax failing: [12, 14, 11] to e^z [inf, inf, 59,872] to sum inf to [NaN, NaN, 0]. Row 2 shows subtracting m = 14: [12, 14, 11] to [-2, 0, -3] to [0.1353, 1.0000, 0.0498] (sum at least 1 guaranteed) divided by 1.1851 gives [0.1142, 0.8438, 0.0420]."
      fontSize="13"
    >
      <defs>
        <marker
          id="c2303-arrow"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
        <marker
          id="c2303-arrow-crit"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={critical} />
        </marker>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Overflow in float16 versus subtracting the maximum (m = 14)
      </text>

      {/* ---------- Top strip: number line of logit z from -10 to 100 ---------- */}
      <text x="20" y="54" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={quiet}>
        WHERE e^z OVERFLOWS (LOGIT z FROM −10 TO 100)
      </text>

      {/* Safe zone z <= 0 */}
      <rect x={nlLeft} y={nlY - 12} width={x0 - nlLeft} height="24" rx="3" fill={tint} stroke={good} strokeWidth="1.4" />
      <text x={(nlLeft + x0) / 2} y={nlY - 18} textAnchor="middle" fontSize="10.5" fontWeight="600" fill={ink}>
        safe: z ≤ 0
      </text>
      <text x={(nlLeft + x0) / 2} y={nlY + 34} textAnchor="middle" fontSize="10" fontFamily={mono} fill={quiet}>
        e^z ∈ (0, 1]
      </text>

      {/* Main number line */}
      <line x1={nlLeft} y1={nlY} x2={nlRight} y2={nlY} stroke={edge} strokeWidth="1.6" />
      {ticks.map((t) => (
        <g key={`t-${t}`}>
          <line x1={toX(t)} y1={nlY - 5} x2={toX(t)} y2={nlY + 5} stroke={edge} strokeWidth="1.2" />
          <text x={toX(t)} y={nlY + 18} textAnchor="middle" fontSize="10.5" fontFamily={mono} fill={quiet}>
            {t < 0 ? `−${-t}` : t}
          </text>
        </g>
      ))}

      {/* Marker: float16 overflow at 11.09 */}
      <line x1={x16} y1={nlY - 24} x2={x16} y2={nlY + 26} stroke={critical} strokeWidth="2.2" />
      <circle cx={x16} cy={nlY} r="4" fill={critical} />
      <text x={x16 + 8} y={nlY - 22} fontSize="11" fontWeight="700" fill={ink}>
        float16 overflows past 11.0899
      </text>
      <text x={x16 + 8} y={nlY - 8} fontSize="10.5" fontFamily={mono} fill={quiet}>
        (e^z &gt; 65,504)
      </text>

      {/* Marker: float32 & bfloat16 overflow at 88.72 */}
      <line x1={x32} y1={nlY - 24} x2={x32} y2={nlY + 26} stroke={critical} strokeWidth="2.2" strokeDasharray="4 2" />
      <circle cx={x32} cy={nlY} r="4" fill={critical} />
      <text x={x32 - 8} y={nlY - 22} textAnchor="end" fontSize="11" fontWeight="700" fill={ink}>
        float32 &amp; bfloat16 overflow past 88.72
      </text>
      <text x={x32 - 8} y={nlY - 8} textAnchor="end" fontSize="10.5" fontFamily={mono} fill={quiet}>
        (e^z &gt; 3.4 × 10³⁸)
      </text>

      {/* ---------- Row 1: Naive float16 softmax ---------- */}
      <g>
        <rect x="20" y="156" width="720" height="86" rx="10" fill={bg} stroke={critical} strokeWidth="2" />
        <text x="34" y="177" fontSize="12" fontWeight="700" fill={ink}>
          ✕ naive softmax([12, 14, 11]) in float16
        </text>

        {/* Boxes */}
        <rect x="34" y="188" width="112" height="40" rx="6" fill={surface} stroke={edge} strokeWidth="1.2" />
        <text x="90" y="213" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
          [12, 14, 11]
        </text>

        <line x1="146" y1="208" x2="184" y2="208" stroke={critical} strokeWidth="1.5" markerEnd="url(#c2303-arrow-crit)" />
        <text x="165" y="200" textAnchor="middle" fontSize="10.5" fontFamily={mono} fontWeight="600" fill={ink}>
          e^z
        </text>

        <rect x="186" y="188" width="156" height="40" rx="6" fill={surface} stroke={critical} strokeWidth="1.4" />
        <text x="264" y="213" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
          [inf, inf, 59,872]
        </text>

        <line x1="342" y1="208" x2="378" y2="208" stroke={critical} strokeWidth="1.5" markerEnd="url(#c2303-arrow-crit)" />

        <rect x="380" y="188" width="102" height="40" rx="6" fill={surface} stroke={critical} strokeWidth="1.4" />
        <text x="431" y="213" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
          sum = inf
        </text>

        <line x1="482" y1="208" x2="536" y2="208" stroke={critical} strokeWidth="1.5" markerEnd="url(#c2303-arrow-crit)" />
        <text x="509" y="200" textAnchor="middle" fontSize="10.5" fontFamily={mono} fontWeight="600" fill={ink}>
          ÷ inf
        </text>

        <rect x="538" y="188" width="188" height="40" rx="6" fill={critical} fillOpacity="0.1" stroke={critical} strokeWidth="1.8" />
        <text x="632" y="213" textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="700" fill={ink}>
          [NaN, NaN, 0]
        </text>
      </g>

      {/* ---------- Row 2: Subtract the max (m = 14) ---------- */}
      <g>
        <rect x="20" y="256" width="720" height="114" rx="10" fill={surface} stroke={good} strokeWidth="2" />
        <text x="34" y="277" fontSize="12" fontWeight="700" fill={ink}>
          ✓ subtract the max (m = 14)
        </text>

        {/* [12, 14, 11] */}
        <rect x="34" y="290" width="98" height="40" rx="6" fill={bg} stroke={edge} strokeWidth="1.2" />
        <text x="83" y="315" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
          [12, 14, 11]
        </text>

        <line x1="132" y1="310" x2="174" y2="310" stroke={edge} strokeWidth="1.5" markerEnd="url(#c2303-arrow)" />
        <text x="153" y="302" textAnchor="middle" fontSize="10.5" fontFamily={mono} fontWeight="600" fill={ink}>
          z − 14
        </text>

        {/* [-2, 0, -3] */}
        <rect x="176" y="290" width="96" height="40" rx="6" fill={bg} stroke={edge} strokeWidth="1.2" />
        <text x="224" y="315" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
          [−2, 0, −3]
        </text>

        <line x1="272" y1="310" x2="322" y2="310" stroke={edge} strokeWidth="1.5" markerEnd="url(#c2303-arrow)" />
        <text x="297" y="302" textAnchor="middle" fontSize="10" fontFamily={mono} fontWeight="600" fill={ink}>
          e^(z−14)
        </text>

        {/* [0.1353, 1.0000, 0.0498] */}
        <rect x="324" y="290" width="176" height="40" rx="6" fill={bg} stroke={cat2} strokeWidth="1.4" />
        <text x="412" y="315" textAnchor="middle" fontSize="11" fontFamily={mono} fontWeight="600" fill={ink}>
          [0.1353, 1.0000, 0.0498]
        </text>
        {/* Annotate 1.0000 */}
        <line x1="412" y1="330" x2="412" y2="344" stroke={accent} strokeWidth="1.2" />
        <text x="412" y="359" textAnchor="middle" fontSize="10.5" fontFamily={mono} fontWeight="700" fill={ink}>
          ↑ 1.0000 → sum ≥ 1 guaranteed
        </text>

        <line x1="500" y1="310" x2="554" y2="310" stroke={edge} strokeWidth="1.5" markerEnd="url(#c2303-arrow)" />
        <text x="527" y="302" textAnchor="middle" fontSize="10" fontFamily={mono} fontWeight="600" fill={ink}>
          ÷ 1.1851
        </text>

        {/* [0.1142, 0.8438, 0.0420] */}
        <rect x="556" y="290" width="170" height="40" rx="6" fill={accent} fillOpacity="0.09" stroke={accent} strokeWidth="1.8" />
        <text x="641" y="315" textAnchor="middle" fontSize="11" fontFamily={mono} fontWeight="700" fill={ink}>
          [0.1142, 0.8438, 0.0420]
        </text>
      </g>

      {/* Caption line inside figure */}
      <text x="20" y="392" fontSize="11" fill={quiet}>
        exact algebra: e^−14 cancels top and bottom (pure float16 rounds p to 0.1142, 0.8433, 0.0420)
      </text>
    </svg>
  );
}
