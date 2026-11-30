export default function Ch5203PowerLawLogLog() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // Illustrative curve L = a * N^(-alpha), alpha = 0.08 (not measured)
  const a = 7.5;
  const alpha = 0.08;
  const lossOf = (n) => a * Math.pow(n, -alpha);

  const top = 74;
  const plotH = 198;
  const bottom = top + plotH;

  // Left panel: linear N (0 .. 1e7) and linear L (1.9 .. 3.25)
  const lx = 62;
  const lw = 282;
  const nLinMax = 1e7;
  const lLinMin = 1.9;
  const lLinMax = 3.25;
  const toLX = (n) => lx + (n / nLinMax) * lw;
  const toLY = (l) => top + ((lLinMax - l) / (lLinMax - lLinMin)) * plotH;

  // Sample densely near small N so the steep bend is smooth
  const linNs = [];
  for (let i = 0; i <= 40; i += 1) {
    const t = i / 40;
    const n = 5e4 * Math.pow(nLinMax / 5e4, t);
    linNs.push(n);
  }
  const linPath = linNs
    .map((n, i) => `${i === 0 ? 'M' : 'L'}${toLX(n).toFixed(1)} ${toLY(lossOf(n)).toFixed(1)}`)
    .join(' ');

  const linXTicks = [
    { v: 0, label: '0' },
    { v: 2.5e6, label: '2.5M' },
    { v: 5e6, label: '5M' },
    { v: 7.5e6, label: '7.5M' },
    { v: 1e7, label: '10M' },
  ];
  const linYTicks = [2.0, 2.4, 2.8, 3.2];

  // Right panel: log10(N) from 4.8 to 8.2, log10(L) from log10(1.6) to log10(3.3)
  const rx = 442;
  const rw = 294;
  const logNMin = 4.8;
  const logNMax = 8.2;
  const logLMin = Math.log10(1.6);
  const logLMax = Math.log10(3.3);
  const toRX = (n) => rx + ((Math.log10(n) - logNMin) / (logNMax - logNMin)) * rw;
  const toRY = (l) => top + ((logLMax - Math.log10(l)) / (logLMax - logLMin)) * plotH;

  const logXTicks = [
    { v: 1e5, label: '10⁵' },
    { v: 1e6, label: '10⁶' },
    { v: 1e7, label: '10⁷' },
    { v: 1e8, label: '10⁸' },
  ];
  const logYTicks = [1.8, 2.0, 2.5, 3.0];

  // Slope triangle between 10^5.3 and 10^6.3 (1 decade in log N)
  const triN1 = Math.pow(10, 5.25);
  const triN2 = Math.pow(10, 6.25);
  const triX1 = toRX(triN1);
  const triY1 = toRY(lossOf(triN1));
  const triX2 = toRX(triN2);
  const triY2 = toRY(lossOf(triN2));

  const halo = { stroke: bg, strokeWidth: 3.5, paintOrder: 'stroke' };

  const title =
    'The same power-law curve is a bend on linear axes and a straight line with slope minus alpha on log-log axes.';

  return (
    <svg
      viewBox="0 0 760 422"
      role="img"
      aria-label={`A power law is a straight line on log-log axes (illustrative, alpha = 0.08, not measured): ${title} Left panel, linear N and L: a steep fall that flattens; the gains get smaller, times 2 in N is a 5.4 percent drop in L (2 to the minus 0.08 equals 0.946). Right panel, log N and log L with powers of 10 on N: a straight descending line with slope triangle marked slope equals minus alpha; times 2 in N multiplies L by 2 to the minus alpha and times 10 multiplies it by 10 to the minus alpha; a dotted segment past the right end is labelled extrapolation, trust it only as far as your sweep and recipe reaches. Equation: L = a N^(-alpha) if and only if log L = log a - alpha log N.`}
      fontSize="13"
    >
      <title>{title}</title>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        A power law bends on linear axes and turns straight on log-log axes
      </text>
      <text x="20" y="47" fontSize="11.5" fontStyle="italic" fill={quiet}>
        illustrative, α = 0.08, not measured · same curve L = a N^(−α) in both panels
      </text>

      {/* ==================== LEFT PANEL: LINEAR AXES ==================== */}
      <text x={lx} y="66" fontSize="12.5" fontWeight="700" fill={ink}>
        Linear axes (N, L)
      </text>

      {linYTicks.map((t) => (
        <g key={`ly-${t}`}>
          <line x1={lx} y1={toLY(t)} x2={lx + lw} y2={toLY(t)} stroke={grid} strokeWidth="1" />
          <text x={lx - 8} y={toLY(t) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {t.toFixed(1)}
          </text>
        </g>
      ))}
      {linXTicks.map((t) => (
        <g key={`lx-${t.v}`}>
          <line x1={toLX(t.v)} y1={top} x2={toLX(t.v)} y2={bottom} stroke={grid} strokeWidth="1" />
          <text x={toLX(t.v)} y={bottom + 17} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {t.label}
          </text>
        </g>
      ))}
      <rect x={lx} y={top} width={lw} height={plotH} fill="none" stroke={edge} strokeWidth="1.15" />

      {/* Linear curve */}
      <path d={linPath} fill="none" stroke={accent} strokeWidth="2.4" strokeLinejoin="round" />

      {/* Two doubling checkpoints to visually show shrinking gains */}
      {[1e6, 2e6, 4e6, 8e6].map((n) => (
        <circle key={`lp-${n}`} cx={toLX(n)} cy={toLY(lossOf(n))} r="3.4" fill={accent} stroke={bg} strokeWidth="1.2" />
      ))}

      {/* Annotation on linear panel */}
      <text x={lx + 68} y={top + 38} fontSize="11.5" fontWeight="600" fill={ink} {...halo}>
        the gains get smaller:
      </text>
      <text x={lx + 68} y={top + 55} fontSize="11.5" fill={ink} {...halo}>
        ×2 in N is a 5.4 % drop in L
      </text>
      <text x={lx + 68} y={top + 72} fontSize="11.5" fontFamily={mono} fill={quiet} {...halo}>
        (2^(−0.08) = 0.946)
      </text>

      <text x={lx + lw / 2} y={bottom + 38} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        N (linear)
      </text>
      <text
        x="18"
        y={top + plotH / 2}
        textAnchor="middle"
        fontSize="12"
        fontWeight="600"
        fill={ink}
        transform={`rotate(-90 18 ${top + plotH / 2})`}
      >
        L (linear)
      </text>

      {/* ==================== RIGHT PANEL: LOG-LOG AXES ==================== */}
      <text x={rx} y="66" fontSize="12.5" fontWeight="700" fill={ink}>
        Log-log axes (log N, log L)
      </text>

      {logYTicks.map((t) => (
        <g key={`ry-${t}`}>
          <line x1={rx} y1={toRY(t)} x2={rx + rw} y2={toRY(t)} stroke={grid} strokeWidth="1" />
          <text x={rx - 8} y={toRY(t) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {t.toFixed(1)}
          </text>
        </g>
      ))}
      {logXTicks.map((t) => (
        <g key={`rx-${t.v}`}>
          <line x1={toRX(t.v)} y1={top} x2={toRX(t.v)} y2={bottom} stroke={grid} strokeWidth="1" />
          <text x={toRX(t.v)} y={bottom + 17} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {t.label}
          </text>
        </g>
      ))}
      <rect x={rx} y={top} width={rw} height={plotH} fill="none" stroke={edge} strokeWidth="1.15" />

      {/* Solid straight line across tested range 10^5 .. 10^7 */}
      <line
        x1={toRX(1e5)}
        y1={toRY(lossOf(1e5))}
        x2={toRX(1e7)}
        y2={toRY(lossOf(1e7))}
        stroke={accent}
        strokeWidth="2.5"
      />
      {/* End tick marking end of sweep */}
      <circle cx={toRX(1e7)} cy={toRY(lossOf(1e7))} r="3.6" fill={accent} stroke={bg} strokeWidth="1.2" />

      {/* Dotted extrapolation segment 10^7 .. 10^8 */}
      <line
        x1={toRX(1e7)}
        y1={toRY(lossOf(1e7))}
        x2={toRX(1e8)}
        y2={toRY(lossOf(1e8))}
        stroke={cat2}
        strokeWidth="2.2"
        strokeDasharray="2.5 3.5"
      />

      {/* Slope triangle underneath solid line */}
      <path
        d={`M${triX1.toFixed(1)} ${triY1.toFixed(1)}V${triY2.toFixed(1)}H${triX2.toFixed(1)}`}
        fill="none"
        stroke={cat2}
        strokeWidth="1.35"
        strokeDasharray="4 3"
      />
      <text
        x={(triX1 + triX2) / 2 - 4}
        y={triY2 + 16}
        textAnchor="middle"
        fontSize="11.5"
        fontFamily={mono}
        fontWeight="700"
        fill={ink}
        {...halo}
      >
        slope = −α
      </text>

      {/* Multiplicative rule annotation (upper right) */}
      <text x={rx + rw - 8} y={top + 22} textAnchor="end" fontSize="11.5" fill={ink} {...halo}>
        ×2 in N multiplies L by 2^(−α)
      </text>
      <text x={rx + rw - 8} y={top + 39} textAnchor="end" fontSize="11.5" fill={quiet} {...halo}>
        ×10 multiplies it by 10^(−α)
      </text>

      {/* Extrapolation label cleanly above the dotted segment with a short leader */}
      <line
        x1={toRX(3.2e7)}
        y1={top + 96}
        x2={toRX(3.2e7)}
        y2={toRY(lossOf(3.2e7)) - 5}
        stroke={cat2}
        strokeWidth="1.1"
        strokeDasharray="2 2"
      />
      <text x={rx + rw - 8} y={top + 60} textAnchor="end" fontSize="11.5" fontWeight="600" fill={ink} {...halo}>
        extrapolation: trust it
      </text>
      <text x={rx + rw - 8} y={top + 76} textAnchor="end" fontSize="11.5" fill={quiet} {...halo}>
        only as far as your sweep
      </text>
      <text x={rx + rw - 8} y={top + 92} textAnchor="end" fontSize="11.5" fill={quiet} {...halo}>
        (and recipe) reaches
      </text>

      <text x={rx + rw / 2} y={bottom + 38} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        log N (powers of 10)
      </text>
      <text
        x="394"
        y={top + plotH / 2}
        textAnchor="middle"
        fontSize="12"
        fontWeight="600"
        fill={ink}
        transform={`rotate(-90 394 ${top + plotH / 2})`}
      >
        log L
      </text>

      {/* Equation chain bar */}
      <g>
        <rect x="20" y="334" width="720" height="44" rx="8" fill={surface} stroke={accent} strokeWidth="1.4" />
        <text x="380" y="361" textAnchor="middle" fontSize="13.5" fontFamily={mono} fontWeight="700" fill={ink}>
          L = a · N^(−α)   ⟺   log L = log a − α · log N
        </text>
      </g>

      <text x="20" y="402" fontSize="11.5" fill={quiet}>
        Illustrative curve (α = 0.08, not measured). On log-log axes, equal ratios in N produce equal ratios in L.
      </text>
    </svg>
  );
}
