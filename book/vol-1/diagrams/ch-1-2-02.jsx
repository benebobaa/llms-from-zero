export default function Ch1202RiseOverRun() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const cat3 = 'var(--cds-chart-categorical-3)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // Plot frame (pixels) and a smooth convex curve f(x) = 0.1 x^2
  const left = 56;
  const base = 296;
  const sx = 70;
  const sy = 22;
  const toX = (x) => left + x * sx;
  const toY = (y) => base - y * sy;
  const f = (x) => 0.25 * x * x;
  const df = (x) => 0.5 * x;

  const x0 = 2;
  const h = 2.5;
  const h2 = 1;
  const x1 = x0 + h;

  const curve = Array.from({ length: 57 }, (_, i) => {
    const x = (i / 56) * 6.2;
    return `${i === 0 ? 'M' : 'L'}${toX(x).toFixed(1)} ${toY(f(x)).toFixed(1)}`;
  }).join(' ');

  // A line through (x0, f(x0)) with a given slope, drawn between two x values
  const lineAt = (slope, xa, xb) => ({
    x1: toX(xa),
    y1: toY(f(x0) + slope * (xa - x0)),
    x2: toX(xb),
    y2: toY(f(x0) + slope * (xb - x0)),
  });
  const tangent = lineAt(df(x0), 1.0, 4.2);
  const secantBig = lineAt((f(x1) - f(x0)) / h, 1.5, 5.2);
  const secantSmall = lineAt((f(x0 + h2) - f(x0)) / h2, 1.4, 3.8);

  return (
    <svg
      viewBox="0 0 760 352"
      role="img"
      aria-label="Rise over run: a curve with a secant line through x and x plus h for a large h, a flatter secant for a smaller h, and the tangent at x whose slope is the derivative df over dx; the run is h and the rise is f of x plus h minus f of x"
      fontSize="13"
    >
      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        The derivative is rise over run, as the run shrinks to zero
      </text>

      {/* Axes */}
      <line x1={left} y1={base} x2={left + 6.4 * sx} y2={base} stroke={edge} strokeWidth="1.2" />
      <line x1={left} y1={base} x2={left} y2={64} stroke={edge} strokeWidth="1.2" />
      <text x={left + 6.4 * sx} y={base + 34} textAnchor="end" fontSize="12.5" fontWeight="600" fill={ink}>
        x
      </text>
      <text x={left + 8} y={72} fontSize="12.5" fontWeight="600" fill={ink}>
        f(x)
      </text>

      {/* Drop lines to the x axis */}
      <line x1={toX(x0)} y1={toY(f(x0))} x2={toX(x0)} y2={base} stroke={grid} strokeWidth="1.2" />
      <line x1={toX(x1)} y1={toY(f(x1))} x2={toX(x1)} y2={base} stroke={grid} strokeWidth="1.2" />
      <text x={toX(x0)} y={base + 18} textAnchor="middle" fontSize="12" fontFamily={mono} fill={ink}>
        x
      </text>
      <text x={toX(x1)} y={base + 18} textAnchor="middle" fontSize="12" fontFamily={mono} fill={ink}>
        x + h
      </text>

      {/* Curve */}
      <path d={curve} fill="none" stroke={cat2} strokeWidth="2.4" />

      {/* Secant lines */}
      <line {...secantBig} stroke={cat2} strokeWidth="2" />
      <line {...secantSmall} stroke={cat3} strokeWidth="2" strokeDasharray="7 4" />
      {/* Tangent */}
      <line {...tangent} stroke={accent} strokeWidth="2.8" />

      {/* Rise and run triangle for the big h */}
      <line
        x1={toX(x0)}
        y1={toY(f(x0))}
        x2={toX(x1)}
        y2={toY(f(x0))}
        stroke={ink}
        strokeWidth="1.3"
        strokeDasharray="3 3"
      />
      <line
        x1={toX(x1)}
        y1={toY(f(x0))}
        x2={toX(x1)}
        y2={toY(f(x1))}
        stroke={ink}
        strokeWidth="1.3"
        strokeDasharray="3 3"
      />
      <text x={(toX(x0) + toX(x1)) / 2} y={toY(f(x0)) + 15} textAnchor="middle" fontSize="12" fontFamily={mono} fill={ink}>
        run = h
      </text>
      <text x={toX(x1) + 10} y={(toY(f(x0)) + toY(f(x1))) / 2 - 4} fontSize="12" fontFamily={mono} fill={ink}>
        rise =
      </text>
      <text x={toX(x1) + 10} y={(toY(f(x0)) + toY(f(x1))) / 2 + 12} fontSize="12" fontFamily={mono} fill={ink}>
        f(x + h) − f(x)
      </text>

      {/* Points */}
      <circle cx={toX(x0)} cy={toY(f(x0))} r="5" fill={accent} stroke={bg} strokeWidth="1.6" />
      <circle cx={toX(x1)} cy={toY(f(x1))} r="4" fill={cat2} stroke={bg} strokeWidth="1.4" />

      {/* Right-hand key */}
      <g>
        <line x1="560" y1="96" x2="596" y2="96" stroke={cat2} strokeWidth="2" />
        <text x="606" y="93" fontSize="12.5" fontWeight="600" fill={ink}>
          large h: secant
        </text>
        <text x="606" y="110" fontSize="11.5" fill={quiet}>
          slope = rise / run,
        </text>
        <text x="606" y="125" fontSize="11.5" fill={quiet}>
          too steep here
        </text>

        <line x1="560" y1="158" x2="596" y2="158" stroke={cat3} strokeWidth="2" strokeDasharray="7 4" />
        <text x="606" y="155" fontSize="12.5" fontWeight="600" fill={ink}>
          smaller h
        </text>
        <text x="606" y="172" fontSize="11.5" fill={quiet}>
          the secant rotates
        </text>
        <text x="606" y="187" fontSize="11.5" fill={quiet}>
          toward the tangent
        </text>

        <line x1="560" y1="220" x2="596" y2="220" stroke={accent} strokeWidth="2.8" />
        <text x="606" y="217" fontSize="12.5" fontWeight="600" fill={ink}>
          h → 0: tangent
        </text>
        <text x="606" y="234" fontSize="11.5" fill={quiet}>
          slope = df/dx,
        </text>
        <text x="606" y="249" fontSize="11.5" fill={quiet}>
          one exact number
        </text>
      </g>

      <text x="20" y="342" fontSize="11.5" fill={quiet}>
        Shape only: any smooth curve works; no measured numbers here
      </text>
    </svg>
  );
}
