export default function Ch1205GradientsAdd() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const bw = 104;
  const bh = 50;
  const X = { x: 72, a: 270, b: 454, out: 650 };
  const Y = { main: 160, top: 88 };

  const node = (name, cx, cy, val, sub, grad, strong) => (
    <g key={name}>
      <rect
        x={cx - bw / 2}
        y={cy - bh / 2}
        width={bw}
        height={bh}
        rx="8"
        fill={name === 'x' ? surface : bg}
        stroke={edge}
        strokeWidth="1.25"
      />
      <text x={cx} y={cy - 3} textAnchor="middle" fontSize="13.5" fontFamily={mono} fontWeight="700" fill={ink}>
        {val}
      </text>
      <text x={cx} y={cy + 14} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        {sub}
      </text>
      {strong ? (
        <g>
          <rect
            x={cx - 88}
            y={cy + bh / 2 + 10}
            width="176"
            height="30"
            rx="7"
            fill={accent}
            fillOpacity="0.1"
            stroke={accent}
            strokeWidth="2"
          />
          <text x={cx} y={cy + bh / 2 + 30} textAnchor="middle" fontSize="13" fontFamily={mono} fontWeight="700" fill={ink}>
            {grad}
          </text>
        </g>
      ) : (
        <text x={cx} y={cy + bh / 2 + 22} textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="600" fill={ink}>
          {grad}
        </text>
      )}
    </g>
  );

  // Gradient message pill sitting on an edge
  const pill = (cx, cy, text) => (
    <g key={text + cx + cy}>
      <rect x={cx - 29} y={cy - 12} width="58" height="24" rx="12" fill={bg} stroke={accent} strokeWidth="1.6" />
      <text x={cx} y={cy + 4.5} textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="700" fill={ink}>
        {text}
      </text>
    </g>
  );

  return (
    <svg
      viewBox="0 0 760 352"
      role="img"
      aria-label="Gradients add where a value feeds two branches: for a equals x plus 1, b equals 3a, out equals a times b at x equals 2, out sends b equals 9 straight to a, and b sends 3 times 3 equals 9 to a; a adds 9 plus 9 equals 18 and passes 18 back to x"
      fontSize="13"
    >
      <defs>
        <marker
          id="fork-arrow"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6.5"
          markerHeight="6.5"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
      </defs>

      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        When a value feeds two branches, their gradients add
      </text>
      <text x="20" y="52" fontSize="12" fill={quiet}>
        a = x + 1, b = 3a, out = a · b at x = 2. The ← pills are gradients sent backward along each wire.
      </text>

      {/* Forward wires */}
      <g fill="none" stroke={edge} strokeWidth="1.5">
        <path d={`M${X.x + bw / 2} ${Y.main}H${X.a - bw / 2 - 1}`} markerEnd="url(#fork-arrow)" />
        <path d={`M${X.a} ${Y.main - bh / 2}V${Y.top}H${X.b - bw / 2 - 1}`} markerEnd="url(#fork-arrow)" />
        <path d={`M${X.b + bw / 2} ${Y.top}H${X.out}V${Y.main - bh / 2 - 1}`} markerEnd="url(#fork-arrow)" />
        <path d={`M${X.a + bw / 2} ${Y.main}H${X.out - bw / 2 - 1}`} markerEnd="url(#fork-arrow)" />
      </g>

      {/* Backward messages */}
      {pill(171, Y.main, '← 18')}
      <text x="171" y={Y.main + 28} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        18 × 1
      </text>

      {pill(335, Y.top, '← 9')}
      <text x="335" y={Y.top + 28} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        3 × 3, from b
      </text>

      {pill(580, Y.top, '← 3')}
      <text x="580" y={Y.top + 28} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        out sends a = 3
      </text>

      {pill(460, Y.main, '← 9')}
      <text x="460" y={Y.main + 28} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        out sends b = 9
      </text>

      {/* Nodes with value, operation and gradient */}
      {node('x', X.x, Y.main, 'x = 2', 'input', 'x.grad = 18', false)}
      {node('a', X.a, Y.main, 'a = 3', 'x + 1', 'a.grad = 9 + 9 = 18', true)}
      {node('b', X.b, Y.top, 'b = 9', '3 · a', 'b.grad = 3', false)}
      {node('out', X.out, Y.main, 'out = 27', 'a · b', 'out.grad = 1', false)}

      {/* Callouts */}
      <rect x="20" y="258" width="350" height="78" rx="8" fill={surface} stroke={edge} strokeWidth="1.15" strokeDasharray="4 3" />
      <text x="36" y="282" fontSize="12.5" fontWeight="600" fill={ink}>
        Same rule, one node used twice
      </text>
      <text x="36" y="304" fontSize="12" fontFamily={mono} fill={ink}>
        y = x · x at x = 3: 3 + 3 = 6
      </text>
      <text x="36" y="324" fontSize="11.5" fill={quiet}>
        each wire sends back 3; the sum matches 2x = 6
      </text>

      <rect x="390" y="258" width="350" height="78" rx="8" fill={surface} stroke={edge} strokeWidth="1.15" strokeDasharray="4 3" />
      <text x="406" y="282" fontSize="12.5" fontWeight="600" fill={ink}>
        So backward() needs two habits
      </text>
      <text x="406" y="304" fontSize="12" fill={ink}>
        += not =, so no branch is overwritten
      </text>
      <text x="406" y="324" fontSize="12" fill={ink}>
        visit a only after out and b have both sent
      </text>
    </svg>
  );
}
