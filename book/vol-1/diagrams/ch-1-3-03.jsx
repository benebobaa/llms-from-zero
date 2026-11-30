export default function Ch1303ForwardPass() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const r = 28;
  const cols = { input: 100, hidden: 340, output: 610 };
  const nodes = {
    x1: { x: cols.input, y: 176, name: 'x1', value: '= 2' },
    x2: { x: cols.input, y: 316, name: 'x2', value: '= 8' },
    h1: { x: cols.hidden, y: 176, name: 'h1', value: '= 3' },
    h2: { x: cols.hidden, y: 316, name: 'h2', value: '= 0' },
    out: { x: cols.output, y: 246, name: 'p', value: '0.0474' },
  };

  // Edge list. `t` is how far along the edge the weight label sits (0 = source).
  const edges = [
    { from: 'x1', to: 'h1', w: -1, t: 0.3 },
    { from: 'x1', to: 'h2', w: 1, t: 0.3 },
    { from: 'x2', to: 'h1', w: 1, t: 0.3 },
    { from: 'x2', to: 'h2', w: -1, t: 0.3 },
    { from: 'h1', to: 'out', w: -2, t: 0.5 },
    { from: 'h2', to: 'out', w: -2, t: 0.5, faded: true },
  ];

  const sign = (w) => (w < 0 ? `−${Math.abs(w)}` : `+${w}`);

  // Start and end an edge on the node borders.
  const endpoints = (e) => {
    const a = nodes[e.from];
    const b = nodes[e.to];
    const len = Math.hypot(b.x - a.x, b.y - a.y);
    const ux = (b.x - a.x) / len;
    const uy = (b.y - a.y) / len;
    return {
      x1: a.x + ux * (r + 1),
      y1: a.y + uy * (r + 1),
      x2: b.x - ux * (r + 4),
      y2: b.y - uy * (r + 4),
    };
  };

  const biases = [
    { node: 'h1', text: 'b1 = −3', faded: false },
    { node: 'h2', text: 'b2 = −3', faded: true },
    { node: 'out', text: 'b = +3', faded: false },
  ];

  const trace = [
    {
      x: 34,
      w: 132,
      head: 'inputs',
      lines: [{ t: 'x1 = 2' }, { t: 'x2 = 8' }],
    },
    {
      x: 222,
      w: 236,
      head: 'hidden layer',
      lines: [
        { t: 'z1 = (−1)(2) + (1)(8) − 3 = +3' },
        { t: 'h1 = ReLU(3) = 3', bold: true },
        { t: 'z2 = (1)(2) + (−1)(8) − 3 = −9' },
        { t: 'h2 = ReLU(−9) = 0', bold: true },
      ],
    },
    {
      x: 470,
      w: 270,
      head: 'output',
      lines: [
        { t: 'z_out = (−2)(3) + (−2)(0) + 3 = −3' },
        { t: 'p = σ(−3) = 0.0474', bold: true },
        { t: 'predict 0, true label 0: correct', plain: true },
      ],
    },
  ];

  return (
    <svg
      viewBox="0 0 760 556"
      role="img"
      aria-label="The 2-2-1 network with hand-set weights worked on the point x1 equals 2, x2 equals 8: z1 equals 3 so h1 equals 3, z2 equals minus 9 so h2 equals ReLU of minus 9 equals 0, z out equals minus 3, probability 0.0474, predict class 0, which is correct"
      fontSize="13"
    >
      <defs>
        <marker
          id="fwd-arrow"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
        <marker
          id="fwd-arrow-grey"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
      </defs>

      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        The 2-2-1 network, worked on the point (2, 8)
      </text>

      {/* Shape strip: [1, 2] → [1, 2] → [1, 1] */}
      <g>
        {[
          { x: cols.input, t: '[1, 2]' },
          { x: cols.hidden, t: '[1, 2]' },
          { x: cols.output, t: '[1, 1]' },
        ].map((s) => (
          <g key={s.x}>
            <rect x={s.x - 34} y="46" width="68" height="26" rx="6" fill={surface} stroke={edge} strokeWidth="1.2" />
            <text x={s.x} y="64" textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="600" fill={ink}>
              {s.t}
            </text>
          </g>
        ))}
        <path d={`M${cols.input + 38} 59H${cols.hidden - 40}`} stroke={edge} strokeWidth="1.3" markerEnd="url(#fwd-arrow-grey)" />
        <path d={`M${cols.hidden + 38} 59H${cols.output - 40}`} stroke={edge} strokeWidth="1.3" markerEnd="url(#fwd-arrow-grey)" />
                <text x="360" y="92" textAnchor="middle" fontSize="11.5" fill={quiet}>
          one point; all 8 points at once: [8, 2] → [8, 2] → [8, 1]
        </text>
      </g>

      {/* Edges */}
      {edges.map((e) => {
        const p = endpoints(e);
        const lx = p.x1 + (p.x2 - p.x1) * e.t;
        const ly = p.y1 + (p.y2 - p.y1) * e.t;
        return (
          <g key={`${e.from}-${e.to}`} opacity={e.faded ? 0.35 : 1}>
            <line
              x1={p.x1}
              y1={p.y1}
              x2={p.x2}
              y2={p.y2}
              stroke={accent}
              strokeWidth="1.7"
              strokeDasharray={e.w < 0 ? '7 4' : undefined}
              markerEnd="url(#fwd-arrow)"
            />
            <rect x={lx - 15} y={ly - 10} width="30" height="20" rx="4" fill={bg} fillOpacity="0.95" />
            <text x={lx} y={ly + 5} textAnchor="middle" fontSize="13" fontFamily={mono} fontWeight="700" fill={ink}>
              {sign(e.w)}
            </text>
          </g>
        );
      })}

      {/* Biases */}
      {biases.map((b) => {
        const n = nodes[b.node];
        return (
          <g key={b.node} opacity={b.faded ? 0.35 : 1}>
            <line x1={n.x} y1={n.y - r - 14} x2={n.x} y2={n.y - r - 2} stroke={edge} strokeWidth="1.2" />
            <text x={n.x} y={n.y - r - 18} textAnchor="middle" fontSize="12" fontFamily={mono} fill={ink}>
              {b.text}
            </text>
          </g>
        );
      })}

      {/* Nodes */}
      {Object.entries(nodes).map(([key, n]) => {
        const faded = key === 'h2';
        const isInput = key === 'x1' || key === 'x2';
        return (
          <g key={key} opacity={faded ? 0.35 : 1}>
            <circle
              cx={n.x}
              cy={n.y}
              r={r}
              fill={isInput ? surface : bg}
              stroke={accent}
              strokeWidth={isInput ? 1.4 : 2}
            />
            <text x={n.x} y={n.y - 3} textAnchor="middle" fontSize="13.5" fontFamily={mono} fontWeight="700" fill={ink}>
              {n.name}
            </text>
            <text x={n.x} y={n.y + 14} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
              {n.value}
            </text>
          </g>
        );
      })}

      {/* The worked trace: one dashed card under each column */}
      <text x="20" y="398" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        WORKED ON (2, 8)
      </text>
      {trace.map((c) => (
        <g key={c.head}>
          <rect
            x={c.x}
            y="408"
            width={c.w}
            height={c.lines.length * 19 + 30}
            rx="8"
            fill={surface}
            stroke={accent}
            strokeWidth="1.3"
            strokeDasharray="5 3"
          />
          <text x={c.x + 12} y="428" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={quiet}>
            {c.head}
          </text>
          {c.lines.map((l, i) => (
            <text
              key={l.t}
              x={c.x + 12}
              y={450 + i * 19}
              fontSize="11.5"
              fontFamily={l.plain ? undefined : mono}
              fontWeight={l.bold ? '700' : '400'}
              fill={ink}
            >
              {l.t}
            </text>
          ))}
        </g>
      ))}

      <text x="20" y="540" fontSize="11.5" fill={quiet}>
        Solid edge = positive weight, dashed = negative. Faded: h2 is 0, so no signal passes along its edge.
      </text>
    </svg>
  );
}
