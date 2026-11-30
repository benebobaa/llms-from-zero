export default function Ch1204WorkedGraph() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // Columns (centres) and node box size
  const col = [62, 168, 274, 380, 486, 592, 698];
  const bw = 80;
  const bh = 44;

  // kind: 'param' (weights and bias), 'input', 'op'
  const nodes = {
    x1: { c: 0, cy: 108, kind: 'input', sub: 'input', val: '6.000000', grad: '−0.120007' },
    w1: { c: 0, cy: 196, kind: 'param', sub: 'weight', val: '1.100000', grad: '−0.654581' },
    x2: { c: 0, cy: 296, kind: 'input', sub: 'input', val: '7.500000', grad: '−0.087277' },
    w2: { c: 0, cy: 384, kind: 'param', sub: 'weight', val: '0.800000', grad: '−0.818226' },
    p1: { c: 1, cy: 152, kind: 'op', sub: 'w1 · x1', val: '6.600000', grad: '−0.109097' },
    p2: { c: 1, cy: 340, kind: 'op', sub: 'w2 · x2', val: '6.000000', grad: '−0.109097' },
    s: { c: 2, cy: 246, kind: 'op', sub: 'p1 + p2', val: '12.600000', grad: '−0.109097' },
    b: { c: 2, cy: 384, kind: 'param', sub: 'bias', val: '−10.500000', grad: '−0.109097' },
    z: { c: 3, cy: 315, kind: 'op', sub: 's + b', val: '2.100000', grad: '−0.109097' },
    p: { c: 4, cy: 315, kind: 'op', sub: 'σ(z)', val: '0.890903', grad: '−1.122456' },
    lp: { c: 5, cy: 315, kind: 'op', sub: 'log p', val: '−0.115520', grad: '−1.000000' },
    L: { c: 6, cy: 315, kind: 'op', sub: '−lp', val: '0.115520', grad: '+1.000000' },
  };

  const edges = [
    ['x1', 'p1'],
    ['w1', 'p1'],
    ['x2', 'p2'],
    ['w2', 'p2'],
    ['p1', 's'],
    ['p2', 's'],
    ['s', 'z'],
    ['b', 'z'],
    ['z', 'p'],
    ['p', 'lp'],
    ['lp', 'L'],
  ];

  const left = (k) => [col[nodes[k].c] - bw / 2, nodes[k].cy];
  const right = (k) => [col[nodes[k].c] + bw / 2, nodes[k].cy];

  return (
    <svg
      viewBox="0 0 760 486"
      role="img"
      aria-label="Computational graph of the worked student: inputs x1 6 and x2 7.5, weights w1 1.1 and w2 0.8, bias minus 10.5, products p1 6.6 and p2 6.0, sum s 12.6, z 2.1, sigmoid p 0.890903, log lp minus 0.115520, loss L 0.115520; gradients are dL by dL 1, dL by dlp minus 1, dL by dp minus 1.122456, dL by dz minus 0.109097 copied to s, b, p1 and p2, dL by dw1 minus 0.654581, dL by dw2 minus 0.818226"
      fontSize="13"
    >
      <defs>
        <marker
          id="graph-arrow"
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
          id="graph-back-arrow"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6.5"
          markerHeight="6.5"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
      </defs>

      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        The worked student as a graph: values forward, gradients back
      </text>

      {/* Edges */}
      <g fill="none" stroke={edge} strokeWidth="1.35">
        {edges.map(([a, b]) => {
          const [x1, y1] = right(a);
          const [x2, y2] = left(b);
          return <line key={`${a}-${b}`} x1={x1} y1={y1} x2={x2 - 1} y2={y2} markerEnd="url(#graph-arrow)" />;
        })}
      </g>

      {/* Nodes */}
      {Object.entries(nodes).map(([name, n]) => {
        const x = col[n.c];
        const isParam = n.kind === 'param';
        const isInput = n.kind === 'input';
        return (
          <g key={name}>
            <text x={x} y={n.cy - 28} textAnchor="middle" fontSize="12" fontFamily={mono} fill={quiet}>
              {n.val}
            </text>
            <rect
              x={x - bw / 2}
              y={n.cy - bh / 2}
              width={bw}
              height={bh}
              rx="7"
              fill={isParam ? accent : isInput ? surface : bg}
              fillOpacity={isParam ? 0.1 : 1}
              stroke={isParam ? accent : edge}
              strokeWidth={isParam ? 2 : 1.25}
            />
            <text x={x} y={n.cy - 2} textAnchor="middle" fontSize="13.5" fontWeight="700" fill={ink}>
              {name}
            </text>
            <text x={x} y={n.cy + 14} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
              {n.sub}
            </text>
            <text
              x={x}
              y={n.cy + 38}
              textAnchor="middle"
              fontSize="12"
              fontFamily={mono}
              fontWeight={isParam || name === 'L' ? '700' : '600'}
              fill={ink}
            >
              {n.grad}
            </text>
          </g>
        );
      })}

      {/* Legend panel */}
      <rect x="338" y="50" width="404" height="196" rx="10" fill={surface} stroke={edge} strokeWidth="1.15" strokeDasharray="4 3" />
      <text x="354" y="74" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={ink}>
        HOW TO READ A NODE
      </text>
      {/* Sample node */}
      <text x="394" y="98" textAnchor="middle" fontSize="12" fontFamily={mono} fill={quiet}>
        0.000000
      </text>
      <rect x="354" y="104" width="80" height="34" rx="7" fill={bg} stroke={edge} strokeWidth="1.25" />
      <text x="394" y="126" textAnchor="middle" fontSize="13.5" fontWeight="700" fill={ink}>
        node
      </text>
      <text x="394" y="158" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
        0.000000
      </text>
      <text x="448" y="98" fontSize="12" fill={ink}>
        above: forward value
      </text>
      <text x="448" y="162" fontSize="12" fill={ink}>
        below: gradient dL/d(node)
      </text>
      <rect x="614" y="108" width="40" height="26" rx="6" fill={accent} fillOpacity="0.1" stroke={accent} strokeWidth="2" />
      <text x="664" y="125" fontSize="12" fill={ink}>
        parameter
      </text>
      <text x="614" y="156" fontSize="11.5" fill={quiet}>
        (w1, w2, b)
      </text>

      <g fontSize="12" fill={ink}>
        <text x="354" y="188">+ copies the gradient: s, b, p1, p2 all get −0.109097</text>
        <text x="354" y="208">× swaps the inputs: dL/dw1 = x1 · dL/dp1 = 6.0 × −0.109097</text>
        <text x="354" y="228">at the end, dL/dz = p − 1 = 0.890903 − 1 = −0.109097</text>
      </g>

      {/* Direction cues */}
      <g fill="none" strokeWidth="1.6">
        <path d="M22 450H170" stroke={edge} markerEnd="url(#graph-arrow)" />
        <path d="M738 462H590" stroke={accent} markerEnd="url(#graph-back-arrow)" />
      </g>
      <text x="22" y="444" fontSize="11.5" fill={quiet}>
        forward pass: left to right
      </text>
      <text x="738" y="476" textAnchor="end" fontSize="11.5" fill={ink}>
        backward pass: right to left
      </text>
    </svg>
  );
}
