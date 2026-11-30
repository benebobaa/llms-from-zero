export default function Ch1304LinearCollapse() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // One chain of boxes: x [1,2] -> W1,b1 -> h -> W2,b2 -> z_out, drawn at vertical offset `y`.
  const chain = (y, middle) => {
    const boxes = [
      { x: 20, w: 78, t: 'x [1, 2]', fill: surface },
      { x: 130, w: 84, t: 'W1, b1', fill: bg },
      { x: 246, w: 78, t: middle, fill: bg },
      { x: 356, w: 84, t: 'W2, b2', fill: bg },
      { x: 472, w: 70, t: 'z_out', fill: surface },
    ];
    return (
      <g>
        {boxes.map((b) => (
          <g key={b.x}>
            <rect x={b.x} y={y} width={b.w} height="42" rx="7" fill={b.fill} stroke={accent} strokeWidth="1.5" />
            {b.t === 'ReLU' ? null : (
              <text x={b.x + b.w / 2} y={y + 26} textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="600" fill={ink}>
                {b.t}
              </text>
            )}
          </g>
        ))}
        {[98, 214, 324, 440].map((x) => (
          <path key={x} d={`M${x + 2} ${y + 21}H${x + 30}`} stroke={edge} strokeWidth="1.5" markerEnd="url(#collapse-arrow)" />
        ))}
      </g>
    );
  };

  // Bracket joining the middle three boxes (under the chain) into one box below.
  const bracket = (y) => (
    <path
      d={`M20 ${y}V${y + 12}H542V${y}M281 ${y + 12}V${y + 26}`}
      fill="none"
      stroke={edge}
      strokeWidth="1.5"
    />
  );

  return (
    <svg
      viewBox="0 0 760 612"
      role="img"
      aria-label="Without an activation, two linear layers multiply out to one layer with W_eff equal to W1 times W2 and b_eff equal to b1 times W2 plus b2, so for x equal to 3 and 1 both give 8.5. With a ReLU between the layers the chain cannot be rewritten as x times one matrix: a straight line becomes a bent line with one crease at 0"
      fontSize="13"
    >
      <defs>
        <marker
          id="collapse-arrow"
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
        Two linear layers collapse into one; ReLU stops the collapse
      </text>

      {/* ---------- Top row: no activation ---------- */}
      <text x="20" y="58" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        NO ACTIVATION
      </text>
      {chain(70, 'h')}
      {bracket(118)}
      <rect x="116" y="144" width="330" height="34" rx="8" fill={accent} fillOpacity="0.09" stroke={accent} strokeWidth="1.6" />
      <text x="281" y="166" textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="600" fill={ink}>
        W_eff = W1·W2, b_eff = b1·W2 + b2
      </text>

      {/* Equals sign to a single x -> z_out arrow */}
      <text x="570" y="98" textAnchor="middle" fontSize="22" fontWeight="600" fill={ink}>
        =
      </text>
      <rect x="596" y="70" width="52" height="42" rx="7" fill={surface} stroke={accent} strokeWidth="1.5" />
      <text x="622" y="96" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
        x
      </text>
      <path d="M650 91H690" stroke={edge} strokeWidth="1.5" markerEnd="url(#collapse-arrow)" />
      <text x="670" y="84" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
        W_eff
      </text>
      <rect x="692" y="70" width="50" height="42" rx="7" fill={surface} stroke={accent} strokeWidth="1.5" />
      <text x="717" y="96" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
        z_out
      </text>

      {/* Worked example from the chapter */}
      <g fontFamily={mono} fontSize="11.5" fill={ink}>
        <text x="20" y="206">
          W1 = [[2, 0], [−1, 3]];  b1 = [1, −2];  W2 = [[1], [2]];  b2 = [0.5]
        </text>
        <text x="20" y="226">
          W_eff = [[2], [5]];  b_eff = −2.5
        </text>
        <text x="20" y="246">
          x = [3, 1]: two layers give h = [6, 1], z_out = 8.5; collapsed: 3(2) + 1(5) − 2.5 = 8.5
        </text>
      </g>
      <text x="20" y="272" fontSize="11.5" fill={quiet}>
        The hand-set XOR weights without ReLU: W_eff = [0, 0], b_eff = 15, so the network outputs 15 for every point.
      </text>
      <text x="20" y="290" fontSize="11.5" fill={quiet}>
        That is Lab 1.3 8a: loss stuck at 0.6931.
      </text>

      <line x1="20" y1="308" x2="740" y2="308" stroke={grid} strokeWidth="1.2" />

      {/* ---------- Bottom row: with ReLU ---------- */}
      <text x="20" y="334" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        WITH RELU
      </text>
      {chain(346, 'ReLU')}
      {/* hinge icon between the layers: flat at 0 for z < 0, then slope 1 */}
      <g fill="none" stroke={accent} strokeWidth="2.2" strokeLinejoin="round">
        <path d="M258 378H285L310 356" />
      </g>

      {bracket(394)}
      {/* cross out the bracket */}
      <path d="M268 398L294 418M294 398L268 418" stroke={accent} strokeWidth="2.6" />
      <text x="281" y="440" textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
        cannot be rewritten as x times one matrix
      </text>

      {/* One-dimensional picture */}
      <g>
        {/* left: straight line */}
        <rect x="60" y="468" width="260" height="110" rx="8" fill={bg} stroke={edge} strokeWidth="1.15" />
        <line x1="76" y1="548" x2="304" y2="548" stroke={grid} strokeWidth="1" />
        <line x1="190" y1="478" x2="190" y2="568" stroke={grid} strokeWidth="1" />
        <path d="M80 566L300 486" fill="none" stroke={accent} strokeWidth="2.4" />
        <text x="190" y="596" textAnchor="middle" fontSize="12" fill={ink}>
          no ReLU: z_out against x is a straight line
        </text>

        {/* right: bent line */}
        <rect x="430" y="468" width="260" height="110" rx="8" fill={bg} stroke={edge} strokeWidth="1.15" />
        <line x1="446" y1="548" x2="674" y2="548" stroke={grid} strokeWidth="1" />
        <line x1="560" y1="478" x2="560" y2="568" stroke={grid} strokeWidth="1" />
        <path d="M450 548H560L670 490" fill="none" stroke={accent} strokeWidth="2.4" strokeLinejoin="round" />
        <circle cx="560" cy="548" r="4.2" fill={bg} stroke={accent} strokeWidth="1.8" />
        <text x="570" y="566" fontSize="11.5" fontFamily={mono} fill={quiet}>
          crease at 0
        </text>
        <text x="560" y="596" textAnchor="middle" fontSize="12" fill={ink}>
          with ReLU: one crease, so not one straight line
        </text>
      </g>
    </svg>
  );
}
