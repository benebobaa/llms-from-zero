export default function Ch1305MatmulShapes() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const muted = 'var(--cds-chart-muted)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // A tensor is a rectangle: width ~ last dimension, height ~ first dimension.
  // `inner: 'top'` / `inner: 'left'` draws that edge heavy: the shared inner dimension of an `@`.
  const Tensor = ({ cx, cy, w, h, name, shape, inner, labelY, solid = true }) => (
    <g>
      <rect
        x={cx - w / 2}
        y={cy - h / 2}
        width={w}
        height={h}
        fill={solid ? surface : bg}
        stroke={edge}
        strokeWidth="1.3"
      />
      {inner === 'top' && (
        <line x1={cx - w / 2} y1={cy - h / 2} x2={cx + w / 2} y2={cy - h / 2} stroke={accent} strokeWidth="4" />
      )}
      {inner === 'left' && (
        <line x1={cx - w / 2} y1={cy - h / 2} x2={cx - w / 2} y2={cy + h / 2} stroke={accent} strokeWidth="4" />
      )}
      <text x={cx} y={labelY} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        {name}
      </text>
      <text x={cx} y={labelY + 16} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        {shape}
      </text>
    </g>
  );

  const Op = ({ x, y, t, size = 18 }) => (
    <text x={x} y={y + 6} textAnchor="middle" fontSize={size} fontWeight="600" fill={ink}>
      {t}
    </text>
  );

  const Inner = ({ x, y, t }) => (
    <text x={x} y={y} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
      {t}
    </text>
  );

  // Panel A geometry: column unit 18 px, row unit 9 px.
  const ay = 124;
  const aLabel = 184;
  // Panel B geometry: 1 px = 32 units of 768 / 3072; the batch and sequence height is symbolic.
  const by = 410;
  const bLabel = 480;

  const rows = [
    { net: '2 → 2 → 1 (XOR)', a: '6', b: '3', t: '9' },
    { net: '2 → 32 → 1 (spirals)', a: '96', b: '33', t: '129' },
    { net: '512 → 2048 → 512 (benchmark)', a: '1,050,624', b: '1,049,088', t: '2,099,712' },
    { net: '768 → 3072 → 768 (GPT-2 small MLP)', a: '2,362,368', b: '2,360,064', t: '4,722,432' },
  ];
  const colA = 470;
  const colB = 600;
  const colT = 736;

  return (
    <svg
      viewBox="0 0 760 772"
      role="img"
      aria-label="A layer as a matrix multiply with tensor shapes. Panel A: the XOR batch X of shape 8 by 2 times W of shape 2 by 2, plus bias, ReLU, times W2 of shape 2 by 1, gives logits 8 by 1, with 9 parameters. Panel B: one GPT-2 small MLP block, batch by seq by 768 times 768 by 3072, GELU, then 3072 by 768, with 4,722,432 parameters. The shared inner dimension of every matmul matches"
      fontSize="13"
    >
      <defs>
        <marker
          id="mm-arrow"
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
        A layer is one matrix multiply: follow the shapes
      </text>

      {/* ---------- Panel A: XOR ---------- */}
      <text x="20" y="56" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        A · XOR, THE BATCH OF ALL 8 POINTS
      </text>

      <Tensor cx={56} cy={ay} w={36} h={72} name="X" shape="[8, 2]" labelY={aLabel} inner="top" />
      <Op x={98} y={ay} t="@" />
      <Inner x={98} y={ay - 52} t="2 = 2" />
      <Tensor cx={140} cy={ay} w={36} h={18} name="W" shape="[2, 2]" labelY={aLabel} inner="left" />
      <Op x={182} y={ay} t="=" />
      <Tensor cx={224} cy={ay} w={36} h={72} name="X@W" shape="[8, 2]" labelY={aLabel} />
      <Op x={266} y={ay} t="+" />

      {/* bias b [2]: one row, repeated down the batch (broadcast) */}
      <g>
        {Array.from({ length: 8 }, (_, i) => (
          <rect
            key={`bb-${ay - 36 + i * 9}`}
            x={290}
            y={ay - 36 + i * 9}
            width="36"
            height="9"
            fill={i === 0 ? surface : bg}
            stroke={i === 0 ? edge : muted}
            strokeWidth={i === 0 ? 1.3 : 1}
            strokeDasharray={i === 0 ? undefined : '3 2'}
          />
        ))}
        <text x="308" y={aLabel} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
          b
        </text>
        <text x="308" y={aLabel + 16} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          [2]
        </text>
        <text x="308" y={aLabel + 32} textAnchor="middle" fontSize="11.5" fill={quiet}>
          broadcast
        </text>
      </g>

      <path d="M338 124H416" stroke={edge} strokeWidth="1.5" markerEnd="url(#mm-arrow)" />
      <text x="377" y="114" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
        ReLU
      </text>
      <Tensor cx={452} cy={ay} w={36} h={72} name="H" shape="[8, 2]" labelY={aLabel} inner="top" />
      <Op x={494} y={ay} t="@" />
      <Inner x={494} y={ay - 52} t="2 = 2" />
      <Tensor cx={536} cy={ay} w={18} h={18} name="W2" shape="[2, 1]" labelY={aLabel} inner="left" />
      <Op x={574} y={ay} t="+" />
      <Tensor cx={612} cy={ay} w={18} h={9} name="b2" shape="[1]" labelY={aLabel} />
      <Op x={650} y={ay} t="=" />
      <Tensor cx={696} cy={ay} w={18} h={72} name="logits" shape="[8, 1]" labelY={aLabel} />

      {/* parameter counts under panel A */}
      <g fontFamily={mono} fontSize="11.5" fill={ink}>
        <text x="224" y="238" textAnchor="middle">
          layer 1: (2 + 1) × 2 = 6
        </text>
        <text x="575" y="238" textAnchor="middle">
          layer 2: (2 + 1) × 1 = 3
        </text>
        <text x="400" y="258" textAnchor="middle" fontWeight="700">
          total 9 parameters
        </text>
      </g>
      <text x="20" y="284" fontSize="11.5" fill={quiet}>
        nn.Linear stores weight as [out, in]: fc1.weight [2, 2], fc2.weight [1, 2].
      </text>
      <text x="20" y="300" fontSize="11.5" fill={quiet}>
        It computes x @ weight.T + bias, the same product as above.
      </text>

      <line x1="20" y1="316" x2="740" y2="316" stroke={grid} strokeWidth="1.2" />

      {/* ---------- Panel B: GPT-2 small MLP ---------- */}
      <text x="20" y="340" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        B · ONE GPT-2 SMALL MLP BLOCK (BATCH AND SEQ STAY SYMBOLIC)
      </text>

      <Tensor cx={70} cy={by} w={24} h={28} name="X" shape="[batch, seq, 768]" labelY={bLabel} inner="top" />
      <Op x={142} y={by} t="@" />
      <Inner x={124} y={by - 26} t="768 = 768" />
      <Tensor cx={215} cy={by} w={96} h={24} name="W" shape="[768, 3072]" labelY={bLabel} inner="left" />
      <Op x={305} y={by} t="=" />
      <Tensor cx={395} cy={by} w={96} h={28} name="hidden" shape="[batch, seq, 3072]" labelY={bLabel} inner="top" />
      <text x="490" y={by - 12} textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
        GELU
      </text>
      <Op x={490} y={by} t="@" />
      <Inner x={490} y={by - 38} t="3072 = 3072" />
      <Tensor cx={550} cy={by} w={24} h={96} name="W" shape="[3072, 768]" labelY={bLabel} inner="left" />
      <Op x={618} y={by} t="=" />
      <Tensor cx={685} cy={by} w={24} h={28} name="out" shape="[batch, seq, 768]" labelY={bLabel} />

      <g fontFamily={mono} fontSize="11.5" fill={ink}>
        <text x="215" y="526" textAnchor="middle" fill={quiet}>
          layer 1 parameters
        </text>
        <text x="215" y="544" textAnchor="middle">
          (768 + 1) × 3072 = 2,362,368
        </text>
        <text x="550" y="526" textAnchor="middle" fill={quiet}>
          layer 2 parameters
        </text>
        <text x="550" y="544" textAnchor="middle">
          (3072 + 1) × 768 = 2,360,064
        </text>
        <text x="383" y="572" textAnchor="middle" fontWeight="700">
          total 4,722,432 parameters
        </text>
      </g>

      {/* ---------- Parameter table ---------- */}
      <rect x="20" y="590" width="720" height="166" rx="8" fill={surface} stroke={edge} strokeWidth="1.15" />
      <g fontSize="11.5" fontFamily={mono} fontWeight="600" fill={quiet}>
        <text x="36" y="614">NETWORK</text>
        <text x={colA} y="614" textAnchor="end">LAYER 1</text>
        <text x={colB} y="614" textAnchor="end">LAYER 2</text>
        <text x={colT} y="614" textAnchor="end">TOTAL</text>
      </g>
      <line x1="36" y1="622" x2="724" y2="622" stroke={edge} strokeWidth="1" />
      {rows.map((r, i) => (
        <g key={r.net} fill={ink} fontSize="12">
          <text x="36" y={646 + i * 22}>{r.net}</text>
          <text x={colA} y={646 + i * 22} textAnchor="end" fontFamily={mono}>{r.a}</text>
          <text x={colB} y={646 + i * 22} textAnchor="end" fontFamily={mono}>{r.b}</text>
          <text x={colT} y={646 + i * 22} textAnchor="end" fontFamily={mono} fontWeight="700">{r.t}</text>
        </g>
      ))}
      <text x="36" y="742" fontSize="11.5" fill={quiet}>
        Heavy edges mark the inner dimension that must match at every @; a layer has (inputs + 1) × outputs parameters.
      </text>
    </svg>
  );
}
