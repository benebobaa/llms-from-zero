// KV cache layout with shapes. Numbers come from ch-6-1-04.props.json (data/make-props.py, from data/models.json and
// data/lab-6-1-kvcache/kv-bytes.csv). The drawing is schematic: the cache's length T is not to scale.
import { C, mono, grp, Pill, ArrowDefs } from './kit.jsx';

export default function Ch6104CacheLayout({ model, example }) {
  const { edge, grid, accent, cat2, cat4, ink, quiet, bg, surface } = C;
  const m = model;
  const group = m.qHeads / m.kvHeads;

  // ---- band 1: layer stack and the two tensors of one layer ----
  const slabY = (i) => 66 + i * 4.8;
  const pulled = 13;

  // ---- band 2: grouped-query attention ----
  const gTop = 292;

  const factors = [
    ['2', 'key and value'],
    ['L', `${m.layers} layers`],
    ['H_kv', `${m.kvHeads} key-value heads`],
    ['d_head', `${m.headDim} numbers per head`],
    ['b', '2 bytes (16-bit)'],
    ['T', 'tokens in the sequence'],
    ['B', 'sequences in the batch'],
  ];

  const tensor = (x, y, label, shape) => (
    <g>
      {[0, 1].map((h) => (
        <rect key={h} x={x} y={y + h * 22} width="220" height="22" fill={h === 0 ? cat4 : bg} stroke={ink} strokeWidth="1.2" />
      ))}
      <text x={x + 8} y={y + 15} fontSize="12" fill={ink}>
        kv head 0
      </text>
      <text x={x + 8} y={y + 37} fontSize="12" fill={ink}>
        kv head 1
      </text>
      <rect x={x + 220} y={y} width="18" height="44" fill={accent} stroke={ink} strokeWidth="1.2" />
      <text x={x - 8} y={y + 28} textAnchor="end" fontSize="15" fontWeight="600" fill={ink}>
        {label}
      </text>
      {shape.map((t, i) => (
        <text key={t} x={x} y={y + 62 + i * 16} fontSize="12" fontFamily={mono} fill={ink}>
          {t}
        </text>
      ))}
    </g>
  );

  return (
    <svg
      viewBox="0 0 760 552"
      role="img"
      aria-label={`KV cache layout with shapes. The model has ${m.layers} layers; each layer holds two tensors, K and V, shaped batch, kv_heads, tokens, head_dim, here 1, ${m.kvHeads}, T, ${m.headDim}. A decode step appends one new row on the tokens axis. Grouped-query attention: the new token's query has ${m.qHeads} heads that share ${m.kvHeads} key-value heads, ${group} query heads per group. The cache size is 2 times L times H_kv times d_head times b times T times B, which is ${grp(m.kvPerToken)} bytes per token for this model; with ${m.qHeads} key-value heads it would be ${grp(m.kvPerTokenMha)} bytes per token, ${m.kvRatio} times more, a formula and not a run. For T = ${grp(example.tokens)} and B = ${example.batch} the cache is ${grp(example.bytes)} bytes, ${example.mib} MiB, measured equal to the formula`}
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        The cache: two tensors per layer, one row added per token
      </text>

      {/* layer stack */}
      <text x="20" y="52" fontSize="12" fontWeight="600" fill={ink}>
        {`${m.layers} layers`}
      </text>
      {Array.from({ length: m.layers }, (_, i) => (
        <rect
          key={i}
          x={i === pulled ? 56 : 26}
          y={slabY(i)}
          width="96"
          height="3.8"
          fill={i === pulled ? accent : cat4}
          stroke={i === pulled ? accent : edge}
          strokeWidth="0.5"
        />
      ))}
      <text x="26" y={slabY(m.layers) + 14} fontSize="11.5" fill={quiet}>
        each layer owns its own K and V
      </text>
      <path d={`M${56 + 96 + 4} ${slabY(pulled) + 2}H236`} fill="none" stroke={edge} strokeWidth="1.3" markerEnd="url(#arrow)" />

      {/* K and V of one layer */}
      {tensor(260, 70, 'K', ['[batch, kv_heads, tokens, head_dim]', `= [1, ${m.kvHeads}, T, ${m.headDim}]`])}
      {tensor(260, 160, 'V', ['same shape'])}
      <text x="260" y="62" fontSize="11.5" fill={quiet}>
        tokens T, growing to the right →
      </text>
      <text x="560" y="96" fontSize="12" fontWeight="600" fill={ink}>
        the darker edge
      </text>
      <text x="560" y="112" fontSize="12" fill={ink}>
        is the newest row:
      </text>
      <text x="560" y="128" fontSize="12" fill={ink}>
        one new row per
      </text>
      <text x="560" y="144" fontSize="12" fill={ink}>
        decode step
      </text>
      <path d="M552 92H532" fill="none" stroke={accent} strokeWidth="1.6" markerEnd="url(#arrow-dark)" />
      <text x="560" y="186" fontSize="11.5" fill={quiet}>
        batch, kv_heads and head_dim
      </text>
      <text x="560" y="201" fontSize="11.5" fill={quiet}>
        stay fixed; only tokens grows
      </text>

      <line x1="20" y1="262" x2="740" y2="262" stroke={grid} strokeWidth="1" />

      {/* grouped-query attention */}
      <text x="20" y="284" fontSize="13" fontWeight="600" fill={ink}>
        One attention step in one layer
      </text>
      <text x="26" y={gTop + 18} fontSize="11.5" fill={quiet}>
        {`new token's q: [1, ${m.qHeads}, 1, ${m.headDim}]`}
      </text>
      {[0, 1].map((g) => (
        <g key={g}>
          {Array.from({ length: group }, (_, k) => (
            <rect key={k} x={28 + k * 28} y={gTop + 28 + g * 40} width="22" height="26" fill={cat2} stroke={ink} strokeWidth="1" />
          ))}
          <path d={`M${28 + group * 28 + 2} ${gTop + 41 + g * 40}H260`} fill="none" stroke={edge} strokeWidth="1.3" markerEnd="url(#arrow)" />
          <rect x="262" y={gTop + 28 + g * 40} width="112" height="26" fill={g === 0 ? cat4 : bg} stroke={ink} strokeWidth="1.2" />
          <text x="318" y={gTop + 45 + g * 40} textAnchor="middle" fontSize="12" fill={ink}>
            {`K, V head ${g}`}
          </text>
        </g>
      ))}
      <text x="26" y={gTop + 114} fontSize="12" fontWeight="600" fill={ink}>
        grouped-query attention:
      </text>
      <text x="26" y={gTop + 130} fontSize="12" fill={ink}>
        {`${m.qHeads} query heads, ${m.kvHeads} key-value heads,`}
      </text>
      <text x="26" y={gTop + 146} fontSize="12" fill={ink}>
        {`${group} per group; the cache holds only the ${m.kvHeads}`}
      </text>

      {/* formula */}
      <rect x="410" y="272" width="330" height="214" rx="10" fill={surface} stroke={edge} strokeWidth="1.25" />
      <text x="426" y="296" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        BYTES OF THE CACHE
      </text>
      <text x="426" y="320" fontSize="13" fontFamily={mono} fontWeight="600" fill={ink}>
        2 × L × H_kv × d_head × b × T × B
      </text>
      {factors.map(([k, v], i) => (
        <g key={k}>
          <text x="432" y={342 + i * 15} fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
            {k}
          </text>
          <text x="500" y={342 + i * 15} fontSize="11.5" fill={ink}>
            {`= ${v}`}
          </text>
        </g>
      ))}
      <text x="426" y="462" fontSize="13" fontWeight="600" fill={ink}>
        {`${grp(m.kvPerToken)} B per token`}
      </text>
      <Pill x={654} y={448} w={72} h={20} text="measured" style="solid" size={11} />

      <rect x="20" y="460" width="372" height="26" rx="6" fill={bg} stroke={edge} strokeWidth="1.1" strokeDasharray="5 3" />
      <text x="30" y="477" fontSize="12" fill={ink}>
        {`${m.qHeads} key-value heads: ${grp(m.kvPerTokenMha)} B per token (formula, ${m.kvRatio} ×)`}
      </text>

      <text x="20" y="512" fontSize="12.5" fontWeight="600" fill={ink}>
        {`T = ${grp(example.tokens)}, B = ${example.batch}: ${grp(example.bytes)} B = ${example.mib} MiB (measured = formula, kv-bytes.csv)`}
      </text>
      <text x="20" y="530" fontSize="11.5" fill={quiet}>
        Note: each key was rotated by its own position before it was cached. Tensors are schematic; T is not to scale.
      </text>
    </svg>
  );
}
