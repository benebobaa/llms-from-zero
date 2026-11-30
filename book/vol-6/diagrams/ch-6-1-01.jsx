// Ch 6.1 at a glance. Every number comes from ch-6-1-01.props.json (data/make-props.py, from data/models.json and
// the Lab 6.1 CSVs, RTX 3060, float16).
import { C, mono, grp, Pill, ArrowDefs } from './kit.jsx';

export default function Ch6101AtAGlance({ facts }) {
  const { edge, accent, ink, quiet, bg, surface } = C;
  const f = facts;
  const kib = f.kvPerToken / 1024;

  const pre = { x: 155, w: 230 };
  const dec = { x: 415, w: 250 };
  const top = 100;
  const bottom = 272;
  const kvTop = 322;

  const lines = (x, ys, items) =>
    items.map((t, i) => (
      <text key={t} x={x} y={ys + i * 18} fontSize="12" fontWeight={t.bold ? '600' : '400'} fill={t.dim ? quiet : ink}>
        {t.text}
      </text>
    ));
  const L = (text, o = {}) => ({ text, ...o });

  return (
    <svg
      viewBox="0 0 760 506"
      role="img"
      aria-label={`Ch 6.1 at a glance: a request is one compute-bound prefill over the P prompt tokens, which fills the KV cache and takes ${f.ttft4096Ms} ms at P = 4,096, then decode steps, each one token that reads all the weights and the whole cache and appends ${grp(f.kvPerToken)} bytes to it. A decode step is memory-bound: ceiling ${f.ceilingMs} ms, ${f.ceilingTokPerS} tokens per second, measured loop ${f.decodeMedianMs.toFixed(1)} ms, ${f.decodeTokPerS} tokens per second. The decode step repeats n minus 1 times. TTFT spans the prefill and TPOT one decode step. The KV cache has shape batch, kv_heads, tokens, head_dim per layer for K and V, and costs 2 times layers times kv_heads times head_dim times bytes times tokens`}
      fontSize="13"
    >
      <ArrowDefs />

      <text x="20" y="24" fontSize="15" fontWeight="600" fill={ink}>
        Ch 6.1 at a glance: one prefill, then decode steps that reread a growing cache
      </text>

      {/* TTFT / TPOT brackets */}
      <g fill="none" stroke={edge} strokeWidth="1.3">
        <path d={`M${pre.x} 58V52H${pre.x + pre.w}V58`} />
        <path d={`M${dec.x} 58V52H${dec.x + dec.w}V58`} />
      </g>
      <text x={pre.x + pre.w / 2} y="46" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        TTFT, time to first token
      </text>
      <text x={dec.x + dec.w / 2} y="46" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        TPOT, time per output token
      </text>

      {/* loop arrow on the decode step */}
      <path d={`M${dec.x + 30} ${top}C${dec.x + 30} 66 ${dec.x + dec.w - 30} 66 ${dec.x + dec.w - 30} ${top - 2}`} fill="none" stroke={accent} strokeWidth="1.6" markerEnd="url(#arrow-dark)" />
      <text x={dec.x + dec.w / 2} y="68" textAnchor="middle" fontSize="12" fontWeight="600" fontFamily={mono} fill={ink}>
        × (n − 1)
      </text>
      <Pill x={dec.x + dec.w - 14} y={60} w={52} h={20} text="part 1" size={11} />

      {/* prompt */}
      <rect x="20" y="146" width="110" height="80" rx="8" fill={bg} stroke={edge} strokeWidth="1.25" />
      <text x="75" y="182" textAnchor="middle" fontSize="13" fontWeight="600" fill={ink}>
        Prompt
      </text>
      <text x="75" y="200" textAnchor="middle" fontSize="12" fill={quiet}>
        P tokens
      </text>

      {/* arrows along the strip */}
      <g fill="none" stroke={edge} strokeWidth="1.5">
        <path d="M130 186H153" markerEnd="url(#arrow)" />
        <path d={`M${pre.x + pre.w} 186H${dec.x - 2}`} markerEnd="url(#arrow)" />
        <path d={`M${dec.x + dec.w} 186H${dec.x + dec.w + 24}`} markerEnd="url(#arrow)" />
      </g>
      <text x={dec.x + dec.w + 28} y="184" fontSize="12" fill={ink}>
        next
      </text>
      <text x={dec.x + dec.w + 28} y="198" fontSize="12" fill={ink}>
        token
      </text>

      {/* prefill */}
      <rect x={pre.x} y={top} width={pre.w} height={bottom - top} rx="8" fill={surface} stroke={accent} strokeWidth="1.9" />
      <text x={pre.x + 14} y={top + 24} fontSize="14" fontWeight="600" fill={ink}>
        Prefill
      </text>
      {lines(pre.x + 14, top + 46, [
        L('one parallel pass over P tokens'),
        L('fills the cache'),
        L('compute-bound', { bold: true }),
        L(`measured TTFT ${f.ttft4096Ms.toFixed(2)} ms`, { dim: true }),
        L('at P = 4,096', { dim: true }),
      ])}
      <Pill x={pre.x + 14} y={bottom - 30} w={52} h={20} text="part 2" size={11} />
      <Pill x={pre.x + 74} y={bottom - 30} w={52} h={20} text="part 6" size={11} />

      {/* decode step */}
      <rect x={dec.x} y={top} width={dec.w} height={bottom - top} rx="8" fill={surface} stroke={accent} strokeWidth="1.9" />
      <text x={dec.x + 14} y={top + 24} fontSize="14" fontWeight="600" fill={ink}>
        Decode step
      </text>
      {lines(dec.x + 14, top + 46, [
        L('one token; reads all weights + the cache'),
        L(`appends ${kib} KiB to the cache`),
        L('memory-bound', { bold: true }),
        L(`ceiling ${f.ceilingMs.toFixed(2)} ms = ${f.ceilingTokPerS} tokens/s`, { dim: true }),
        L(`measured loop ${f.decodeMedianMs.toFixed(1)} ms, ${f.decodeTokPerS} tokens/s`, { dim: true }),
      ])}
      <Pill x={dec.x + 14} y={bottom - 30} w={52} h={20} text="part 2" size={11} />
      <Pill x={dec.x + 74} y={bottom - 30} w={52} h={20} text="part 5" size={11} />
      <Pill x={dec.x + 134} y={bottom - 30} w={52} h={20} text="part 7" size={11} />

      {/* arrows between the strip and the cache */}
      <g fill="none" stroke={accent} strokeWidth="1.6">
        <path d={`M${pre.x + 60} ${bottom + 2}V${kvTop - 3}`} markerEnd="url(#arrow-dark)" />
        <path d={`M${dec.x + 60} ${kvTop - 1}V${bottom + 4}`} markerEnd="url(#arrow-dark)" />
        <path d={`M${dec.x + 190} ${bottom + 2}V${kvTop - 3}`} markerEnd="url(#arrow-dark)" />
      </g>
      <text x={pre.x + 68} y={bottom + 28} fontSize="12" fill={ink}>
        writes P rows
      </text>
      <text x={dec.x + 52} y={bottom + 28} textAnchor="end" fontSize="12" fill={ink}>
        reads all
      </text>
      <text x={dec.x + 198} y={bottom + 28} fontSize="12" fill={ink}>
        appends one
      </text>

      {/* KV cache */}
      <rect x="20" y={kvTop} width="720" height="128" rx="10" fill={bg} stroke={edge} strokeWidth="1.25" />
      <text x="36" y={kvTop + 26} fontSize="14" fontWeight="600" fill={ink}>
        KV cache
      </text>
      <Pill x={116} y={kvTop + 10} w={52} h={20} text="part 3" size={11} />
      <Pill x={176} y={kvTop + 10} w={52} h={20} text="part 4" size={11} />
      <Pill x={236} y={kvTop + 10} w={52} h={20} text="part 8" size={11} />
      <text x="36" y={kvTop + 54} fontSize="12" fill={ink}>
        per layer, one K and one V tensor, each shaped
      </text>
      <text x="36" y={kvTop + 74} fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
        [batch, kv_heads, tokens, head_dim]
      </text>
      <text x="36" y={kvTop + 98} fontSize="12" fill={quiet}>
        keys and values never change once computed, so they are kept
      </text>
      <text x="36" y={kvTop + 116} fontSize="12" fill={quiet}>
        {`${f.layers} layers, ${f.kvHeads} key-value heads, head size ${f.headDim}`}
      </text>
      <line x1="428" y1={kvTop + 14} x2="428" y2={kvTop + 114} stroke={C.grid} strokeWidth="1" />
      <text x="446" y={kvTop + 30} fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        BYTES PER SEQUENCE
      </text>
      <text x="446" y={kvTop + 56} fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
        2 × layers × kv_heads
      </text>
      <text x="446" y={kvTop + 74} fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
        {'× head_dim × bytes × tokens'}
      </text>
      <text x="446" y={kvTop + 100} fontSize="12.5" fontWeight="600" fill={ink}>
        {grp(f.kvPerToken)} B per token
      </text>
      <text x="446" y={kvTop + 117} fontSize="12" fill={quiet}>
        for this model, in 16 bits
      </text>

      <text x="20" y="480" fontSize="11.5" fill={quiet}>
        parts: 1 the loop · 2 prefill and decode · 3 what is cached · 4 bytes of the cache · 5 time per token
      </text>
      <text x="20" y="496" fontSize="11.5" fill={quiet}>
        6 the first token · 7 decode against the ceiling · 8 where memory runs out. RTX 3060, float16, Lab 6.1.
      </text>
    </svg>
  );
}
