// Ch 6.2, part 4: PagedAttention. Top three states (A alone, fork A -> B, B appends a token) are a schematic of the
// toy cache of Lab 6.2 (53 tokens, 16-token blocks, a pool of 12 blocks drawn; the lab's pool has 64). Bottom right:
// the waste of three layouts (arithmetic on the lengths, paging-waste.csv); bottom left: what vLLM planned on this card
// (server-startup.csv). Numbers come from ch-6-2-04.props.json (data/make-props.py).
import { C, grp, ArrowDefs, halo } from './kit.jsx';

export default function Ch6204Paging({ waste = [], vllm }) {
  const { edge, accent, cat2, cat3, cat4, ink, quiet, bg, surface } = C;
  const H = 668;

  // schematic constants: request A has 53 tokens in blocks of 16 (a pool of 12 drawn; positions scattered on purpose)
  const TOKENS = 53;
  const BLOCK = 16;
  const lastTokens = TOKENS - 3 * BLOCK; // 5
  const posA = [6, 1, 9, 3]; // pool position of A's blocks 0, 1, 2, 3
  const pos4 = 7; // pool position of the copy (block 4)
  const px = (p) => 40 + p * 44;
  const pw = 40;
  const ph = 28;

  const pool = (y, boxes, opts = {}) => (
    <g>
      {Array.from({ length: 12 }, (_, p) => {
        const b = boxes.find((q) => q.pos === p);
        return (
          <g key={p}>
            <rect
              x={px(p)}
              y={y}
              width={pw}
              height={ph}
              rx="3"
              fill={b ? (b.dark ? accent : cat4) : bg}
              stroke={b ? ink : edge}
              strokeWidth={b && b.count > 1 ? 2.6 : 1.2}
              strokeDasharray={b ? undefined : '3 2.5'}
            />
            {b && (
              <text x={px(p) + pw / 2} y={y + 19} textAnchor="middle" fontSize="13" fontWeight="700" fill={b.dark ? bg : ink}>
                {b.n}
              </text>
            )}
            {b && opts.counts && (
              <text x={px(p) + pw / 2} y={y - 5} textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>
                {`×${b.count}`}
              </text>
            )}
          </g>
        );
      })}
    </g>
  );

  const aBoxes = (count) => posA.map((p, i) => ({ pos: p, n: i, count: count[i] }));
  const table = (x, y, rows, title = 'page tables') => (
    <g>
      <rect x={x} y={y} width="150" height={22 + rows.length * 17} rx="5" fill={surface} stroke={edge} strokeWidth="1.1" />
      <text x={x + 10} y={y + 16} fontSize="11.5" fontWeight="700" fill={ink}>
        {title}
      </text>
      {rows.map((r, i) => (
        <text key={r} x={x + 10} y={y + 33 + i * 17} fontSize="12" fill={ink}>
          {r}
        </text>
      ))}
    </g>
  );

  // waste chart
  const wl = 408;
  const wscale = (v) => (v / 100) * 230;
  const wasteLabels = ['strip of 2,048 tokens', 'strip of prompt + 512', 'paged, 16-token blocks', 'paged, 64-token blocks'];

  return (
    <svg
      viewBox={`0 0 760 ${H}`}
      role="img"
      aria-label={`PagedAttention. Schematic: a request A of ${TOKENS} tokens is cut into blocks of ${BLOCK} tokens, three full and one of ${lastTokens}; its page table is [0, 1, 2, 3] and the physical blocks can sit anywhere in a pool. Forking A into B copies no data: B's page table is [0, 1, 2, 3], the same physical blocks, each with reference count 2. When B appends a token, block 3 is copied into block 4: B's table is [0, 1, 2, 4], counts [2, 2, 2, 1] and 1 for block 4, so 5 blocks are in use instead of 8 without sharing. vLLM on this card planned ${vllm.blockSize}-token blocks times ${grp(vllm.blocks)} blocks, ${grp(vllm.tokens)} tokens, ${vllm.gib} GiB of KV cache. Memory wasted, arithmetic on the lengths: ${waste.map((w, i) => `${wasteLabels[i]} ${w.wastedPct.toFixed(1)} percent`).join(', ')}`}
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="24" fontSize="15" fontWeight="600" fill={ink}>
        PagedAttention: blocks, page tables, sharing
      </text>

      {/* state 1 */}
      <text x="20" y="48" fontSize="13" fontWeight="700" fill={ink}>
        {`1 · request A: ${TOKENS} tokens in logical order, blocks of ${BLOCK}`}
      </text>
      {[0, 1, 2, 3].map((i) => {
        const x = 40 + i * 106;
        const filled = i < 3 ? 104 : (lastTokens / BLOCK) * 104;
        return (
          <g key={i}>
            <rect x={x} y="56" width="104" height="30" fill={bg} stroke={ink} strokeWidth="1.2" strokeDasharray={i === 3 ? '4 3' : undefined} />
            <rect x={x} y="56" width={filled} height="30" fill={cat4} stroke={ink} strokeWidth="1.2" />
            <text x={x + 52} y="69" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink} {...halo}>
              {`logical ${i}`}
            </text>
            <text x={x + 52} y="82" textAnchor="middle" fontSize="11.5" fill={ink} {...halo}>
              {`${i < 3 ? BLOCK : lastTokens} tokens`}
            </text>
            <path d={`M${x + 52} 86L${px(posA[i]) + pw / 2} 124`} stroke={edge} strokeWidth="1" strokeDasharray="3 2.5" fill="none" markerEnd="url(#arrow)" />
          </g>
        );
      })}
      {pool(124, aBoxes([1, 1, 1, 1]))}
      {table(590, 60, ['A: [0, 1, 2, 3]'], 'page table')}
      {['number = block number', 'positions scattered', 'for illustration; 12', "blocks drawn, the lab's", 'pool has 64'].map((t, i) => (
        <text key={t} x="590" y={118 + i * 14} fontSize="11.5" fill={quiet}>
          {t}
        </text>
      ))}

      {/* state 2 */}
      <text x="20" y="190" fontSize="13" fontWeight="700" fill={ink}>
        2 · fork A → B: nothing is copied, each shared block counts 2 (×n)
      </text>
      {pool(214, aBoxes([2, 2, 2, 2]), { counts: true })}
      {table(590, 196, ['A: [0, 1, 2, 3]', 'B: [0, 1, 2, 3]'])}

      {/* state 3 */}
      <text x="20" y="286" fontSize="13" fontWeight="700" fill={ink}>
        3 · B appends a token: block 3 is shared, so it is copied into block 4 first
      </text>
      {pool(312, [...aBoxes([2, 2, 2, 1]), { pos: pos4, n: 4, count: 1, dark: true }], { counts: true })}
      <path d={`M${px(posA[3]) + pw / 2} ${312 + ph + 3}Q${(px(posA[3]) + px(pos4)) / 2 + pw / 2} ${312 + ph + 34} ${px(pos4) + pw / 2} ${312 + ph + 5}`} stroke={ink} strokeWidth="1.5" fill="none" markerEnd="url(#arrow)" />
      <text x={(px(posA[3]) + px(pos4)) / 2 + pw / 2} y={312 + ph + 44} textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink} {...halo}>
        copy, then B writes
      </text>
      {table(590, 294, ['A: [0, 1, 2, 3]', 'B: [0, 1, 2, 4]'])}
      <text x="20" y="402" fontSize="12.5" fontWeight="700" fill={ink}>
        blocks in use: 5 (8 without sharing); counts [2, 2, 2, 1] and 1 on block 4
      </text>

      {/* bottom left: vLLM plan */}
      <rect x="20" y="428" width="340" height="190" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
      <text x="32" y="450" fontSize="13.5" fontWeight="700" fill={ink}>
        vLLM 0.34.0 on this card
      </text>
      <text x="32" y="474" fontSize="12.5" fill={ink}>
        {`block ${vllm.blockSize} tokens × ${grp(vllm.blocks)} blocks`}
      </text>
      <text x="32" y="493" fontSize="12.5" fill={ink}>
        {`= ${grp(vllm.tokens)} tokens`}
      </text>
      <text x="32" y="512" fontSize="12.5" fontWeight="700" fill={ink}>
        {`= ${vllm.gib.toFixed(2)} GiB of KV cache`}
      </text>
      <text x="32" y="531" fontSize="11.5" fill={quiet}>
        {`(${grp(vllm.tokens)} × ${grp(vllm.kvPerToken)} B per token)`}
      </text>
      {Array.from({ length: 24 }, (_, i) => (
        <rect key={i} x={32 + (i % 12) * 26} y={546 + Math.floor(i / 12) * 24} width="22" height="20" rx="2" fill={i < 17 ? cat4 : bg} stroke={edge} strokeWidth="1" strokeDasharray={i < 17 ? undefined : '2 2'} />
      ))}
      <text x="32" y="606" fontSize="11.5" fill={quiet}>
        schematic: a few blocks of the pool
      </text>

      {/* bottom right: waste */}
      <text x={wl - 12} y="450" fontSize="13.5" fontWeight="700" fill={ink}>
        cache memory wasted, 32 mixed requests
      </text>
      <text x={wl - 12} y="466" fontSize="11.5" fill={quiet}>
        arithmetic on the lengths, not a measurement
      </text>
      {waste.map((w, i) => {
        const y = 480 + i * 34;
        const paged = i >= 2;
        return (
          <g key={w.layout}>
            <text x={wl} y={y + 10} fontSize="11.5" fill={ink}>
              {wasteLabels[i]}
            </text>
            <rect x={wl} y={y + 15} width={Math.max(wscale(w.wastedPct), 1.5)} height="12" fill={paged ? cat3 : accent} stroke={ink} strokeWidth="1" />
            <text x={wl + Math.max(wscale(w.wastedPct), 1.5) + 6} y={y + 26} fontSize="12" fontWeight="700" fill={ink}>
              {`${w.wastedPct.toFixed(1)} %`}
            </text>
          </g>
        );
      })}
      <text x={wl - 12} y="630" fontSize="11.5" fill={quiet}>
        the 0.0 % is because every length in this mix
      </text>
      <text x={wl - 12} y="644" fontSize="11.5" fill={quiet}>
        is a multiple of 16
      </text>
    </svg>
  );
}
