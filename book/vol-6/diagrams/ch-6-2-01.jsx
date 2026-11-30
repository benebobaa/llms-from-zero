// Ch 6.2 at a glance. Numbers come from ch-6-2-01.props.json (data/make-props.py, from data/lab-6-2-batching/*.csv and
// data/models.json; RTX 3060, float16, vLLM 0.34.0). The blocks and the page table are a schematic.
import { C, grp, Pill, ArrowDefs } from './kit.jsx';

export default function Ch6201AtAGlance({ weightReadMs, oneUserTokPerS, users64, users64TokPerS, continuousOverWaves }) {
  const { edge, accent, ink, quiet, bg, surface } = C;
  const owner = ['A', 'A', 'B', 'A', 'C', 'B', 'C', 'C', 'A', 'B', 'C', '', '', '', '', '', '', ''];
  const cols = 14;
  const cell = 17;
  const gx = 36;
  const gy = 258;
  const fills = { A: accent, B: 'var(--cds-chart-categorical-3)', C: 'var(--cds-chart-categorical-4)' };
  const cells = [];
  for (let i = 0; i < cols * 3; i++) {
    const o = i < 11 ? owner[i] : '';
    cells.push(
      <g key={i}>
        <rect x={gx + (i % cols) * cell} y={gy + Math.floor(i / cols) * cell} width={cell - 2} height={cell - 2} rx="2" fill={o ? fills[o] : bg} stroke={edge} strokeWidth="1" strokeDasharray={o ? undefined : '2 2'} />
        {o && (
          <text x={gx + (i % cols) * cell + (cell - 2) / 2} y={gy + Math.floor(i / cols) * cell + 12} textAnchor="middle" fontSize="11.5" fontWeight="700" fill={o === 'A' ? bg : ink}>
            {o}
          </text>
        )}
      </g>
    );
  }

  return (
    <svg
      viewBox="0 0 760 452"
      role="img"
      aria-label={`Ch 6.2 at a glance: a waiting queue feeds a scheduler. Every step the scheduler decodes one token of every running request, then adds a chunk of a waiting prompt up to the token budget, and admits a request when the cache pool has free blocks. The GPU step reads the weights once for all tokens in the step, ${weightReadMs.toFixed(2)} ms, and streams tokens out; running requests stay in the set. The KV cache pool is a grid of equal blocks with a page table per request and a prefix cache that reuses blocks by the hash of the first blocks. Measured on an RTX 3060: 1 user ${oneUserTokPerS} tokens per second, ${users64} users ${grp(users64TokPerS)} tokens per second, continuous batching ${continuousOverWaves} times the throughput of waves. Batching sets throughput, scheduling sets latency, the block layout of the cache sets capacity`}
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="24" fontSize="15" fontWeight="600" fill={ink}>
        Ch 6.2 at a glance: many requests become one stream of steps
      </text>

      {/* loop back */}
      <path d="M635 68V52H350V68" fill="none" stroke={edge} strokeWidth="1.3" markerEnd="url(#arrow)" />
      <text x="492" y="46" textAnchor="middle" fontSize="11.5" fill={quiet}>
        tokens streamed out; unfinished requests stay in the running set
      </text>

      {/* queue */}
      <rect x="20" y="68" width="150" height="124" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
      <text x="32" y="88" fontSize="13.5" fontWeight="700" fill={ink}>
        Waiting queue
      </text>
      <text x="32" y="106" fontSize="12" fill={ink}>
        requests, each with
      </text>
      <text x="32" y="121" fontSize="12" fill={ink}>
        a prompt length and
      </text>
      <text x="32" y="136" fontSize="12" fill={ink}>
        an answer length
      </text>
      {[0, 1, 2].map((i) => (
        <rect key={i} x={32 + i * 40} y="150" width="34" height="22" rx="3" fill={bg} stroke={edge} strokeWidth="1.2" strokeDasharray={i === 2 ? '3 2' : undefined} />
      ))}
      <text x="32" y="186" fontSize="11.5" fill={quiet}>
        first come, first served
      </text>
      <path d="M170 128H212" stroke={edge} strokeWidth="1.5" markerEnd="url(#arrow)" fill="none" />

      {/* scheduler */}
      <rect x="215" y="68" width="270" height="124" rx="8" fill={surface} stroke={accent} strokeWidth="1.8" />
      <text x="227" y="88" fontSize="14" fontWeight="700" fill={ink}>
        Scheduler
      </text>
      <text x="227" y="104" fontSize="12" fill={ink}>
        every step:
      </text>
      <text x="227" y="118" fontSize="12" fill={ink}>
        1. decode token of every running request
      </text>
      <text x="227" y="132" fontSize="12" fill={ink}>
        2. a chunk of a waiting prompt, up to
      </text>
      <text x="239" y="146" fontSize="12" fill={ink}>
        the token budget
      </text>
      <text x="227" y="160" fontSize="12" fill={ink}>
        admit when the cache has free blocks
      </text>
      <Pill x={227} y={170} w={52} h={18} text="part 3" size={11} />
      <Pill x={285} y={170} w={52} h={18} text="part 6" size={11} />
      <path d="M485 128H527" stroke={edge} strokeWidth="1.5" markerEnd="url(#arrow)" fill="none" />

      {/* GPU step */}
      <rect x="530" y="68" width="210" height="124" rx="8" fill={bg} stroke={accent} strokeWidth="1.8" />
      <text x="542" y="88" fontSize="14" fontWeight="700" fill={ink}>
        GPU step
      </text>
      <text x="542" y="108" fontSize="12" fill={ink}>
        weights read once for all
      </text>
      <text x="542" y="123" fontSize="12" fill={ink}>
        the tokens in the step:
      </text>
      <text x="542" y="147" fontSize="16" fontWeight="700" fill={ink}>
        {`${weightReadMs.toFixed(2)} ms`}
      </text>
      <Pill x={542} y={166} w={52} h={18} text="part 1" size={11} />
      <Pill x={600} y={166} w={52} h={18} text="part 2" size={11} />

      {/* KV pool */}
      <path d="M350 192V226" stroke={edge} strokeWidth="1.5" strokeDasharray="4 3" markerEnd="url(#arrow)" fill="none" />
      <text x="358" y="214" fontSize="11.5" fill={quiet}>
        blocks given and returned
      </text>
      <rect x="20" y="228" width="465" height="190" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
      <text x="32" y="248" fontSize="13.5" fontWeight="700" fill={ink}>
        KV cache pool: equal blocks
      </text>
      {cells}
      <text x="36" y="324" fontSize="11.5" fill={quiet}>
        a request's blocks sit anywhere (schematic; dashed = free)
      </text>
      <rect x="290" y="250" width="184" height="64" rx="5" fill={surface} stroke={edge} strokeWidth="1.1" />
      <text x="300" y="266" fontSize="11.5" fontWeight="700" fill={ink}>
        page table
      </text>
      <text x="300" y="281" fontSize="11.5" fill={ink}>
        A → blocks 0, 1, 3, 8
      </text>
      <text x="300" y="295" fontSize="11.5" fill={ink}>
        B → blocks 2, 5, 9
      </text>
      <text x="300" y="309" fontSize="11.5" fill={ink}>
        C → blocks 4, 6, 7, 10
      </text>
      <rect x="32" y="340" width="262" height="26" rx="13" fill={bg} stroke={edge} strokeWidth="1.2" strokeDasharray="3 2.5" />
      <text x="163" y="357" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        Prefix cache: hash of first blocks → reuse
      </text>
      <Pill x={32} y={382} w={52} h={20} text="part 4" size={11} />
      <Pill x={92} y={382} w={52} h={20} text="part 5" size={11} />

      {/* results */}
      <path d="M635 192V226" stroke={edge} strokeWidth="1.5" markerEnd="url(#arrow)" fill="none" />
      <text x="646" y="214" fontSize="11.5" fill={quiet}>
        measured, RTX 3060
      </text>
      {[
        `1 user: ${oneUserTokPerS} tokens/s`,
        `${users64} users: ${grp(users64TokPerS)} tokens/s`,
        `continuous ${continuousOverWaves} × waves`,
      ].map((t, i) => (
        <g key={t}>
          <rect x="530" y={236 + i * 40} width="210" height="30" rx="15" fill={i === 2 ? accent : bg} stroke={accent} strokeWidth="1.4" />
          <text x="635" y={256 + i * 40} textAnchor="middle" fontSize="13" fontWeight="700" fill={i === 2 ? bg : ink}>
            {t}
          </text>
        </g>
      ))}
      <Pill x={530} y={358} w={52} h={20} text="part 7" size={11} />
      <text x="590" y="372" fontSize="11.5" fill={quiet}>
        and part 8: ways to fail
      </text>

      <text x="20" y="440" fontSize="12" fontWeight="600" fill={ink}>
        batching sets throughput · scheduling sets latency · the block layout of the cache sets capacity
      </text>
    </svg>
  );
}
