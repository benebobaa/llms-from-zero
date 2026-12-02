// Ch 7.1 at a glance. Numbers come from ch-7-1-01.props.json (data/make-props.py, from data/lab-7-1-serve/sweep-main.csv and
// server-startup.csv; RTX 3060, vLLM 0.34.0). The cache grid is a schematic.
import { C, mono, grp, Pill, ArrowDefs } from './kit.jsx';

export default function Ch7101AtAGlance({ kneeRate, ceilingReqPerS, ceilingTokPerS, idleRate, idleTtftMs, idleItlMs, maxSeqs, kvTokens }) {
  const { edge, accent, ink, quiet, bg, surface, border } = C;
  const bw = 128;
  const gap = 20;
  const by = 88;
  const bh = 90;
  const xs = [0, 1, 2, 3, 4].map((i) => 20 + i * (bw + gap));
  const cx = xs.map((x) => x + bw / 2);

  const cells = [];
  const filled = new Set([0, 1, 2, 3, 8, 9, 10, 16, 17]);
  for (let i = 0; i < 32; i++) {
    cells.push(
      <rect
        key={i}
        x={xs[3] + 8 + (i % 8) * 14}
        y={222 + Math.floor(i / 8) * 14}
        width="12"
        height="12"
        rx="2"
        fill={filled.has(i) ? accent : bg}
        stroke={edge}
        strokeWidth="1"
      />
    );
  }

  const box = (i, title, lines, opts = {}) => (
    <g key={title}>
      <rect x={xs[i]} y={by} width={bw} height={bh} rx="8" fill={opts.fill || bg} stroke={opts.stroke || edge} strokeWidth={opts.sw || 1.3} />
      <text x={cx[i]} y={by + 22} textAnchor="middle" fontSize="13" fontWeight="700" fill={ink}>
        {title}
      </text>
      {lines.map((t, k) => (
        <text key={k} x={cx[i]} y={by + 42 + k * 15} textAnchor="middle" fontSize="12" fontFamily={t.mono ? mono : undefined} fill={t.mono ? ink : quiet}>
          {t.t ?? t}
        </text>
      ))}
    </g>
  );

  const results = [
    { title: `knee: ${kneeRate} requests/s`, sub: 'p99 TTFT and ITL within target (part 5)' },
    { title: `30 s plateau: ${ceilingReqPerS.toFixed(1)} requests/s`, sub: `= ${grp(ceilingTokPerS)} tokens/s (whole-run average)` },
    { title: `idle TTFT ${idleTtftMs} ms, ITL ${idleItlMs} ms`, sub: `p50 at ${idleRate} requests/s` },
  ];

  return (
    <svg
      viewBox="0 0 760 462"
      role="img"
      aria-label={`Ch 7.1 at a glance. A client or load generator sends arrivals on a clock (open loop) to an HTTP front end that validates and tokenizes and refuses with 404 or 400; accepted requests wait in a queue (vllm:num_requests_waiting); the scheduler admits a request when fewer than --max-num-seqs (${maxSeqs} here) are running and KV cache blocks are free; the running batch on the GPU (vllm:num_requests_running) reads the weights once per step; the answer returns to the client as a server-sent-event stream, one event per token, ending with data: [DONE]. The KV cache (${kvTokens} tokens planned) is reported as vllm:kv_cache_usage_perc. The /metrics endpoint in Prometheus text feeds three views: queue, KV cache, TTFT and ITL histograms. Measured on an RTX 3060: the knee is ${kneeRate} requests per second, the 30 s throughput plateau ${ceilingReqPerS.toFixed(1)} requests per second (${grp(ceilingTokPerS)} tokens per second, a whole-run average), idle TTFT ${idleTtftMs} ms and ITL ${idleItlMs} ms at ${idleRate} requests per second. Tensor parallelism across GPUs was not run.`}
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="24" fontSize="15" fontWeight="600" fill={ink}>
        Ch 7.1 at a glance: a service is a queue in front of a GPU
      </text>

      {/* return path: the SSE stream back to the client */}
      <path d={`M${cx[4]} ${by} V62 H${xs[0] + 30} V${by - 2}`} fill="none" stroke={edge} strokeWidth="1.35" markerEnd="url(#arrow)" />
      <rect x="226" y="48" width="308" height="28" rx="14" fill={bg} stroke={edge} strokeWidth="1.2" />
      <text x="380" y="67" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        SSE stream: one event per token, data: [DONE]
      </text>

      {/* forward path */}
      {[0, 1, 2, 3].map((i) => (
        <path key={i} d={`M${xs[i] + bw + 1} ${by + bh / 2} H${xs[i + 1] - 2}`} stroke={edge} strokeWidth="1.35" fill="none" markerEnd="url(#arrow)" />
      ))}
      {box(0, 'Client', ['load generator', 'arrivals on a clock:', 'open loop'])}
      {box(1, 'HTTP front end', ['validate, tokenize;', 'refusals 404 / 400', 'happen here'])}
      {box(2, 'Waiting queue', ['accepted requests', 'wait here for the', 'scheduler'])}
      {box(3, 'Scheduler', ['admit if running <', { t: '--max-num-seqs', mono: true }, 'and KV blocks free'], { fill: surface, stroke: accent, sw: 1.8 })}
      {box(4, 'Running batch', ['on the GPU', 'weights read once', 'per step (Ch 6.2)'], { stroke: accent, sw: 1.8 })}

      {/* metric names under their boxes */}
      <text x={cx[2]} y="198" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
        vllm:num_requests_waiting
      </text>
      <text x={xs[4] + bw - 12} y="198" textAnchor="end" fontSize="11.5" fontFamily={mono} fill={ink}>
        vllm:num_requests_running
      </text>

      {/* KV cache grid under the scheduler */}
      <path d={`M${cx[3]} ${by + bh} V212`} stroke={edge} strokeWidth="1.3" fill="none" strokeDasharray="4 3" />
      <rect x={xs[3]} y="212" width={bw} height="68" rx="6" fill={surface} stroke={edge} strokeWidth="1.2" />
      {cells.map((c) => c)}
      <text x={cx[3]} y="298" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        KV cache (schematic)
      </text>
      <text x={cx[3]} y="313" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
        vllm:kv_cache_usage_perc
      </text>

      {/* tensor parallelism: not run here */}
      <path d={`M${xs[4] + bw - 4} ${by + bh} V212`} stroke={edge} strokeWidth="1.3" fill="none" strokeDasharray="4 3" />
      <rect x={xs[4]} y="212" width={bw} height="68" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" strokeDasharray="5 3" />
      <text x={cx[4]} y="234" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        not run here:
      </text>
      <text x={cx[4]} y="250" textAnchor="middle" fontSize="12" fill={quiet}>
        tensor parallelism
      </text>
      <text x={cx[4]} y="265" textAnchor="middle" fontSize="12" fill={quiet}>
        across GPUs (part 8)
      </text>

      {/* part tags */}
      <Pill x={xs[0] + bw - 64} y={by - 10} w={60} h={18} text="part 4, 9" size={11.5} />
      <Pill x={xs[1] + bw - 52} y={by - 10} w={48} h={18} text="part 1" size={11.5} />
      <Pill x={xs[2] + bw - 52} y={by - 10} w={48} h={18} text="part 3" size={11.5} />
      <Pill x={xs[3] + bw - 52} y={by - 10} w={48} h={18} text="part 3" size={11.5} />
      <Pill x={xs[4] + bw - 52} y={by - 10} w={48} h={18} text="part 3" size={11.5} />
      <Pill x={486} y={39} w={48} h={18} text="part 2" size={11.5} />

      {/* measured results */}
      <text x="20" y="344" fontSize="11.5" fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        MEASURED ON AN RTX 3060 (LAB 7.1)
      </text>
      {results.map((r, i) => (
        <g key={r.title}>
          <rect x={20 + i * 244} y="352" width="232" height="48" rx="8" fill={bg} stroke={accent} strokeWidth="1.5" />
          <text x={20 + i * 244 + 12} y="372" fontSize="13" fontWeight="700" fill={ink}>
            {r.title}
          </text>
          <text x={20 + i * 244 + 12} y="390" fontSize="11.5" fill={quiet}>
            {r.sub}
          </text>
        </g>
      ))}
      <Pill x={680} y={342} w={48} h={18} text="part 5" size={11.5} />

      {/* /metrics strip */}
      <rect x="20" y="414" width="232" height="36" rx="8" fill={surface} stroke={edge} strokeWidth="1.3" />
      <text x="136" y="437" textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
        /metrics (Prometheus text)
      </text>
      <path d="M254 432 H276" stroke={edge} strokeWidth="1.35" fill="none" markerEnd="url(#arrow)" />
      <Pill x={284} y={422} w={88} text="queue" />
      <Pill x={382} y={422} w={88} text="KV cache" />
      <Pill x={480} y={422} w={168} text="TTFT / ITL histograms" />
      <Pill x={680} y={422} w={48} h={18} text="part 6" size={11.5} />
    </svg>
  );
}
