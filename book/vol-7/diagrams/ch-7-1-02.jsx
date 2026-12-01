// Ch 7.1, part 3: the lifecycle of a request. Numbers come from ch-7-1-02.props.json (data/make-props.py, from
// data/lab-7-1-serve/sweep-main.csv and server-startup.csv; RTX 3060, vLLM 0.34.0, Qwen2.5-1.5B-Instruct, float16).
import { C, mono, grp, ArrowDefs } from './kit.jsx';

export default function Ch7102Lifecycle({
  waiting = [],
  running = [],
  lightRate,
  ttftMs,
  itlMs,
  gaps,
  e2eS,
  startupS,
  loadS,
  kvTokens,
  maxSeqs,
}) {
  const { edge, accent, ink, quiet, bg, surface, border, cat3 } = C;
  const cw = 162;
  const gap = 24;
  const top = 52;
  const ch = 344;
  const xs = [0, 1, 2, 3].map((i) => 20 + i * (cw + gap));

  const w = (rate) => waiting.find((r) => r.rate === rate).max;
  const r = (rate) => running.find((x) => x.rate === rate).max;

  // each card: title, description lines, settings lines, numbers
  const gates = [
    {
      title: 'Front end',
      what: ['parse the JSON, check', 'the model name and the', 'length, tokenize'],
      setLabel: 'SETTING',
      set: [{ t: '--max-model-len 4096', m: true }],
      outLabel: 'REFUSED HERE',
      out: ['404 unknown model', '400 prompt 5,000 tokens', '    > 4,096 allowed'],
    },
    {
      title: 'Waiting queue',
      what: ['an accepted request', 'waits until the', 'scheduler can admit it'],
      setLabel: 'SETTING',
      set: [{ t: 'none: it just fills up', m: false }],
      outLabel: 'METRIC (max seen)',
      metric: ['vllm:num_requests_', 'waiting'],
      out: [`${w(20)} up to 20 requests/s`, `${w(22)} at 22, ${w(32)} at 32`],
    },
    {
      title: 'Admission',
      what: ['admit when running <', `max-num-seqs (${maxSeqs} here)`, 'and free KV blocks fit', 'the prompt; each step', 'has a token budget'],
      setLabel: 'SETTINGS',
      set: [
        { t: '--max-num-seqs', m: true },
        { t: '--max-num-batched-', m: true },
        { t: '  tokens', m: true },
        { t: '--gpu-memory-', m: true },
        { t: '  utilization 0.80', m: true },
        { t: `-> ${kvTokens} KV tokens`, m: false },
      ],
      outLabel: '',
      out: [],
    },
    {
      title: 'Running batch',
      what: ['shares every step with', 'the others; each token', 'becomes text and one', 'SSE event; blocks are', 'freed at the end'],
      setLabel: '',
      set: [],
      outLabel: 'METRIC (max seen)',
      metric: ['vllm:num_requests_', 'running'],
      out: [`${r(2)} at 2 requests/s`, `${r(20)} at 20, ${r(22)} from 22`],
    },
  ];

  // timing bar at light load: scale = the sum of the TTFT and the gaps
  const barX = 20;
  const barW = 720;
  const total = ttftMs + gaps * itlMs;
  const sx = (t) => barX + (t / total) * barW;
  const tick = [];
  for (let i = 1; i <= gaps; i++) tick.push(sx(ttftMs + i * itlMs));

  const by = 448;

  return (
    <svg
      viewBox="0 0 760 562"
      role="img"
      aria-label={`The lifecycle of a request: four gates between arrival and first token. 1, the front end parses the JSON, checks the model name and the length and tokenizes; setting --max-model-len 4096; refusals are 404 unknown model and 400 prompt too long. 2, the waiting queue, metric vllm:num_requests_waiting: 0 up to 20 requests per second, ${w(22)} at 22, ${w(32)} at 32. 3, admission when fewer than --max-num-seqs (${maxSeqs} here) are running and free KV blocks fit the prompt, with a per-step token budget --max-num-batched-tokens; settings --max-num-seqs, --max-num-batched-tokens and --gpu-memory-utilization 0.80, which gave ${kvTokens} tokens of KV cache. 4, the running batch shares each step, each token becomes text and one SSE event, blocks are freed at the end; metric vllm:num_requests_running: ${r(2)} at 2 requests per second, ${r(20)} at 20, ${r(22)} from 22. At light load (${lightRate} requests per second) the TTFT is ${ttftMs} ms, followed by ${gaps} gaps of about ${Math.round(itlMs)} ms, about ${e2eS.toFixed(1)} s end to end. The server is ready ${startupS} s after it is started, ${loadS} s of it loading the weights.`}
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Four gates between arrival and first token
      </text>

      {gates.map((g, i) => {
        const x = xs[i];
        let y = top + 26;
        const els = [];
        els.push(
          <rect key="card" x={x} y={top} width={cw} height={ch} rx="10" fill={i === 2 ? surface : bg} stroke={i === 2 ? accent : edge} strokeWidth={i === 2 ? 1.8 : 1.3} />,
          <circle key="badge" cx={x + 22} cy={top + 24} r="11.5" fill={accent} />,
          <text key="bn" x={x + 22} y={top + 29} textAnchor="middle" fontSize="13" fontWeight="700" fill={bg}>
            {i + 1}
          </text>,
          <text key="t" x={x + 42} y={top + 29} fontSize="13.5" fontWeight="700" fill={ink}>
            {g.title}
          </text>,
          <line key="l1" x1={x + 10} y1={top + 44} x2={x + cw - 10} y2={top + 44} stroke={border} strokeWidth="1" />
        );
        g.what.forEach((t, k) => {
          els.push(
            <text key={`w${k}`} x={x + 12} y={top + 64 + k * 15} fontSize="12" fill={ink}>
              {t}
            </text>
          );
        });
        let yy = top + 64 + 5 * 15 + 8;
        els.push(<line key="l2" x1={x + 10} y1={yy - 6} x2={x + cw - 10} y2={yy - 6} stroke={border} strokeWidth="1" />);
        if (g.setLabel) {
          els.push(
            <text key="sl" x={x + 12} y={yy + 10} fontSize="11.5" fontWeight="600" letterSpacing="0.05em" fill={quiet}>
              {g.setLabel}
            </text>
          );
          g.set.forEach((s, k) => {
            els.push(
              <text key={`s${k}`} x={x + 12} y={yy + 28 + k * 15} fontSize="11.5" fontFamily={s.m ? mono : undefined} fill={ink}>
                {s.t}
              </text>
            );
          });
        }
        const my = top + 64 + 5 * 15 + 8 + 112;
        if (g.outLabel) {
          els.push(
            <text key="ol" x={x + 12} y={i === 2 ? my : my} fontSize="11.5" fontWeight="600" letterSpacing="0.05em" fill={quiet}>
              {g.outLabel}
            </text>
          );
          if (g.metric) {
            g.metric.forEach((t, k) =>
              els.push(
                <text key={`m${k}`} x={x + 12} y={my + 17 + k * 14} fontSize="11.5" fontFamily={mono} fill={ink}>
                  {t}
                </text>
              )
            );
          }
          const oy = my + 17 + (g.metric ? g.metric.length * 14 : 0) + (g.metric ? 6 : 0);
          g.out.forEach((t, k) =>
            els.push(
              <text key={`o${k}`} x={x + 12} y={oy + k * 15} fontSize="12" fontWeight="600" fill={ink}>
                {t}
              </text>
            )
          );
        }
        return <g key={g.title}>{els}</g>;
      })}

      {/* arrows between the cards */}
      {[0, 1, 2].map((i) => (
        <path key={i} d={`M${xs[i] + cw + 2} ${top + 24} H${xs[i + 1] - 3}`} stroke={edge} strokeWidth="1.5" fill="none" markerEnd="url(#arrow)" />
      ))}

      {/* timing bar */}
      <text x="20" y={by - 22} fontSize="12.5" fontWeight="700" fill={ink}>
        {`At light load (${lightRate} requests/s): the TTFT, then one gap per token`}
      </text>
      <rect x={barX} y={by} width={barW} height="26" rx="3" fill={bg} stroke={edge} strokeWidth="1.2" />
      <rect x={barX} y={by} width={sx(ttftMs) - barX} height="26" fill={accent} />
      {tick.map((x, i) => (
        <line key={i} x1={x} y1={by + 5} x2={x} y2={by + 21} stroke={edge} strokeWidth="1" />
      ))}
      <text x={barX} y={by + 54} fontSize="12" fontWeight="700" fill={ink}>
        {`TTFT ${ttftMs} ms`}
      </text>
      <text x={sx(ttftMs + (gaps * itlMs) / 2)} y={by + 54} textAnchor="middle" fontSize="12" fill={ink}>
        {`${gaps} gaps of about ${Math.round(itlMs)} ms (ITL p50 ${itlMs} ms)`}
      </text>
      <text x={barX + barW} y={by + 54} textAnchor="end" fontSize="12" fontWeight="700" fill={ink}>
        {`= about ${e2eS.toFixed(1)} s end to end`}
      </text>
      <text x="20" y={by + 72} fontSize="11.5" fill={quiet}>
        measured, median at the lowest rate of the sweep; the bar is drawn to scale
      </text>

      {/* start-up */}
      <rect x="20" y="530" width="720" height="22" rx="11" fill={bg} stroke={edge} strokeWidth="1.2" strokeDasharray="5 3" />
      <text x="380" y="545" textAnchor="middle" fontSize="12" fill={ink}>
        {`start-up: ${startupS} s until /health answers (${loadS} s of it loading the weights)`}
      </text>
    </svg>
  );
}
