// Lab 7.1: what you will build. The CSV names come from lab-7-1-01.props.json (data/make-props.py checks that each file exists
// in data/lab-7-1-serve/). No measured number is drawn here.
import { C, mono, ArrowDefs } from './kit.jsx';

export default function Lab7101WhatYouWillBuild({ files = [] }) {
  const { edge, accent, ink, quiet, bg, surface, border } = C;
  const known = new Set(files);
  const f = (name) => (known.has(name) ? name : `${name} (missing)`);

  const bw = 220;
  const gap = 30;
  const xs = [20, 20 + bw + gap, 20 + 2 * (bw + gap)];
  const r1 = 46;
  const h1 = 112;
  const r2 = 190;
  const h2 = 150;

  const stages = [
    { n: 1, x: xs[0], y: r1, h: h1, title: 'Queue by hand', lines: ['open vs closed loop, one server', 'that does 10 requests/s'], files: [f('queue-sim.csv')] },
    { n: 2, x: xs[1], y: r1, h: h1, title: 'vllm serve on 127.0.0.1', lines: ['the API tour and the raw SSE', 'stream, byte by byte'], files: [f('server-startup.csv'), f('sse-events.csv')] },
    { n: 3, x: xs[2], y: r1, h: h1, title: 'Load generator', lines: ['asyncio + httpx,', 'Poisson arrivals, no waiting'], files: [f('sweep-main.csv'), f('requests-raw.csv')] },
    { n: 4, x: xs[0], y: r2, h: h2, title: '/metrics poller', lines: ['running, waiting, KV cache,', 'and /health, twice a second'], files: [f('metrics-timeseries.csv'), f('health-during-load.csv')] },
    {
      n: 5,
      x: xs[1],
      y: r2,
      h: h2,
      title: 'Other limits',
      lines: ['a 128 MiB cache, SIGTERM,', 'tensor parallelism as arithmetic'],
      files: [f('sweep-small-cache.csv'), f('graceful-restart.csv'), f('tp-arithmetic.csv')],
      note: '    (tensor parallelism: not run here)',
    },
    {
      n: 6,
      x: xs[2],
      y: r2,
      h: h2,
      title: 'Failure playground',
      lines: ['9a closed loop as a rate', '9b the mean, 9c past the knee'],
      files: [f('closed-vs-open.csv'), f('tail.csv'), f('overload-slices.csv'), f('duration-vs-percentile.csv')],
    },
  ];

  return (
    <svg
      viewBox="0 0 760 486"
      role="img"
      aria-label="What you will build in Lab 7.1: 1, a queue by hand that shows open loop against closed loop; 2, vllm serve on 127.0.0.1 with an API tour and the raw server-sent-event stream; 3, a load generator with asyncio and httpx and Poisson arrivals; 4, a /metrics poller for running, waiting and KV cache and a /health check; 5, other limits: a 128 MiB cache, a SIGTERM test and tensor parallelism as arithmetic, not run here; 6, a failure playground with three wrong measurements from a correct server: closed loop as a rate, the mean, and past the knee. Boxes 2 to 4 run as a notebook with client and poller talking HTTP and SSE to vllm serve on the loopback address, which the notebook starts and stops, on one GPU. Versions tested: vLLM 0.34.0, PyTorch 2.14.0+cu130, RTX 3060."
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        What you will build in Lab 7.1
      </text>

      {/* connectors */}
      <g fill="none" stroke={edge} strokeWidth="1.4">
        <path d={`M${xs[0] + bw + 1} ${r1 + h1 / 2} H${xs[1] - 3}`} markerEnd="url(#arrow)" />
        <path d={`M${xs[1] + bw + 1} ${r1 + h1 / 2} H${xs[2] - 3}`} markerEnd="url(#arrow)" />
        <path d={`M${xs[2] + bw / 2} ${r1 + h1 + 1} V${r1 + h1 + 16} H${xs[0] + bw / 2} V${r2 - 3}`} markerEnd="url(#arrow)" />
        <path d={`M${xs[0] + bw + 1} ${r2 + h2 / 2} H${xs[1] - 3}`} markerEnd="url(#arrow)" />
        <path d={`M${xs[1] + bw + 1} ${r2 + h2 / 2} H${xs[2] - 3}`} markerEnd="url(#arrow)" />
      </g>

      {stages.map((s) => {
        const hot = s.n === 3 || s.n === 6;
        return (
          <g key={s.n}>
            <rect x={s.x} y={s.y} width={bw} height={s.h} rx="8" fill={s.n === 3 ? surface : bg} stroke={hot ? accent : edge} strokeWidth={hot ? 1.8 : 1.3} />
            <circle cx={s.x + 20} cy={s.y + 22} r="11.5" fill={accent} />
            <text x={s.x + 20} y={s.y + 27} textAnchor="middle" fontSize="13" fontWeight="700" fill={bg}>
              {s.n}
            </text>
            <text x={s.x + 40} y={s.y + 27} fontSize="13.5" fontWeight="700" fill={ink} fontFamily={s.n === 2 ? undefined : undefined}>
              {s.title}
            </text>
            {s.lines.map((t, i) => (
              <text key={t} x={s.x + 14} y={s.y + 50 + i * 15} fontSize="12" fill={quiet}>
                {t}
              </text>
            ))}
            {s.files.map((t, i) => (
              <text key={t} x={s.x + 14} y={s.y + 50 + s.lines.length * 15 + 8 + i * 15} fontSize="11.5" fontFamily={mono} fill={ink}>
                {t}
              </text>
            ))}
            {s.note && (
              <text x={s.x + 14} y={s.y + 50 + s.lines.length * 15 + 8 + s.files.length * 15 + 2} fontSize="11.5" fontWeight="600" xmlSpace="preserve" fill={ink}>
                {s.note}
              </text>
            )}
          </g>
        );
      })}

      {/* run-time sketch for boxes 2 to 4 */}
      <text x="20" y="372" fontSize="12.5" fontWeight="700" fill={ink}>
        how boxes 2 to 4 run
      </text>
      <rect x="20" y="382" width="200" height="46" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
      <text x="120" y="402" textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
        notebook
      </text>
      <text x="120" y="418" textAnchor="middle" fontSize="12" fill={quiet}>
        client + poller
      </text>
      <path d="M222 405 H322" stroke={edge} strokeWidth="1.4" fill="none" markerEnd="url(#arrow)" />
      <path d="M322 413 H224" stroke={edge} strokeWidth="1.4" fill="none" strokeDasharray="4 3" markerEnd="url(#arrow)" />
      <text x="272" y="398" textAnchor="middle" fontSize="11.5" fill={ink}>
        HTTP / SSE
      </text>
      <rect x="326" y="382" width="288" height="46" rx="8" fill={surface} stroke={accent} strokeWidth="1.6" />
      <text x="470" y="402" textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
        vllm serve (loopback only)
      </text>
      <text x="470" y="418" textAnchor="middle" fontSize="12" fill={quiet}>
        started and stopped by the notebook
      </text>
      <path d="M616 405 H650" stroke={edge} strokeWidth="1.4" fill="none" markerEnd="url(#arrow)" />
      <rect x="654" y="382" width="86" height="46" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
      <text x="697" y="410" textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
        GPU
      </text>

      {/* versions strip */}
      <rect x="20" y="446" width="720" height="28" rx="14" fill={surface} stroke={border} strokeWidth="1.2" />
      <text x="380" y="464" textAnchor="middle" fontSize="12" fill={ink}>
        Versions tested: vLLM 0.34.0, PyTorch 2.14.0+cu130, RTX 3060
      </text>
    </svg>
  );
}
