// Ch 7.1, part 4: open loop against closed loop. The two sketches are schematics (tick positions are layout, not data).
// The numbers come from ch-7-1-04.props.json (data/make-props.py, from data/lab-7-1-serve/closed-vs-open.csv and queue-sim.csv).
import { C, mono, grp, ArrowDefs, HatchDef } from './kit.jsx';

export default function Ch7104OpenClosed({ closed, open = [], simClosed = [], simServiceRate }) {
  const { edge, grid, accent, cat2, cat3, ink, quiet, bg, surface, border } = C;

  // ---- left: open loop (schematic) ----
  const lx0 = 36;
  const lx1 = 354;
  const arrivals = [40, 58, 66, 98, 106, 114, 150, 168, 178, 192, 202, 236, 244, 262, 270, 292, 300, 312, 326, 340];
  const finished = [78, 106, 134, 162, 190, 218, 246, 274, 302, 330];
  const ay = 122;
  const sy = 160; // server bar
  const qBase = 304;
  const unit = 7.5;
  const qAt = (x) => arrivals.filter((a) => a <= x).length - finished.filter((f) => f <= x).length;
  const xsAll = [...arrivals, ...finished].sort((a, b) => a - b);
  let qPath = `M${lx0} ${qBase}`;
  let prev = 0;
  xsAll.forEach((x) => {
    const q = Math.max(0, qAt(x));
    qPath += ` H${x} V${qBase - q * unit}`;
    prev = q;
  });
  qPath += ` H${lx1} V${qBase} Z`;

  // ---- right: closed loop (schematic) ----
  const rx0 = 400;
  const wy = [108, 158, 208];

  // ---- bottom: measured bars ----
  const maxTtft = 16000;
  const bx = 262;
  const bwMax = 360;
  const bar = (v) => (v / maxTtft) * bwMax;
  const rows = [
    { label: `closed loop, ${closed.users} workers`, sub: `${closed.reqPerS.toFixed(2)} requests/s`, v: closed.ttftP99, fill: bg },
    ...open.map((o) => ({ label: `open loop at ${o.rate.toFixed(1)} requests/s`, sub: '', v: o.ttftP99, fill: accent })),
  ];
  const by0 = 454;

  return (
    <svg
      viewBox="0 0 760 622"
      role="img"
      aria-label={`Open loop and closed loop. An open loop sends on a clock: arrival times are drawn in advance at random gaps with a mean of 1 over the rate, each arrival is sent whatever happened to earlier requests, the latency starts at the scheduled arrival, client connections are unlimited, and when arrivals outpace finished requests the queue grows without limit. A closed loop with N = 3 workers sends when the last answer returns, so at most N requests are in the system whatever the server does. Measured on the same server: a closed loop with ${closed.users} workers gave ${closed.reqPerS.toFixed(2)} requests per second and a p99 TTFT of ${grp(closed.ttftP99, 1)} ms; an open loop at ${open[0].rate.toFixed(1)} requests per second gave a p99 TTFT of ${grp(open[0].ttftP99, 1)} ms and at ${open[1].rate.toFixed(1)} requests per second ${grp(open[1].ttftP99, 1)} ms. In the toy simulation, a closed loop with ${simClosed.map((s) => s.users).join(', ')} users gives ${simServiceRate.toFixed(2)} requests per second each.`}
      fontSize="13"
    >
      <ArrowDefs />
      <defs>
        <HatchDef id="oc-hatch" size={5} width={1.1} />
      </defs>
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Two ways to load-test
      </text>

      {/* ===== open loop ===== */}
      <rect x="20" y="42" width="350" height="354" rx="10" fill="none" stroke={border} strokeWidth="1.2" />
      <text x="36" y="64" fontSize="13.5" fontWeight="700" fill={ink}>
        Open loop: sends on a clock
      </text>
      <text x="36" y="82" fontSize="11.5" fill={quiet}>
        schematic; gaps are random (exponential, mean 1 / rate)
      </text>
      <text x={lx0} y={ay - 16} fontSize="12" fontWeight="600" fill={ink}>
        arrival times drawn in advance
      </text>
      <line x1={lx0} y1={ay} x2={lx1} y2={ay} stroke={edge} strokeWidth="1.2" />
      {arrivals.map((x) => (
        <g key={x}>
          <circle cx={x} cy={ay} r="3.2" fill={accent} />
          <path d={`M${x} ${ay + 4} V${sy - 3}`} stroke={edge} strokeWidth="1" fill="none" markerEnd="url(#arrow)" />
        </g>
      ))}
      <rect x={lx0} y={sy} width={lx1 - lx0} height="26" rx="5" fill={surface} stroke={edge} strokeWidth="1.3" />
      <text x={(lx0 + lx1) / 2} y={sy + 17} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        server: finishes at its own pace
      </text>
      {finished.map((x) => (
        <g key={x}>
          <rect x={x - 3} y={sy + 32} width="6" height="6" fill={ink} />
        </g>
      ))}
      <text x={lx0} y={sy + 54} fontSize="11.5" fill={quiet}>
        finished (fewer than arrived)
      </text>
      <path d={qPath} fill="url(#oc-hatch)" stroke={edge} strokeWidth="1.2" />
      <line x1={lx0} y1={qBase} x2={lx1} y2={qBase} stroke={edge} strokeWidth="1.2" />
      <text x={lx0 + 4} y={qBase - 64} fontSize="12" fontWeight="600" fill={ink}>
        waiting queue
      </text>
      <text x={lx0 + 4} y={qBase - 49} fontSize="11.5" fill={quiet}>
        arrived − finished, no upper limit
      </text>
      <path d={`M${lx1 - 62} ${qBase + 14} H${lx1 - 6}`} stroke={ink} strokeWidth="1.3" fill="none" markerEnd="url(#arrow-dark)" />
      <text x={lx1 - 68} y={qBase + 18} textAnchor="end" fontSize="11.5" fill={quiet}>
        time
      </text>
      {['latency starts at the scheduled arrival', 'client connections: unlimited', 'a slow server cannot slow the clock'].map((t, i) => (
        <text key={t} x={lx0} y={qBase + 42 + i * 16} fontSize="12" fill={ink}>
          {`• ${t}`}
        </text>
      ))}

      {/* ===== closed loop ===== */}
      <rect x="390" y="42" width="350" height="354" rx="10" fill="none" stroke={border} strokeWidth="1.2" />
      <text x="406" y="64" fontSize="13.5" fontWeight="700" fill={ink}>
        Closed loop: sends after each answer
      </text>
      <text x="406" y="82" fontSize="11.5" fill={quiet}>
        schematic; N = 3 workers
      </text>
      {wy.map((y, i) => (
        <g key={y}>
          <rect x={rx0 + 6} y={y - 16} width="84" height="34" rx="17" fill={bg} stroke={accent} strokeWidth="1.6" />
          <text x={rx0 + 48} y={y + 5} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
            {`worker ${i + 1}`}
          </text>
          <path d={`M${rx0 + 92} ${y - 6} H${rx0 + 206}`} stroke={edge} strokeWidth="1.4" fill="none" markerEnd="url(#arrow)" />
          <path d={`M${rx0 + 206} ${y + 8} H${rx0 + 94}`} stroke={edge} strokeWidth="1.4" fill="none" strokeDasharray="4 3" markerEnd="url(#arrow)" />
          {i === 0 && (
            <>
              <text x={rx0 + 150} y={y - 12} textAnchor="middle" fontSize="11.5" fill={ink}>
                send
              </text>
              <text x={rx0 + 150} y={y + 22} textAnchor="middle" fontSize="11.5" fill={quiet}>
                answer, then send again
              </text>
            </>
          )}
        </g>
      ))}
      <rect x={rx0 + 214} y="84" width="116" height="152" rx="8" fill={surface} stroke={edge} strokeWidth="1.3" />
      <text x={rx0 + 272} y="106" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        server
      </text>
      {[0, 1, 2].map((i) => (
        <rect key={i} x={rx0 + 242 + i * 22} y="124" width="18" height="18" rx="2" fill="url(#oc-hatch)" stroke={edge} strokeWidth="1.1" />
      ))}
      <text x={rx0 + 272} y="162" textAnchor="middle" fontSize="12" fill={ink}>
        queue never holds
      </text>
      <text x={rx0 + 272} y="177" textAnchor="middle" fontSize="12" fill={ink}>
        more than 3
      </text>
      <text x={rx0 + 272} y="214" textAnchor="middle" fontSize="11.5" fill={quiet}>
        (it can hold fewer)
      </text>
      <text x="406" y="270" fontSize="12.5" fontWeight="700" fill={ink}>
        at most N requests in the system,
      </text>
      <text x="406" y="287" fontSize="12.5" fontWeight="700" fill={ink}>
        whatever the server does
      </text>
      {['no overload is ever created', 'latency stays polite, the rate is the capacity', 'throughput stops at the maximum, whatever N'].map((t, i) => (
        <text key={t} x="406" y={qBase + 42 + i * 16 - 0} fontSize="12" fill={ink}>
          {`• ${t}`}
        </text>
      ))}

      {/* ===== bottom: measured ===== */}
      <text x="20" y="424" fontSize="13.5" fontWeight="700" fill={ink}>
        Measured on the same server (p99 TTFT, 30 s per run)
      </text>
      <text x="20" y="440" fontSize="11.5" fill={quiet}>
        closed-vs-open.csv; vLLM 0.34.0 on an RTX 3060
      </text>
      {[0, 4000, 8000, 12000, 16000].map((t) => (
        <g key={t}>
          <line x1={bx + (t / maxTtft) * bwMax} y1={by0 - 10} x2={bx + (t / maxTtft) * bwMax} y2={by0 + rows.length * 28 - 6} stroke={grid} strokeWidth="1" />
          <text x={bx + (t / maxTtft) * bwMax} y={by0 + rows.length * 28 + 6} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {grp(t)}
          </text>
        </g>
      ))}
      <text x={bx + bwMax + 40} y={by0 + rows.length * 28 + 8} textAnchor="end" fontSize="11.5" fill={quiet}>
        ms
      </text>
      {rows.map((r, i) => (
        <g key={r.label}>
          <text x="20" y={by0 + i * 28 + 13} fontSize="12" fontWeight="600" fill={ink}>
            {r.label}
          </text>
          <rect x={bx} y={by0 + i * 28} width={bar(r.v)} height="18" fill={r.fill} stroke={accent} strokeWidth="1.4" />
          <text x={bx + bar(r.v) + 8} y={by0 + i * 28 + 13} fontSize="12" fontWeight="700" fill={ink}>
            {`${grp(r.v, 1)} ms`}
          </text>
          {r.sub && (
            <text x={bx + bar(r.v) + 8 + 80} y={by0 + i * 28 + 13} fontSize="11.5" fill={quiet}>
              {`at ${r.sub}`}
            </text>
          )}
        </g>
      ))}
      <rect x="20" y="562" width="720" height="44" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" strokeDasharray="5 3" />
      <text x="34" y="581" fontSize="12" fontWeight="700" fill={ink}>
        simulation, not a measurement (queue-sim.csv)
      </text>
      <text x="34" y="598" fontSize="12" fill={ink}>
        {`closed loop with ${simClosed.map((s) => s.users).join(' / ')} users: throughput ${simServiceRate.toFixed(2)} requests/s each, only latency grows with the users`}
      </text>
    </svg>
  );
}
