// Ch 7.1, part 6: a dashboard sketched from real numbers. Two runs of data/lab-7-1-serve/metrics-timeseries.csv, read twice a
// second by the lab's poller. Everything comes from ch-7-1-06.props.json (data/make-props.py; RTX 3060, vLLM 0.34.0).
import { C, mono, grp, linScale } from './kit.jsx';

// the smallest "round" axis maximum at or above 1.02 x the data maximum
function niceMax(v) {
  const steps = [1, 2, 3, 5, 10, 15, 20, 30, 50, 60, 90, 100, 150, 200, 300, 400, 500, 600, 900, 1000];
  return steps.find((s) => s >= v * 1.02);
}

export default function Ch7106Dashboard({ left, right, arrivalsStopS }) {
  const { edge, grid, accent, cat2, cat3, ink, quiet, bg, surface, border } = C;
  const tMax = 50;
  const cols = [
    { d: left, x0: 62, x1: 252, head: 'default cache', head2: `${left.tokens} tokens, ${left.rate} requests/s`, rgt: false },
    { d: right, x0: 546, x1: 736, head: '128 MiB cache', head2: `${right.tokens} tokens, ${right.rate} requests/s`, rgt: true },
  ];
  const rows = [
    { key: 'running', label: 'running', top: 168, h: 92 },
    { key: 'waiting', label: 'waiting', top: 304, h: 92 },
    { key: 'kv', label: 'kv_usage', top: 440, h: 92 },
  ];
  const xTicks = [0, 10, 20, 30, 40, 50];

  return (
    <svg
      viewBox="0 0 760 658"
      role="img"
      aria-label={`A dashboard sketched from real numbers: running requests, waiting requests and KV cache usage against time. Left, the default cache (${left.tokens} tokens) at ${left.rate} requests per second: running rises to ${left.runningMax} within about 8 seconds and stays; waiting peaks at ${left.waitingMax} near second 30 and drains after the arrivals stop; KV usage peaks at ${(left.kvMax * 100).toFixed(1)} percent, far below 100 percent; ITL p50 ${left.itlP50} ms, TTFT p50 ${grp(left.ttftP50, 1)} ms. Right, a 128 MiB cache (${right.tokens} tokens) at ${right.rate} requests per second: running stays near ${right.runningMax}, waiting climbs to ${right.waitingMax}, KV usage is pinned at ${right.kvMax * 100} percent; ITL p50 ${right.itlP50} ms, TTFT p50 ${grp(right.ttftP50, 1)} ms, ${right.preemptions} preemptions. Between them: ITL p50 ${left.itlP50.toFixed(1)} against ${right.itlP50.toFixed(1)} ms, KV maximum ${(left.kvMax * 100).toFixed(1)} against ${right.kvMax * 100} percent, preemptions ${left.preemptions} against ${right.preemptions}, each at the rate plotted. Same symptom, TTFT explodes, opposite fixes.`}
      fontSize="13"
    >
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        The same three signals, two different servers
      </text>
      <rect x="20" y="40" width="720" height="26" rx="13" fill={accent} />
      <text x="380" y="58" textAnchor="middle" fontSize="13" fontWeight="700" fill={bg}>
        same symptom (TTFT explodes), opposite fixes
      </text>

      {cols.map((c) => {
        const X = linScale(0, tMax, c.x0, c.x1);
        const hx = c.rgt ? 546 : 20;
        return (
          <g key={c.head}>
            <text x={hx} y="92" fontSize="13" fontWeight="700" fill={ink}>
              {c.head}
            </text>
            <text x={hx} y="109" fontSize="12" fill={ink}>
              {c.head2}
            </text>
            {rows.map((r) => {
              const vals = c.d.series.map((p) => p[r.key]);
              const dataMax = Math.max(...vals);
              const yMax = r.key === 'kv' ? 1.2 : niceMax(dataMax);
              const Y = linScale(0, yMax, r.top + r.h, r.top);
              const pts = c.d.series.map((p) => `${X(p.t).toFixed(1)} ${Y(p[r.key]).toFixed(1)}`);
              const d = 'M' + pts.join(' L');
              const area = `${d} L${X(c.d.series[c.d.series.length - 1].t).toFixed(1)} ${Y(0)} L${X(c.d.series[0].t).toFixed(1)} ${Y(0)} Z`;
              const ticks = r.key === 'kv' ? [0, 0.5, 1] : [0, yMax / 2, yMax];
              const fmt = (v) => (r.key === 'kv' ? `${Math.round(v * 100)} %` : grp(v));
              return (
                <g key={r.key}>
                  <text x={c.x0} y={r.top - 21} fontSize="11.5" fontWeight="700" fontFamily={mono} fill={ink}>
                    {`vllm:${r.key === 'running' ? 'num_requests_running' : r.key === 'waiting' ? 'num_requests_waiting' : 'kv_cache_usage_perc'}`}
                  </text>
                  <text x={c.x0} y={r.top - 7} fontSize="11.5" fontWeight="600" fill={ink}>
                    {`max ${r.key === 'kv' ? `${(dataMax * 100).toFixed(1)} %` : grp(dataMax)}`}
                  </text>
                  <rect x={c.x0} y={r.top} width={c.x1 - c.x0} height={r.h} fill="none" stroke={edge} strokeWidth="1.1" />
                  {ticks.map((v) => (
                    <g key={v}>
                      <line x1={c.x0} y1={Y(v)} x2={c.x1} y2={Y(v)} stroke={grid} strokeWidth="1" />
                      <text x={c.x0 - 6} y={Y(v) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
                        {fmt(v)}
                      </text>
                    </g>
                  ))}
                  <line x1={X(arrivalsStopS)} y1={r.top} x2={X(arrivalsStopS)} y2={r.top + r.h} stroke={edge} strokeWidth="1.1" strokeDasharray="3 3" />
                  {r.key === 'kv' && (
                    <>
                      <line x1={c.x0} y1={Y(1)} x2={c.x1} y2={Y(1)} stroke={ink} strokeWidth="1.3" strokeDasharray="1.5 4" />
                      <text x={c.x0 + 6} y={Y(1) - 5} textAnchor="start" fontSize="11.5" fill={quiet}>
                        100 % = cache full
                      </text>
                    </>
                  )}
                  <path d={area} fill={r.key === 'waiting' ? 'var(--cds-chart-reference-tint)' : 'none'} stroke="none" />
                  <path d={d} fill="none" stroke={accent} strokeWidth="1.9" strokeLinejoin="round" />
                </g>
              );
            })}
            {xTicks.map((t) => (
              <text key={t} x={X(t)} y={rows[2].top + rows[2].h + 17} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
                {t}
              </text>
            ))}
            <text x={(c.x0 + c.x1) / 2} y={rows[2].top + rows[2].h + 35} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
              seconds into the run
            </text>
            <text x={X(arrivalsStopS) + 4} y={rows[0].top + rows[0].h - 6} fontSize="11.5" fill={quiet}>
              arrivals stop
            </text>
            <text x={hx} y="588" fontSize="12" fontWeight="600" fill={ink}>
              {`ITL p50 ${c.d.itlP50} ms`}
            </text>
            <text x={hx} y="604" fontSize="12" fontWeight="600" fill={ink}>
              {`TTFT p50 ${grp(c.d.ttftP50, 1)} ms`}
            </text>
            {c.rgt && (
              <text x={hx} y="620" fontSize="12" fontWeight="600" fill={ink}>
                {`preemptions ${c.d.preemptions}`}
              </text>
            )}
          </g>
        );
      })}

      {/* comparison table between the columns */}
      <rect x="272" y="168" width="244" height="220" rx="10" fill={surface} stroke={edge} strokeWidth="1.3" />
      <text x="394" y="192" textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
        left versus right
      </text>
      {[
        [`ITL p50 (${left.rate} vs ${right.rate} req/s)`, `${left.itlP50.toFixed(1)} ms vs ${right.itlP50.toFixed(1)} ms`],
        [`KV cache, max (${left.rate} vs ${right.rate} req/s)`, `${(left.kvMax * 100).toFixed(1)} % vs ${right.kvMax * 100} %`],
        ['preemptions (as plotted)', `${left.preemptions} vs ${right.preemptions}`],
      ].map(([k, v], i) => (
        <g key={k}>
          <text x="394" y={226 + i * 52} textAnchor="middle" fontSize="11.5" fill={quiet}>
            {k}
          </text>
          <text x="394" y={246 + i * 52} textAnchor="middle" fontSize="14" fontWeight="700" fill={ink}>
            {v}
          </text>
        </g>
      ))}
      <text x="394" y="374" textAnchor="middle" fontSize="11.5" fill={quiet}>
        step-limited vs cache-limited
      </text>

      <text x="380" y="646" textAnchor="middle" fontSize="11.5" fill={quiet}>
        measured, sampled twice a second; left: fewer sequences or a faster step, right: more cache
      </text>
    </svg>
  );
}
