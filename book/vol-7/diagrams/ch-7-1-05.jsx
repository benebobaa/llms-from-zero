// Ch 7.1, part 5: measured latency percentiles and throughput against the offered rate, three small multiples
// sharing the x axis. Every plotted value, the knee and the ceiling come from ch-7-1-05.props.json (data/make-props.py,
// from data/lab-7-1-serve/sweep-main.csv; RTX 3060, vLLM 0.34.0, open loop).
import { C, mono, grp, logScale, linScale, Marker, halo } from './kit.jsx';

export default function Ch7105Knee({ points = [], knee, ceiling, run, targets }) {
  const { edge, grid, accent, cat2, cat3, ink, quiet, bg, tint } = C;
  const pl = 74;
  const pr = 610;
  const rMax = 34;
  const X = linScale(0, rMax, pl, pr);
  const last = points[points.length - 1];
  const first = points[0];

  const p1 = { top: 96, bot: 252 };
  const p2 = { top: 304, bot: 444 };
  const p3 = { top: 496, bot: 636 };
  const Y1 = logScale(10, 20000, p1.bot, p1.top);
  const Y2 = linScale(0, 250, p2.bot, p2.top);
  const Y3 = linScale(0, rMax, p3.bot, p3.top);

  const path = (key, Y) => points.map((p, i) => `${i ? 'L' : 'M'}${X(p.rate).toFixed(1)} ${Y(p[key]).toFixed(1)}`).join(' ');

  const bandX0 = X(knee.rate);
  const bandX1 = X(knee.nextRate);
  const xt = [4, 8, 12, 16, 20, 24, 28, 32];

  // direct labels at the right end, pushed apart
  const spread = (items, gapPx) => {
    const s = items.map((x) => ({ ...x, yl: x.y })).sort((a, b) => a.y - b.y);
    for (let k = 0; k < 8; k++) {
      for (let i = 1; i < s.length; i++) {
        const d = s[i].yl - s[i - 1].yl;
        if (d < gapPx) {
          const sh = (gapPx - d) / 2;
          s[i - 1].yl -= sh;
          s[i].yl += sh;
        }
      }
    }
    return s;
  };
  const lab1 = spread(
    [
      { id: 'p99', y: Y1(last.ttftP99), text: `p99 ${grp(last.ttftP99)} ms`, bold: true },
      { id: 'p95', y: Y1(last.ttftP95), text: `p95 ${grp(last.ttftP95)} ms` },
      { id: 'p50', y: Y1(last.ttftP50), text: `p50 ${grp(last.ttftP50)} ms` },
    ],
    16
  );
  const lab2 = spread(
    [
      { id: 'p99', y: Y2(last.itlP99), text: `p99 ${last.itlP99.toFixed(1)} ms`, bold: true },
      { id: 'p50', y: Y2(last.itlP50), text: `p50 ${last.itlP50.toFixed(1)} ms` },
    ],
    16
  );

  const panelFrame = (p, title) => (
    <g>
      <rect x={pl} y={p.top} width={pr - pl} height={p.bot - p.top} fill="none" stroke={edge} strokeWidth="1.1" />
      <text x={pl} y={p.top - 8} fontSize="12.5" fontWeight="700" fill={ink}>
        {title}
      </text>
    </g>
  );

  const end = pr + 8;
  const tag = (x, y, text, bold) => (
    <text x={x} y={y} fontSize="11.5" fontWeight={bold ? '700' : '500'} fill={bold ? ink : quiet}>
      {text}
    </text>
  );

  return (
    <svg
      viewBox="0 0 760 700"
      role="img"
      aria-label={`Measured on an RTX 3060: latency against the offered request rate, open loop, ${run.nIn} tokens in and ${run.nOut} out, ${run.durationS} s per rate with the first ${run.warmupDropped} s dropped. TTFT p50 rises from ${first.ttftP50} to ${grp(last.ttftP50, 1)} ms, p95 from ${first.ttftP95} to ${grp(last.ttftP95, 1)} ms and p99 from ${first.ttftP99} to ${grp(last.ttftP99, 1)} ms on a log axis, crossing the ${grp(targets.ttftP99Ms)} ms target between ${knee.rate} and ${knee.nextRate} requests per second. ITL p50 rises from ${first.itlP50} to ${last.itlP50} ms and flattens near 100 ms because the batch is full; ITL p99 rises from ${first.itlP99} to ${last.itlP99} ms and crosses the ${targets.itlP99Ms} ms target between ${knee.rate} and ${knee.nextRate}. Throughput rises from ${first.tput} to ${last.tput} requests per second and flattens at ${ceiling.reqPerS.toFixed(1)} requests per second (${grp(ceiling.tokPerS)} tokens per second) while the offered rate goes on to ${last.rate}; each point is a 30 s whole-run average, so the plateau is a lower bound on what the server can do. The knee is ${knee.rate} requests per second (p99 TTFT ${knee.ttftP99} ms); at ${knee.nextRate} it is ${grp(knee.nextTtftP99, 1)} ms.`}
      fontSize="13"
    >
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Latency is flat, then explodes; throughput flattens
      </text>

      {/* knee band across the three panels */}
      <rect x={bandX0} y={p1.top} width={bandX1 - bandX0} height={p3.bot - p1.top} fill={tint} />
      <text x={(pl + pr) / 2} y="60" textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
        {`knee: ${knee.rate} requests/s (p99 TTFT ${knee.ttftP99} ms) → ${knee.nextRate} requests/s (${grp(knee.nextTtftP99, 1)} ms)`}
      </text>
      <path d={`M${(bandX0 + bandX1) / 2} 66 V${p1.top}`} stroke={ink} strokeWidth="1.2" fill="none" />

      {/* vertical gridlines */}
      {xt.map((r) => (
        <line key={r} x1={X(r)} y1={p1.top} x2={X(r)} y2={p3.bot} stroke={grid} strokeWidth="1" />
      ))}

      {/* ===== panel 1: TTFT ===== */}
      {panelFrame(p1, 'time to first token (log axis)')}
      {[10, 100, 1000, 10000].map((v) => (
        <g key={v}>
          <line x1={pl} y1={Y1(v)} x2={pr} y2={Y1(v)} stroke={grid} strokeWidth="1" />
          <text x={pl - 8} y={Y1(v) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {grp(v)}
          </text>
        </g>
      ))}
      <text x="14" y={(p1.top + p1.bot) / 2} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink} transform={`rotate(-90 14 ${(p1.top + p1.bot) / 2})`}>
        ms
      </text>
      <line x1={pl} y1={Y1(targets.ttftP99Ms)} x2={pr} y2={Y1(targets.ttftP99Ms)} stroke={ink} strokeWidth="1.3" strokeDasharray="1.5 4" />
      <text x={pl + 8} y={Y1(targets.ttftP99Ms) - 6} fontSize="11.5" fontWeight="600" fill={ink} {...halo}>
        {`target: p99 TTFT ≤ ${grp(targets.ttftP99Ms)} ms`}
      </text>
      <path d={path('ttftP50', Y1)} fill="none" stroke={cat2} strokeWidth="1.9" />
      <path d={path('ttftP95', Y1)} fill="none" stroke={cat3} strokeWidth="2" strokeDasharray="6 3.5" />
      <path d={path('ttftP99', Y1)} fill="none" stroke={accent} strokeWidth="3.2" />
      {points.map((p) => (
        <g key={p.rate}>
          <Marker shape="circle" cx={X(p.rate)} cy={Y1(p.ttftP50)} r={3} stroke={cat2} />
          <Marker shape="square" filled={false} cx={X(p.rate)} cy={Y1(p.ttftP95)} r={3.2} stroke={cat3} />
          <Marker shape="diamond" cx={X(p.rate)} cy={Y1(p.ttftP99)} r={3.4} stroke={accent} />
        </g>
      ))}
      {lab1.map((l) => (
        <g key={l.id}>
          <line x1={pr + 2} y1={l.y} x2={pr + 6} y2={l.yl} stroke={edge} strokeWidth="1" />
          {tag(end, l.yl + 4, l.text, l.bold)}
        </g>
      ))}

      {/* ===== panel 2: ITL ===== */}
      {panelFrame(p2, 'inter-token latency')}
      {[0, 50, 100, 150, 200, 250].map((v) => (
        <g key={v}>
          <line x1={pl} y1={Y2(v)} x2={pr} y2={Y2(v)} stroke={grid} strokeWidth="1" />
          <text x={pl - 8} y={Y2(v) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {v}
          </text>
        </g>
      ))}
      <text x="14" y={(p2.top + p2.bot) / 2} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink} transform={`rotate(-90 14 ${(p2.top + p2.bot) / 2})`}>
        ms
      </text>
      <line x1={pl} y1={Y2(targets.itlP99Ms)} x2={pr} y2={Y2(targets.itlP99Ms)} stroke={ink} strokeWidth="1.3" strokeDasharray="1.5 4" />
      <text x={pl + 8} y={Y2(targets.itlP99Ms) - 6} fontSize="11.5" fontWeight="600" fill={ink} {...halo}>
        {`target: p99 ITL ≤ ${targets.itlP99Ms} ms`}
      </text>
      <path d={path('itlP50', Y2)} fill="none" stroke={cat2} strokeWidth="1.9" />
      <path d={path('itlP99', Y2)} fill="none" stroke={accent} strokeWidth="3.2" />
      {points.map((p) => (
        <g key={p.rate}>
          <Marker shape="circle" cx={X(p.rate)} cy={Y2(p.itlP50)} r={3} stroke={cat2} />
          <Marker shape="diamond" cx={X(p.rate)} cy={Y2(p.itlP99)} r={3.4} stroke={accent} />
        </g>
      ))}
      <text x={pr - 8} y={Y2(last.itlP50) + 22} textAnchor="end" fontSize="11.5" fill={ink}>
        p50 flattens at about 100 ms:
      </text>
      <text x={pr - 8} y={Y2(last.itlP50) + 36} textAnchor="end" fontSize="11.5" fill={ink}>
        the batch is full
      </text>
      {lab2.map((l) => (
        <g key={l.id}>
          <line x1={pr + 2} y1={l.y} x2={pr + 6} y2={l.yl} stroke={edge} strokeWidth="1" />
          {tag(end, l.yl + 4, l.text, l.bold)}
        </g>
      ))}

      {/* ===== panel 3: throughput ===== */}
      {panelFrame(p3, 'throughput (requests finished per second)')}
      {[0, 10, 20, 30].map((v) => (
        <g key={v}>
          <line x1={pl} y1={Y3(v)} x2={pr} y2={Y3(v)} stroke={grid} strokeWidth="1" />
          <text x={pl - 8} y={Y3(v) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {v}
          </text>
        </g>
      ))}
      <text x="14" y={(p3.top + p3.bot) / 2} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink} transform={`rotate(-90 14 ${(p3.top + p3.bot) / 2})`}>
        requests/s
      </text>
      <path d={`M${X(0)} ${Y3(0)} L${X(last.rate)} ${Y3(last.rate)}`} stroke={cat3} strokeWidth="1.6" strokeDasharray="6 4" fill="none" />
      <line x1={pl} y1={Y3(ceiling.reqPerS)} x2={pr} y2={Y3(ceiling.reqPerS)} stroke={ink} strokeWidth="1.3" strokeDasharray="1.5 4" />
      <path d={path('tput', Y3)} fill="none" stroke={accent} strokeWidth="2.6" />
      {points.map((p) => (
        <Marker key={p.rate} shape="circle" cx={X(p.rate)} cy={Y3(p.tput)} r={3.2} stroke={accent} />
      ))}
      <text x={X(13)} y={Y3(5)} fontSize="11.5" fontWeight="700" fill={ink}>
        measured throughput
      </text>
      {tag(end, Y3(last.rate) + 4, 'offered = throughput', false)}
      {tag(end, Y3(ceiling.reqPerS) - 2, `30 s plateau ${ceiling.reqPerS.toFixed(1)} requests/s`, true)}
      {tag(end, Y3(ceiling.reqPerS) + 13, `(${grp(ceiling.tokPerS)} tokens/s)`, true)}

      {/* x axis */}
      {xt.map((r) => (
        <text key={r} x={X(r)} y={p3.bot + 18} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          {r}
        </text>
      ))}
      <text x={(pl + pr) / 2} y={p3.bot + 38} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
        offered rate (requests per second)
      </text>
      <text x="20" y="690" fontSize="11.5" fill={quiet}>
        {`open loop, Poisson arrivals, ${run.nIn} tokens in and out, ${run.durationS} s per rate (first ${run.warmupDropped} s dropped); vLLM 0.34.0 on an RTX 3060`}
      </text>
    </svg>
  );
}
