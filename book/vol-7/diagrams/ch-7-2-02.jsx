// Ch 7.2, part 1: p95 TTFT against the offered rate with a dotted line at each target and the capacity where the curve meets it.
// Every plotted value comes from ch-7-2-02.props.json (data/make-props.py, from data/lab-7-1-serve/sweep-main.csv, data/lab-7-2-cost/power-sweep.csv
// and capacity.csv; RTX 3060, vLLM 0.34.0, open loop).
import { C, mono, grp, logScale, linScale, Marker, halo } from './kit.jsx';

export default function Ch7202Targets({ sweep = [], repeat = [], targets = [], gap, run }) {
  const { edge, grid, accent, cat2, ink, quiet, bg, tint } = C;
  const pl = 62;
  const pr = 590;
  const top = 60;
  const bot = 330;
  const X = linScale(0, 33, pl, pr);
  const Y = logScale(10, 20000, bot, top);
  const path = (pts) => pts.map((p, i) => `${i ? 'L' : 'M'}${X(p.rate).toFixed(1)} ${Y(p.p95).toFixed(1)}`).join(' ');
  const xt = sweep.map((p) => p.rate);
  const last = sweep[sweep.length - 1];
  const lastR = repeat[repeat.length - 1];

  // one drop per distinct capacity; targets sharing a capacity share the drop
  const caps = [...new Set(targets.map((t) => t.capacity))];
  const drops = caps.map((c) => ({ c, ts: targets.filter((t) => t.capacity === c).map((t) => t.targetMs) }));
  const dropLabel = (d) => `${d.ts.map((v) => grp(v)).join(' ms and ')} ms: ${d.c}`;

  const ends = [
    { id: 'a', y: Y(last.p95), text: 'Lab 7.1 sweep', bold: true },
    { id: 'b', y: Y(lastR.p95), text: 'Lab 7.2 repeat', bold: false },
  ].sort((p, q) => p.y - q.y);
  if (ends[1].y - ends[0].y < 18) {
    const m = (ends[0].y + ends[1].y) / 2;
    ends[0].y = m - 9;
    ends[1].y = m + 9;
  }

  return (
    <svg
      viewBox="0 0 760 450"
      role="img"
      aria-label={`Measured on an RTX 3060: p95 time to first token against the offered request rate, open loop, ${run.nIn} tokens in and ${run.nOut} out, vLLM 0.34.0, on a log axis. The Lab 7.1 sweep runs from ${sweep[0].p95} ms at ${sweep[0].rate} requests per second to ${grp(last.p95, 1)} ms at ${last.rate}. Dotted lines mark the targets ${targets.map((t) => grp(t.targetMs)).join(', ')} ms; the highest measured rate that meets each is ${targets.map((t) => t.capacity).join(', ')} requests per second. The 500 ms and 1,000 ms targets share the capacity ${targets[2].capacity}. There is no measured rate between ${gap.from} requests per second (${gap.p95From} ms) and ${gap.to} (${grp(gap.p95To, 1)} ms). A dashed second series, the Lab 7.2 repeat, follows the same shape.`}
      fontSize="13"
    >
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Each target cuts the curve at a different rate
      </text>
      <text x="20" y="44" fontSize="12" fill={quiet}>
        p95 time to first token against the offered rate; log axis; measured
      </text>

      {/* the unmeasured band */}
      <rect x={X(gap.from)} y={top} width={X(gap.to) - X(gap.from)} height={bot - top} fill={tint} />
      {/* grid and frame */}
      {xt.map((r) => (
        <line key={r} x1={X(r)} y1={top} x2={X(r)} y2={bot} stroke={grid} strokeWidth="1" />
      ))}
      {[10, 100, 1000, 10000].map((v) => (
        <g key={v}>
          <line x1={pl} y1={Y(v)} x2={pr} y2={Y(v)} stroke={grid} strokeWidth="1" />
          <text x={pl - 8} y={Y(v) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {grp(v)}
          </text>
        </g>
      ))}
      <rect x={pl} y={top} width={pr - pl} height={bot - top} fill="none" stroke={edge} strokeWidth="1.1" />
      <text x="14" y={(top + bot) / 2} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink} transform={`rotate(-90 14 ${(top + bot) / 2})`}>
        p95 TTFT, ms
      </text>

      {/* target lines with their drops */}
      {targets.map((t) => (
        <g key={t.targetMs}>
          <line x1={pl} y1={Y(t.targetMs)} x2={pr} y2={Y(t.targetMs)} stroke={ink} strokeWidth="1.3" strokeDasharray="1.5 4" />
          <text x={pr + 8} y={Y(t.targetMs) + 4} fontSize="11.5" fontWeight="600" fill={ink}>
            {`target ${grp(t.targetMs)} ms`}
          </text>
        </g>
      ))}
      {drops.map((d) => (
        <line key={d.c} x1={X(d.c)} y1={Y(Math.max(...d.ts))} x2={X(d.c)} y2={bot} stroke={ink} strokeWidth="1.6" />
      ))}

      {/* series */}
      <path d={path(repeat)} fill="none" stroke={cat2} strokeWidth="1.4" strokeDasharray="6 3.5" />
      {repeat.map((p) => (
        <Marker key={p.rate} shape="square" filled={false} cx={X(p.rate)} cy={Y(p.p95)} r={2.8} stroke={cat2} sw={1.2} />
      ))}
      <path d={path(sweep)} fill="none" stroke={accent} strokeWidth="2.8" />
      {sweep.map((p) => (
        <Marker key={p.rate} shape="circle" cx={X(p.rate)} cy={Y(p.p95)} r={3.4} stroke={accent} />
      ))}
      {ends.map((l) => (
        <text key={l.id} x={pr + 8} y={l.y + 4} fontSize="11.5" fontWeight={l.bold ? '700' : '500'} fill={l.bold ? ink : quiet}>
          {l.text}
        </text>
      ))}

      <path d={`M${X(gap.from) - 8} 104 H${(X(gap.from) + X(gap.to)) / 2}`} stroke={ink} strokeWidth="1" fill="none" />
      <circle cx={(X(gap.from) + X(gap.to)) / 2} cy="104" r="2" fill={ink} />
      <text x={X(gap.from) - 14} y="96" textAnchor="end" fontSize="12" fontWeight="600" fill={ink} {...halo}>
        no measured rate here:
      </text>
      <text x={X(gap.from) - 14} y="112" textAnchor="end" fontSize="12" fill={ink} {...halo}>
        {`${gap.p95From} ms at ${gap.from}, ${grp(gap.p95To, 1)} ms at ${gap.to}`}
      </text>

      {/* x axis: rates, then capacities */}
      {xt.map((r) => (
        <text key={r} x={X(r)} y={bot + 17} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          {r}
        </text>
      ))}
      <text x={pl} y={bot + 36} fontSize="12" fontWeight="600" fill={ink}>
        offered rate, requests per second
      </text>
      <text x={X(caps[caps.length - 1]) + 26} y={bot + 63} fontSize="12" fontWeight="600" fill={ink}>
        capacity at each target, requests/s
      </text>
      {drops.map((d) => (
        <g key={d.c}>
          <line x1={X(d.c)} y1={bot + 41} x2={X(d.c)} y2={bot + 48} stroke={ink} strokeWidth="1.2" />
          <rect x={X(d.c) - 14} y={bot + 48} width="28" height="20" rx="10" fill={bg} stroke={ink} strokeWidth="1.3" />
          <text x={X(d.c)} y={bot + 62} textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
            {d.c}
          </text>
        </g>
      ))}
      {drops.map((d, i) => (
        <text
          key={`l${d.c}`}
          x={i === drops.length - 1 ? X(d.c) + 6 : X(d.c) - 6}
          y={bot - 8}
          textAnchor={i === drops.length - 1 ? 'start' : 'end'}
          fontSize="11.5"
          fontWeight="600"
          fill={ink}
          {...halo}
        >
          {dropLabel(d)}
        </text>
      ))}

      <text x="20" y="420" fontSize="12" fill={quiet}>
        {`open loop, Poisson arrivals, ${run.nIn} tokens in and out; vLLM 0.34.0 on an RTX 3060`}
      </text>
      <text x="20" y="438" fontSize="12" fill={quiet}>
        The repeat is a lower bound above the knee: a request with no first token counts at the time it had waited.
      </text>
    </svg>
  );
}
