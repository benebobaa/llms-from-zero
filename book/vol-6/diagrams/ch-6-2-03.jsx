// Ch 6.2, part 3: static batching against continuous batching. Left: a schematic of 8 requests of 3, 5, 9, 14, 4, 6,
// 7 and 10 steps in 4 slots (the step counts and percentages are counted from these lengths; ch-6-2-03.props.json).
// Right: the measured throughput of the Lab 6.2 mixed workload (data/lab-6-2-batching/static-vs-continuous.csv).
import { C, grp, linScale, HatchDef, ArrowDefs, halo } from './kit.jsx';

export default function Ch6203StaticContinuous({ slots, lengths = [], schedule, staticPct, continuousPct, usefulSteps, bars = [], ratio, usefulTokens, slotSteps, slotPct }) {
  const { edge, grid, accent, cat3, cat4, ink, quiet, bg, tint } = C;
  const H = 512;
  const x0 = 66;
  const totalMax = Math.max(schedule.staticSteps, schedule.continuousSteps);
  const sx = (s) => x0 + (s * (440 - x0)) / schedule.staticSteps;
  const rowH = 24;

  const fillFor = (req) => (req < slots ? cat4 : tint);

  const panel = (y0, title, entries, total, pct, kind) => {
    const rows = Array.from({ length: slots }, (_, i) => i);
    const idle = [];
    if (kind === 'static') {
      entries.forEach((e) => {
        if (e.batchEnd > e.start + e.len) idle.push({ slot: e.slot, from: e.start + e.len, to: e.batchEnd });
      });
    } else {
      rows.forEach((r) => {
        const end = Math.max(...entries.filter((e) => e.slot === r).map((e) => e.start + e.len));
        if (end < total) idle.push({ slot: r, from: end, to: total });
      });
    }
    const yAt = (r) => y0 + 22 + r * (rowH + 4);
    const bottom = yAt(slots - 1) + rowH;
    return (
      <g>
        <text x="20" y={y0 + 6} fontSize="13.5" fontWeight="700" fill={ink}>
          {title}
        </text>
        {rows.map((r) => (
          <text key={r} x="58" y={yAt(r) + 16} textAnchor="end" fontSize="11.5" fill={quiet}>
            {`slot ${r + 1}`}
          </text>
        ))}
        {idle.map((d, i) => (
          <g key={i}>
            <rect x={sx(d.from)} y={yAt(d.slot)} width={sx(d.to) - sx(d.from)} height={rowH} fill="url(#c62-03-hatch)" stroke={edge} strokeWidth="0.8" />
            {sx(d.to) - sx(d.from) >= 40 && (
              <text x={(sx(d.from) + sx(d.to)) / 2} y={yAt(d.slot) + 16} textAnchor="middle" fontSize="11.5" fontStyle="italic" fill={ink} {...halo}>
                idle
              </text>
            )}
          </g>
        ))}
        {entries.map((e) => (
          <g key={e.req}>
            <rect x={sx(e.start)} y={yAt(e.slot)} width={sx(e.start + e.len) - sx(e.start)} height={rowH} fill={fillFor(e.req)} stroke={ink} strokeWidth="1.2" />
            <text x={(sx(e.start) + sx(e.start + e.len)) / 2} y={yAt(e.slot) + 16} textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
              {`r${e.req + 1} · ${e.len}`}
            </text>
          </g>
        ))}
        <line x1={x0} y1={bottom + 4} x2={440} y2={bottom + 4} stroke={edge} strokeWidth="1.1" />
        {Array.from({ length: Math.floor(total / 4) + 1 }, (_, i) => i * 4).map((t) => (
          <g key={t}>
            <line x1={sx(t)} y1={bottom + 4} x2={sx(t)} y2={bottom + 9} stroke={edge} strokeWidth="1.1" />
            <text x={sx(t)} y={bottom + 22} textAnchor="middle" fontSize="11.5" fill={quiet}>
              {t}
            </text>
          </g>
        ))}
        <line x1={sx(total)} y1={yAt(0) - 4} x2={sx(total)} y2={bottom + 9} stroke={ink} strokeWidth="1.3" strokeDasharray="4 3" />
        <text x="20" y={bottom + 44} fontSize="12" fill={ink}>
          <tspan fontWeight="700">{`total steps: ${total}`}</tspan>
          {`   ·   slots doing useful work: ${usefulSteps} of ${slots * total} = ${pct} %`}
        </text>
      </g>
    );
  };

  // right: bar chart
  const cl = 500;
  const cr = 742;
  const ctop = 96;
  const cbot = 316;
  const Y = linScale(0, 500, cbot, ctop);
  const colX = [cl + 40, cl + 116, cl + 192];
  const bw = 52;
  const tone = [cat4, cat3, accent];
  const waves = bars[1];
  const cont = bars[2];
  const wrap = (t) => {
    const words = t.split(' ');
    const out = [];
    let cur = '';
    words.forEach((w) => {
      if ((cur + ' ' + w).trim().length > 12) {
        out.push(cur);
        cur = w;
      } else cur = (cur + ' ' + w).trim();
    });
    out.push(cur);
    return out;
  };

  return (
    <svg
      viewBox={`0 0 760 ${H}`}
      role="img"
      aria-label={`Static against continuous batching. Schematic, 8 requests of ${lengths.join(', ')} steps in ${slots} slots. Static: two batches of ${slots}; each request leaves its slot idle until the longest in its batch ends, so the schedule takes ${schedule.staticSteps} steps and ${staticPct} percent of the slots do useful work. Continuous: when a request ends the next waiting request starts in that slot at the next step, so it takes ${schedule.continuousSteps} steps and ${continuousPct} percent of the slots do useful work. Measured on an RTX 3060 on the mixed workload of ${usefulTokens} useful tokens: hand loop with static batches of 8, ${bars[0].tokPerS} tokens per second; vLLM in waves of 8, ${waves.tokPerS}; vLLM continuous with 8 in flight, ${cont.tokPerS}, which is ${ratio} times the waves. Static batches of 8 on this workload use ${grp(usefulTokens)} of ${grp(slotSteps)} slot-steps, ${slotPct} percent`}
      fontSize="13"
    >
      <ArrowDefs />
      <defs>
        <HatchDef id="c62-03-hatch" size={6} width={1} />
      </defs>
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Static against continuous batching
      </text>
      <text x="20" y="46" fontSize="12" fill={quiet}>
        {`schematic: the same ${lengths.length} requests (r1 to r${lengths.length}, label = steps), ${slots} slots, x = decode steps, in arrival order`}
      </text>

      {panel(78, `static: two batches of ${slots}, the second starts when the first ends`, schedule.static, schedule.staticSteps, staticPct, 'static')}
      {panel(268, 'continuous: a finished slot is refilled at the next step', schedule.continuous, schedule.continuousSteps, continuousPct, 'continuous')}

      <text x="20" y={H - 14} fontSize="11.5" fill={quiet}>
        {`percentages: ${usefulSteps} steps of work (${lengths.join(' + ')}) over slots × steps, counted from the drawing`}
      </text>

      {/* right: measured */}
      <text x={cl - 24} y="78" fontSize="13.5" fontWeight="700" fill={ink}>
        measured: useful tokens per second
      </text>
      {[0, 100, 200, 300, 400, 500].map((v) => (
        <g key={v}>
          <line x1={cl} y1={Y(v)} x2={cr} y2={Y(v)} stroke={grid} strokeWidth="1" />
          <text x={cl - 6} y={Y(v) + 4} textAnchor="end" fontSize="11.5" fill={quiet}>
            {v}
          </text>
        </g>
      ))}
      <line x1={cl} y1={ctop} x2={cl} y2={cbot} stroke={edge} strokeWidth="1.15" />
      <line x1={cl} y1={cbot} x2={cr} y2={cbot} stroke={edge} strokeWidth="1.15" />
      {bars.map((b, i) => (
        <g key={b.label}>
          <rect x={colX[i] - bw / 2} y={Y(b.tokPerS)} width={bw} height={cbot - Y(b.tokPerS)} fill={tone[i]} stroke={ink} strokeWidth="1.3" strokeDasharray={i === 0 ? '5 3' : undefined} />
          <text x={colX[i]} y={Y(b.tokPerS) - 6} textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
            {b.tokPerS.toFixed(1)}
          </text>
          {wrap(b.label).map((t, k) => (
            <text key={k} x={colX[i]} y={cbot + 17 + k * 14} textAnchor="middle" fontSize="11.5" fill={ink}>
              {t}
            </text>
          ))}
        </g>
      ))}
      {/* the ratio between the two vLLM bars */}
      <line x1={colX[1] + bw / 2} y1={Y(waves.tokPerS)} x2={colX[2] - bw / 2} y2={Y(waves.tokPerS)} stroke={ink} strokeWidth="1.2" strokeDasharray="3 3" />
      <path d={`M${(colX[1] + colX[2]) / 2} ${Y(waves.tokPerS)}V${Y(cont.tokPerS) + 2}`} stroke={ink} strokeWidth="1.6" fill="none" markerEnd="url(#arrow)" />
      <text x={(colX[1] + colX[2]) / 2 - 7} y={(Y(waves.tokPerS) + Y(cont.tokPerS)) / 2 + 5} textAnchor="end" fontSize="14" fontWeight="700" fill={ink}>
        {`${ratio.toFixed(2)} ×`}
      </text>
      <text x={cl - 24} y="394" fontSize="11.5" fill={quiet}>
        the first bar is another engine (a Python-bound
      </text>
      <text x={cl - 24} y="409" fontSize="11.5" fill={quiet}>
        loop, dashed outline): compare the two vLLM bars
      </text>
      <text x={cl - 24} y="434" fontSize="11.5" fill={ink}>
        {`static batches of 8 on this workload: ${grp(usefulTokens)} of`}
      </text>
      <text x={cl - 24} y="449" fontSize="11.5" fill={ink}>
        {`${grp(slotSteps)} slot-steps useful = ${slotPct} % (arithmetic)`}
      </text>
      <text x={cl - 24} y="474" fontSize="11.5" fill={quiet}>
        32 requests, 128-token prompts; Lab 6.2, RTX 3060
      </text>
    </svg>
  );
}
