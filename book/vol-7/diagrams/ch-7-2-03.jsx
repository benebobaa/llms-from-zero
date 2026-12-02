// Ch 7.2, part 1: capacity at four p95 TTFT targets, in requests per second (bars) and in users at the assumed think time (dashed tags).
// Every number comes from ch-7-2-03.props.json (data/make-props.py, from data/lab-7-2-cost/capacity.csv, assumptions-and-prices.csv
// and data/lab-7-1-serve/sweep-main.csv).
import { C, mono, grp, linScale, halo } from './kit.jsx';

export default function Ch7203Capacity({ bars = [], ceiling, thinkS, strip }) {
  const { edge, grid, ink, quiet, bg, tint } = C;
  const pl = 70;
  const slot = 92;
  const bw = 58;
  const pr = pl + slot * bars.length;
  const bot = 330;
  const top = 96;
  const Y = linScale(0, 26, bot, top);
  const cx = (i) => pl + slot * i + slot / 2;
  const sx = 580;
  const sw = 160;

  return (
    <svg
      viewBox="0 0 760 440"
      role="img"
      aria-label={`Capacity at four p95 time-to-first-token targets, measured on an RTX 3060: ${bars.map((b) => `${grp(b.targetMs)} ms ${b.capacity} requests per second`).join(', ')}. The highest measured rate that meets each target; the last two are the same rate, ${bars[2].capacity}, an offered rate, while the ceiling of completed throughput is ${ceiling.reqPerS.toFixed(1)} requests per second. At an assumed think time of ${thinkS} seconds per user these are ${bars.map((b) => grp(b.users)).join(', ')} users. The next measured rate after each capacity is ${bars.map((b) => `${b.nextRate} (${grp(b.nextP95, 1)} ms)`).join(', ')}. The same ${strip.rate} requests per second serves ${strip.rows.map((r) => `${grp(r.users)} users at ${r.thinkS} seconds`).join(', ')} (arithmetic).`}
      fontSize="13"
    >
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        A tight target costs capacity; a loose one buys almost nothing
      </text>
      <rect x="20" y="40" width="30" height="18" rx="9" fill={bg} stroke={edge} strokeWidth="1.3" strokeDasharray="3 2.5" />
      <text x="58" y="53" fontSize="12" fill={ink}>
        {`dashed tag = assumed: one request a minute per user (think time ${thinkS} s); bars = measured`}
      </text>

      {/* y axis */}
      {[0, 5, 10, 15, 20, 25].map((v) => (
        <g key={v}>
          <line x1={pl} y1={Y(v)} x2={pr} y2={Y(v)} stroke={grid} strokeWidth="1" />
          <text x={pl - 8} y={Y(v) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {v}
          </text>
        </g>
      ))}
      <text x="14" y={(top + bot) / 2} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink} transform={`rotate(-90 14 ${(top + bot) / 2})`}>
        requests per second
      </text>
      <line x1={pl} y1={bot} x2={pr} y2={bot} stroke={edge} strokeWidth="1.2" />

      {/* ceiling */}
      <line x1={pl} y1={Y(ceiling.reqPerS)} x2={pr + 8} y2={Y(ceiling.reqPerS)} stroke={ink} strokeWidth="1.3" strokeDasharray="1.5 4" />
      <text x={pr + 12} y={Y(ceiling.reqPerS) - 1} fontSize="11.5" fontWeight="700" fill={ink}>
        {`${ceiling.reqPerS.toFixed(1)} requests/s`}
      </text>
      <text x={pr + 12} y={Y(ceiling.reqPerS) + 13} fontSize="11.5" fontWeight="700" fill={ink}>
        ceiling (Lab 7.1)
      </text>

      {/* bars, tags, labels */}
      {bars.map((b, i) => (
        <g key={b.targetMs}>
          <rect x={cx(i) - bw / 2} y={Y(b.capacity)} width={bw} height={bot - Y(b.capacity)} fill={tint} stroke={ink} strokeWidth="1.6" />
          <text x={cx(i)} y={Y(b.capacity) + 20} textAnchor="middle" fontSize="15" fontWeight="700" fill={ink}>
            {b.capacity}
          </text>
          <rect x={cx(i) - 42} y={Y(b.capacity) - 32} width="84" height="22" rx="11" fill={bg} stroke={edge} strokeWidth="1.3" strokeDasharray="3 2.5" />
          <text x={cx(i)} y={Y(b.capacity) - 17} textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
            {`${grp(b.users)} users`}
          </text>
          <text x={cx(i)} y={bot + 20} textAnchor="middle" fontSize="13" fontWeight="700" fill={ink}>
            {`${grp(b.targetMs)} ms`}
          </text>
          <text x={cx(i)} y={bot + 37} textAnchor="middle" fontSize="11.5" fill={ink}>
            {`next: ${b.nextRate}/s`}
          </text>
          <text x={cx(i)} y={bot + 52} textAnchor="middle" fontSize="11.5" fill={ink}>
            {`p95 ${grp(b.nextP95, 1)} ms`}
          </text>
        </g>
      ))}
      <text x={pl} y={bot + 76} fontSize="12" fill={quiet}>
        Under each bar: the p95 TTFT target, then the next measured rate and its p95 (Lab 7.1 sweep, measured).
      </text>

      {/* think-time strip */}
      <rect x={sx} y={top - 6} width={sw} height="150" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
      <text x={sx + 12} y={top + 14} fontSize="13" fontWeight="700" fill={ink}>
        same capacity,
      </text>
      <text x={sx + 12} y={top + 30} fontSize="13" fontWeight="700" fill={ink}>
        other think times
      </text>
      <text x={sx + 12} y={top + 48} fontSize="11.5" fill={quiet}>
        {`at the ${strip.rate} requests/s bar`}
      </text>
      {strip.rows.map((r, i) => (
        <g key={r.thinkS}>
          <text x={sx + 12} y={top + 72 + i * 20} fontSize="12" fill={ink}>
            {`${r.thinkS} s`}
          </text>
          <text x={sx + 52} y={top + 72 + i * 20} fontSize="12" fill={ink}>
            →
          </text>
          <text x={sx + sw - 12} y={top + 72 + i * 20} textAnchor="end" fontSize="12.5" fontWeight="700" fill={ink}>
            {`${grp(r.users)} users`}
          </text>
        </g>
      ))}
      <text x={sx + 12} y={top + 134} fontSize="11.5" fill={quiet}>
        arithmetic: rate × think time
      </text>

      <text x="20" y="410" fontSize="12" fill={quiet}>
        The bar is the offered rate that met the target; the ceiling is completed throughput, so a bar can stand above it.
      </text>
      <text x="20" y="428" fontSize="12" fill={quiet}>
        {`Users = rate × think time; the ${thinkS} s is an assumption, change it in the calculator.`}
      </text>
    </svg>
  );
}
