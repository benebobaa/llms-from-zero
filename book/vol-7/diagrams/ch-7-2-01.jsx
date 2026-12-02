// Ch 7.2 at a glance: capacity and cost per token are two divisions of the same measured sweep, plus a power meter.
// The numbers on the tags come from ch-7-2-01.props.json (data/make-props.py, from data/lab-7-1-serve/sweep-main.csv and
// data/lab-7-2-cost/*.csv). Outline style tells the kind: solid = measured, dashed = assumed, dotted grey = quoted.
import { C, ArrowDefs, mono, grp } from './kit.jsx';

export default function Ch7201AtAGlance({ thinkS, ratioLow, ratioHigh, priceRatio, dayUtilPct, prefillTimes, quotedDate }) {
  const { edge, accent, ink, quiet, bg, tint } = C;
  const measured = { stroke: ink, sw: 1.9, dash: undefined, fill: bg };
  const assumed = { stroke: edge, sw: 1.4, dash: '4 3', fill: bg };
  const quoted = { stroke: edge, sw: 1.4, dash: '1.5 3', fill: tint };
  const plain = { stroke: edge, sw: 1.3, dash: undefined, fill: bg };

  const box = (x, y, w, h, st, title, lines, key, mono2) => (
    <g key={key}>
      <rect x={x} y={y} width={w} height={h} rx="8" fill={st.fill} stroke={st.stroke} strokeWidth={st.sw} strokeDasharray={st.dash} />
      <text x={x + 10} y={y + 20} fontSize="13.5" fontWeight="700" fill={ink}>
        {title}
      </text>
      {lines.map((t, i) => (
        <text key={i} x={x + 10} y={y + 38 + i * 15} fontSize="12" fontFamily={mono2 && i === lines.length - 1 ? mono : undefined} fill={ink}>
          {t}
        </text>
      ))}
    </g>
  );
  const part = (x, y, n) => (
    <g>
      <rect x={x} y={y} width="46" height="18" rx="9" fill={accent} />
      <text x={x + 23} y={y + 13} textAnchor="middle" fontSize="11.5" fontWeight="700" fill={bg}>
        {`part ${n}`}
      </text>
    </g>
  );
  const chip = (x, y, w, h, st, lines, key) => (
    <g key={key}>
      <rect x={x} y={y} width={w} height={h} rx="6" fill={st.fill} stroke={st.stroke} strokeWidth={st.sw} strokeDasharray={st.dash} />
      {lines.map((t, i) => (
        <text key={i} x={x + 8} y={y + 16 + i * 14.5} fontSize="11.5" fontWeight={i === 0 ? 700 : 400} fill={ink}>
          {t}
        </text>
      ))}
    </g>
  );

  return (
    <svg
      viewBox="0 0 760 506"
      role="img"
      aria-label={`Ch 7.2 at a glance: capacity and cost per token are two divisions of the same measured sweep, plus a power meter. The Lab 7.1 sweep (p95 TTFT and throughput per offered rate) gives the capacity at a target, the highest measured rate with p95 TTFT at or below the target, and users equal rate times think time, assumed ${thinkS} seconds. The GPU power meter (nvidia-smi power.draw every 200 ms, board only, measured) gives energy per token, joules per token equal watts over tokens per second, and cost per million tokens equals H over 3,600 times T times 10 to the 6. H is card plus electricity (assumed) or a cloud price (quoted); T is capacity times utilisation (measured times assumed); the watts are measured. Input versus output token: prefill is compute-bound, decode is memory-bound and shared by the batch; an output token costs ${ratioLow} to ${ratioHigh} times an input token on a busy server (measured fit) and a provider list charges ${priceRatio} times (quoted, ${quotedDate}). Three failures: cost at peak served at ${dayUtilPct} percent, prefill ignored ${prefillTimes} times too optimistic, per request against per token. Not run here: other GPUs, wall power, several GPUs.`}
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Capacity and cost per token: two divisions of one measured sweep
      </text>

      {/* row A: the sweep and capacity */}
      {box(20, 56, 150, 90, measured, 'Lab 7.1 sweep', ['p95 TTFT and', 'throughput per', 'offered rate', 'sweep-main.csv'], 'a1', true)}
      {box(200, 56, 220, 90, plain, 'Capacity at a target', ['highest measured rate with', 'p95 TTFT <= target;', 'users = rate x think time'], 'a2')}
      <rect x="206" y="128" width="194" height="0" fill="none" />
      {part(366, 46, 1)}
      <rect x="450" y="76" width="90" height="50" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
      <text x="495" y="98" textAnchor="middle" fontSize="13.5" fontWeight="700" fill={ink}>
        Users
      </text>
      <text x="495" y="115" textAnchor="middle" fontSize="11.5" fill={ink}>
        rate x think
      </text>
      <g fill="none" stroke={edge} strokeWidth="1.5">
        <path d="M172 101 H196" markerEnd="url(#arrow)" />
        <path d="M422 101 H446" markerEnd="url(#arrow)" />
      </g>
      <rect x="206" y="152" width="0" height="0" />
      <rect x="448" y="132" width="94" height="20" rx="10" fill={bg} stroke={edge} strokeWidth="1.3" strokeDasharray="3 2.5" />
      <text x="495" y="146" textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
        {`think: assumed ${thinkS} s`}
      </text>

      {/* row B: power, energy, cost */}
      {box(20, 216, 150, 80, measured, 'GPU power meter', ['nvidia-smi power.draw', 'every 200 ms, board only'], 'b1')}
      {part(124, 206, 3)}
      <text x="25" y="316" fontSize="11.5" fontWeight="700" fill={ink}>
        measured
      </text>
      {box(200, 216, 110, 80, plain, 'Energy per token', ['J per token =', 'W / tokens per s'], 'b2')}
      {box(380, 216, 170, 80, plain, 'Cost per million', ['H / (3600 x T) x 10^6'], 'b3', true)}
      {part(504, 206, 2)}
      <g fill="none" stroke={edge} strokeWidth="1.5">
        <path d="M172 256 H196" markerEnd="url(#arrow)" />
        <path d="M312 256 H376" markerEnd="url(#arrow-dark)" />
        <path d="M410 148 V212" markerEnd="url(#arrow-dark)" />
        <path d="M465 340 V300" markerEnd="url(#arrow-dark)" />
      </g>
      <text x="344" y="246" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>
        measured
      </text>
      <text x="344" y="274" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>
        watts
      </text>
      <text x="418" y="172" fontSize="11.5" fontWeight="700" fill={ink}>
        T: capacity x
      </text>
      <text x="418" y="187" fontSize="11.5" fontWeight="700" fill={ink}>
        utilisation
      </text>
      <text x="418" y="202" fontSize="11.5" fill={ink}>
        (measured x assumed)
      </text>
      <text x="465" y="356" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>
        H: card + electricity (assumed)
      </text>
      <text x="465" y="371" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>
        or a cloud price (quoted)
      </text>
      {part(40, 340, 4)}
      <text x="94" y="353" fontSize="11.5" fill={ink}>
        utilisation sets T
      </text>

      {/* right: input vs output */}
      <rect x="570" y="56" width="170" height="290" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
      <text x="580" y="76" fontSize="13.5" fontWeight="700" fill={ink}>
        Input vs output token
      </text>
      {['prefill: compute-bound', 'decode: memory-bound,', 'shared by the batch'].map((t, i) => (
        <text key={t} x="580" y={96 + i * 15} fontSize="12" fill={ink}>
          {t}
        </text>
      ))}
      {chip(580, 150, 150, 74, measured, ['measured fit', `output token =`, `${ratioLow} to ${ratioHigh} x input`, 'token, busy server'], 'c1')}
      {chip(580, 236, 150, 66, quoted, [`quoted, ${quotedDate}`, 'provider list:', `output = ${priceRatio} x input`], 'c2')}
      {part(684, 46, 5)}

      {/* failures */}
      <text x="20" y="400" fontSize="12.5" fontWeight="700" fill={ink}>
        three ways to a wrong cost from right numbers
      </text>
      {[`cost at peak, served at ${dayUtilPct} %`, `prefill ignored: ${prefillTimes} x too optimistic`, 'per request vs per token'].map((t, i) => (
        <g key={t}>
          <rect x={20 + i * 244} y="410" width="232" height="34" rx="8" fill={bg} stroke={ink} strokeWidth="1.5" />
          <text x={20 + i * 244 + 12} y="432" fontSize="12.5" fontWeight="700" fill={ink}>
            {t}
          </text>
        </g>
      ))}
      {part(694, 400, 6)}

      <rect x="20" y="456" width="720" height="26" rx="13" fill={bg} stroke={edge} strokeWidth="1.3" strokeDasharray="5 3" />
      <text x="380" y="473" textAnchor="middle" fontSize="12.5" fill={ink}>
        not run here: other GPUs, wall power, several GPUs
      </text>
      <text x="20" y="499" fontSize="11.5" fill={quiet}>
        outline: solid = measured, dashed = assumed, dotted grey = quoted; arithmetic is written as a formula
      </text>
    </svg>
  );
}
