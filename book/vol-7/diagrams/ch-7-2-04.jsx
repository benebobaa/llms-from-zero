// Ch 7.2, part 2: the cost formula taken apart. Every number comes from ch-7-2-04.props.json (data/make-props.py, from
// data/lab-7-2-cost/assumptions-and-prices.csv, cost-per-mtok.csv and capacity.csv). Kinds of number: measured = solid outline,
// assumed = dashed outline, quoted = grey fill with a dotted outline, arithmetic = bold text without a box.
import { C, mono, grp } from './kit.jsx';

export default function Ch7204Formula({
  card, years, kwh, watts, targetMs, capacityTokPerS, cardPerHour, powerPerHour, ownedPerHour, ownedPerMillion, secure, community, url, quotedDate,
}) {
  const { edge, ink, quiet, bg, tint } = C;
  const money = (v, d = 4) => v.toFixed(d);
  const lx = 20;
  const lw = 420;
  const rx = 460;
  const rw = 280;

  // a labelled chip: kind decides the outline
  const chip = (x, y, w, kind, text, key) => {
    const style = {
      measured: { fill: bg, stroke: ink, sw: 1.9, dash: undefined },
      assumed: { fill: bg, stroke: edge, sw: 1.4, dash: '4 3' },
      quoted: { fill: tint, stroke: edge, sw: 1.4, dash: '1.5 3' },
    }[kind];
    return (
      <g key={key}>
        <rect x={x} y={y} width={w} height="22" rx="5" fill={style.fill} stroke={style.stroke} strokeWidth={style.sw} strokeDasharray={style.dash} />
        <text x={x + 8} y={y + 15} fontSize="12" fill={ink}>
          <tspan fontWeight="700">{`${kind}: `}</tspan>
          {text}
        </text>
      </g>
    );
  };

  const ay = 134;
  const by = ay + 144;
  const cy = by + 104;

  return (
    <svg
      viewBox="0 0 760 590"
      role="img"
      aria-label={`The cost formula taken apart: cost per million tokens equals H divided by 3,600 times T, times 1,000,000, where H is dollars per hour and T is output tokens per second. H comes from a card you own (card price over years times 8,760 hours plus the electricity price times the watts; assumed: ${card} dollars, ${years} years, ${kwh} dollars per kWh; measured: ${watts} W at the capacity at p95 ${targetMs} ms; arithmetic ${money(cardPerHour)} plus ${money(powerPerHour)} equals ${money(ownedPerHour)} dollars per hour), or from a cloud GPU by the hour (quoted, Runpod RTX 3090 24 GB: ${secure.perHour.toFixed(2)} dollars per hour Secure Cloud and ${community.perHour.toFixed(2)} Community Cloud, ${url}, ${quotedDate}, not this card), or from your invoice. T equals utilisation times capacity: capacity ${grp(capacityTokPerS, 1)} output tokens per second at p95 ${targetMs} ms is measured, utilisation is assumed. Results by arithmetic at 100 percent: owned ${money(ownedPerMillion)} dollars per million tokens, cloud stand-in ${money(secure.perMillion)} at ${secure.perHour.toFixed(2)} and ${money(community.perMillion)} at ${community.perHour.toFixed(2)}. Not in H: the host, the network, the building, the person.`}
      fontSize="13"
    >
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Cost per million tokens is H over tokens per hour
      </text>

      {/* the formula */}
      <rect x="20" y="40" width="720" height="52" rx="10" fill={bg} stroke={ink} strokeWidth="1.8" />
      <text x="380" y="73" textAnchor="middle" fontSize="15" fontWeight="700" fontFamily={mono} fill={ink}>
        cost per million tokens = H / (3600 x T) x 1,000,000
      </text>

      {/* legend */}
      <g>
        <rect x="20" y="100" width="22" height="14" rx="4" fill={bg} stroke={ink} strokeWidth="1.9" />
        <text x="48" y="112" fontSize="11.5" fill={ink}>measured</text>
        <rect x="124" y="100" width="22" height="14" rx="4" fill={bg} stroke={edge} strokeWidth="1.4" strokeDasharray="4 3" />
        <text x="152" y="112" fontSize="11.5" fill={ink}>assumed</text>
        <rect x="224" y="100" width="22" height="14" rx="4" fill={tint} stroke={edge} strokeWidth="1.4" strokeDasharray="1.5 3" />
        <text x="252" y="112" fontSize="11.5" fill={ink}>quoted</text>
        <text x="320" y="112" fontSize="11.5" fontWeight="700" fill={ink}>arithmetic</text>
        <text x="392" y="112" fontSize="11.5" fill={quiet}>= bold text, no box</text>
      </g>

      {/* H column */}
      <text x={lx} y={ay - 6} fontSize="13.5" fontWeight="700" fill={ink}>
        H: dollars per hour
      </text>
      <rect x={lx} y={ay} width={lw} height="132" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
      <text x={lx + 12} y={ay + 20} fontSize="13.5" fontWeight="700" fill={ink}>
        a card you own
      </text>
      <text x={lx + 12} y={ay + 37} fontSize="11.5" fontFamily={mono} fill={ink}>
        card price / (years x 8,760) + kWh price x watts
      </text>
      {chip(lx + 12, ay + 46, lw - 24, 'assumed', `card ${card.toFixed(0)} dollars, ${years} years, ${kwh.toFixed(2)} dollars per kWh`, 'o1')}
      {chip(lx + 12, ay + 74, lw - 24, 'measured', `${watts} W at the capacity at p95 ${targetMs} ms`, 'o2')}
      <text x={lx + 12} y={ay + 116} fontSize="12.5" fontWeight="700" fill={ink}>
        {`${money(cardPerHour)} + ${money(powerPerHour)} = ${money(ownedPerHour)} dollars per hour`}
      </text>
      <text x={lx + lw / 2} y={by - 5} textAnchor="middle" fontSize="12" fontWeight="700" fill={quiet}>
        or
      </text>

      <rect x={lx} y={by} width={lw} height="98" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
      <text x={lx + 12} y={by + 20} fontSize="13.5" fontWeight="700" fill={ink}>
        a cloud GPU by the hour
      </text>
      {chip(lx + 12, by + 28, lw - 24, 'quoted', `Runpod RTX 3090 24 GB, fetched ${quotedDate}`, 'c1')}
      <text x={lx + 12} y={by + 68} fontSize="12" fill={ink}>
        {`${secure.perHour.toFixed(2)} dollars per hour (Secure Cloud), ${community.perHour.toFixed(2)} (Community Cloud)`}
      </text>
      <text x={lx + 12} y={by + 85} fontSize="11.5" fill={quiet}>
        {`${url}. Not this card: its speed is not measured.`}
      </text>
      <text x={lx + lw / 2} y={cy - 5} textAnchor="middle" fontSize="12" fontWeight="700" fill={quiet}>
        or
      </text>

      <rect x={lx} y={cy} width={lw} height="40" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
      <text x={lx + 12} y={cy + 25} fontSize="13.5" fontWeight="700" fill={ink}>
        your invoice
      </text>
      <text x={lx + 112} y={cy + 25} fontSize="12" fill={ink}>
        whatever it says per hour
      </text>

      {/* T column */}
      <text x={rx} y={ay - 6} fontSize="13.5" fontWeight="700" fill={ink}>
        T: output tokens per second
      </text>
      <rect x={rx} y={ay} width={rw} height="190" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
      <text x={rx + 12} y={ay + 20} fontSize="13.5" fontWeight="700" fontFamily={mono} fill={ink}>
        T = utilisation x capacity
      </text>
      {chip(rx + 12, ay + 34, rw - 24, 'measured', `${grp(capacityTokPerS, 1)} tokens/s`, 't1')}
      <text x={rx + 12} y={ay + 72} fontSize="12" fill={ink}>
        {`capacity at p95 TTFT ${targetMs} ms`}
      </text>
      {chip(rx + 12, ay + 88, rw - 24, 'assumed', 'utilisation: your traffic', 't2')}
      <text x={rx + 12} y={ay + 126} fontSize="12" fill={ink}>
        half the load, twice the cost
      </text>
      <text x={rx + 12} y={ay + 142} fontSize="12" fill={ink}>
        per token: the hour costs the same
      </text>
      <text x={rx + 12} y={ay + 172} fontSize="11.5" fill={quiet}>
        results below: 100 % utilisation
      </text>

      {/* results */}
      <text x="20" y={cy + 70} fontSize="12.5" fontWeight="700" fill={ink}>
        worked result, dollars per million output tokens (arithmetic on the numbers above, cost-per-mtok.csv)
      </text>
      {[
        { a: `owned card: ${money(ownedPerMillion)}`, b: `H = ${money(ownedPerHour)}` },
        { a: `cloud at ${secure.perHour.toFixed(2)}: ${money(secure.perMillion)}`, b: 'quoted H, not this card' },
        { a: `cloud at ${community.perHour.toFixed(2)}: ${money(community.perMillion)}`, b: 'quoted H, not this card' },
      ].map((r, i) => (
        <g key={i}>
          <rect x={20 + i * 244} y={cy + 80} width="232" height="46" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
          <text x={20 + i * 244 + 116} y={cy + 101} textAnchor="middle" fontSize="13" fontWeight="700" fill={ink}>
            {r.a}
          </text>
          <text x={20 + i * 244 + 116} y={cy + 118} textAnchor="middle" fontSize="11.5" fill={quiet}>
            {r.b}
          </text>
        </g>
      ))}

      <rect x="20" y={cy + 138} width="720" height="26" rx="13" fill={bg} stroke={edge} strokeWidth="1.3" strokeDasharray="5 3" />
      <text x="380" y={cy + 155} textAnchor="middle" fontSize="12.5" fill={ink}>
        not in H: the host, the network, the building, the person
      </text>
    </svg>
  );
}
