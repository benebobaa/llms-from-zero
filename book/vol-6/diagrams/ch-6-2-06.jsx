// Ch 6.2, part 7: measured throughput, time per token and time to first token against the number of concurrent users.
// Three small multiples sharing the x axis. All numbers come from ch-6-2-06.props.json (data/make-props.py, from
// data/lab-6-2-batching/concurrency.csv; vLLM 0.34.0, RTX 3060). The dashed model is the roofline column of that CSV.
import { C, mono, grp, logScale, linScale, Marker, halo } from './kit.jsx';

export default function Ch6206Concurrency({ rows = [], tpsRatio, tpotRatio, guideTokPerS, guideMs, at16, promptTokens, outputTokens }) {
  const { edge, grid, accent, cat2, cat3, ink, quiet } = C;
  const W = 760;
  const H = 668;
  const left = 74;
  const right = 590;
  const X = logScale(1, 64, left, right);
  const first = rows[0];
  const last = rows[rows.length - 1];
  const r16 = rows.find((r) => r.c === at16.c);

  const panels = [
    { top: 70, h: 150, max: 6000, ticks: [0, 2000, 4000, 6000], title: 'throughput, tokens per second (all users together)' },
    { top: 264, h: 130, max: 25, ticks: [0, 5, 10, 15, 20, 25], title: 'time per output token (TPOT), ms' },
    { top: 438, h: 130, max: 1800, ticks: [0, 600, 1200, 1800], title: 'time to first token (TTFT), ms' },
  ];
  const Ys = panels.map((p) => linScale(0, p.max, p.top + p.h, p.top));
  const line = (Y, key) => rows.map((r, i) => `${i === 0 ? 'M' : 'L'}${X(r.c).toFixed(1)} ${Y(r[key]).toFixed(1)}`).join('');
  const bottom = panels[2].top + panels[2].h;
  const fmt = (v) => grp(v, 1);

  const panelFrame = (p, i) => (
    <g key={i}>
      <text x={left} y={p.top - 9} fontSize="12.5" fontWeight="700" fill={ink}>
        {p.title}
      </text>
      {p.ticks.map((v) => (
        <g key={v}>
          <line x1={left} y1={Ys[i](v)} x2={right} y2={Ys[i](v)} stroke={grid} strokeWidth="1" />
          <text x={left - 8} y={Ys[i](v) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {grp(v)}
          </text>
        </g>
      ))}
      {rows.map((r) => (
        <line key={r.c} x1={X(r.c)} y1={p.top} x2={X(r.c)} y2={p.top + p.h} stroke={grid} strokeWidth="1" />
      ))}
      <rect x={left} y={p.top} width={right - left} height={p.h} fill="none" stroke={edge} strokeWidth="1.15" />
    </g>
  );

  const [Y1, Y2, Y3] = Ys;
  const endLabel = (x, y, bold, sub) => (
    <g>
      <text x={x} y={y} fontSize="12" fontWeight="700" fill={ink}>
        {bold}
      </text>
      {sub && (
        <text x={x} y={y + 14} fontSize="11.5" fill={quiet}>
          {sub}
        </text>
      )}
    </g>
  );

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`Measured on an RTX 3060 with vLLM 0.34.0, from 1 to ${last.c} concurrent users. Throughput rises from ${fmt(first.tps)} to ${fmt(last.tps)} tokens per second, ${tpsRatio} times for ${last.c} times the users, always below the roofline model's upper bound, which goes from ${fmt(first.roofTps)} to ${fmt(last.roofTps)}. Median time per output token rises from ${first.tpotMed} to ${last.tpotMed} ms, ${tpotRatio.toFixed(1)} times, with the 95th percentile at ${first.tpotP95} to ${last.tpotP95} ms; the guide of ${guideTokPerS} tokens per second per user is ${guideMs} ms. Median time to first token rises from ${first.ttftMed} to ${last.ttftMed} ms and its 95th percentile from ${first.ttftP95} to ${fmt(last.ttftP95)} ms, the fastest growing of the three. At ${at16.c} users the server gives ${grp(at16.tps)} tokens per second at ${at16.tpotMs} ms a token`}
      fontSize="13"
    >
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Measured: throughput and latency against concurrent users
      </text>
      {panels.map(panelFrame)}

      {/* x axis */}
      {rows.map((r) => (
        <text key={r.c} x={X(r.c)} y={bottom + 17} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          {r.c}
        </text>
      ))}
      <text x={(left + right) / 2} y={bottom + 37} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
        concurrent users C (closed loop, log scale)
      </text>

      {/* C = 16 guide through the three panels */}
      <path d={`M${X(at16.c)} ${panels[0].top - 4}V${bottom}`} stroke={ink} strokeWidth="1.2" strokeDasharray="1 4" fill="none" />
      <text x={X(at16.c) + 6} y={panels[0].top - 9} fontSize="11.5" fontWeight="700" fill={ink}>
        {`C = ${at16.c}: ${grp(at16.tps)} tokens/s, ${at16.tpotMs} ms a token`}
      </text>

      {/* top: throughput */}
      <path d={line(Y1, 'roofTps')} fill="none" stroke={cat3} strokeWidth="2" strokeDasharray="7 4" />
      {rows.map((r) => (
        <Marker key={`rf${r.c}`} shape="triangle" filled={false} cx={X(r.c)} cy={Y1(r.roofTps)} r={3.4} stroke={cat2} sw={1.3} />
      ))}
      <path d={line(Y1, 'tps')} fill="none" stroke={accent} strokeWidth="2.3" />
      {rows.map((r) => (
        <Marker key={`tp${r.c}`} shape="circle" filled cx={X(r.c)} cy={Y1(r.tps)} r={3.7} stroke={accent} sw={1.4} />
      ))}
      {endLabel(right + 10, Y1(last.roofTps) + 4, 'model: upper bound', `${fmt(last.roofTps)} (dashed)`)}
      {endLabel(right + 10, Y1(last.tps) + 4, 'measured', `${fmt(last.tps)} (solid)`)}
      <text x={left + 10} y={panels[0].top + 22} fontSize="15" fontWeight="700" fill={ink}>
        {`× ${tpsRatio}`}
      </text>
      <text x={left + 10} y={panels[0].top + 38} fontSize="11.5" fill={ink}>
        {`${fmt(first.tps)} to ${fmt(last.tps)} for C = 1 to ${last.c}`}
      </text>

      {/* middle: TPOT */}
      <path d={`M${left} ${Y2(guideMs)}H${right}`} stroke={ink} strokeWidth="1.4" strokeDasharray="1.5 4" fill="none" />
      <text x={left + 10} y={Y2(guideMs) - 6} fontSize="11.5" fill={ink} {...halo}>
        {`${guideMs.toFixed(2)} ms = ${guideTokPerS} tokens/s per user`}
      </text>
      <path d={line(Y2, 'tpotP95')} fill="none" stroke={cat2} strokeWidth="1.2" />
      {rows.map((r) => (
        <Marker key={`p95${r.c}`} shape="square" filled={false} cx={X(r.c)} cy={Y2(r.tpotP95)} r={2.5} stroke={cat2} sw={1.1} />
      ))}
      <path d={line(Y2, 'tpotMed')} fill="none" stroke={accent} strokeWidth="2.3" />
      {rows.map((r) => (
        <Marker key={`tm${r.c}`} shape="circle" filled cx={X(r.c)} cy={Y2(r.tpotMed)} r={3.7} stroke={accent} sw={1.4} />
      ))}
      {endLabel(right + 10, Y2(last.tpotP95) - 5, `p95 ${last.tpotP95}`, null)}
      {endLabel(right + 10, Y2(last.tpotMed) + 12, `median ${last.tpotMed}`, '(solid)')}
      <text x={left + 10} y={panels[1].top + 22} fontSize="15" fontWeight="700" fill={ink}>
        {`× ${tpotRatio.toFixed(1)}`}
      </text>
      <text x={left + 10} y={panels[1].top + 38} fontSize="11.5" fill={ink}>
        {`${first.tpotMed} to ${last.tpotMed} ms for C = 1 to ${last.c}`}
      </text>

      {/* bottom: TTFT */}
      <path d={line(Y3, 'ttftP95')} fill="none" stroke={cat2} strokeWidth="1.2" />
      {rows.map((r) => (
        <Marker key={`t95${r.c}`} shape="square" filled={false} cx={X(r.c)} cy={Y3(r.ttftP95)} r={2.5} stroke={cat2} sw={1.1} />
      ))}
      <path d={line(Y3, 'ttftMed')} fill="none" stroke={accent} strokeWidth="2.3" />
      {rows.map((r) => (
        <Marker key={`tt${r.c}`} shape="circle" filled cx={X(r.c)} cy={Y3(r.ttftMed)} r={3.7} stroke={accent} sw={1.4} />
      ))}
      {endLabel(right + 10, Y3(last.ttftP95) + 4, `p95 ${fmt(last.ttftP95)}`, '(thin, squares)')}
      {endLabel(right + 10, Y3(last.ttftMed) + 4, `median ${fmt(last.ttftMed)}`, '(solid)')}
      <text x={left + 10} y={panels[2].top + 22} fontSize="11.5" fill={ink}>
        {`median ${first.ttftMed} to ${last.ttftMed} ms; p95 ${first.ttftP95} to ${fmt(last.ttftP95)} ms`}
      </text>

      <text x="20" y={H - 28} fontSize="11.5" fill={quiet}>
        {`closed loop, ${promptTokens} prompt tokens, ${outputTokens} streamed tokens per request, max(8, 3C) requests, 2 runs;`}
      </text>
      <text x="20" y={H - 12} fontSize="11.5" fill={quiet}>
        vLLM 0.34.0 on an RTX 3060, float16; the upper bound is the roofline model of Ch 6.2 part 1, a model
      </text>
    </svg>
  );
}
