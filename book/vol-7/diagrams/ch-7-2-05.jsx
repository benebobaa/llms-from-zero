// Ch 7.2, part 3: energy per output token against output tokens per second, closed loop and open loop, with the board power below.
// Every plotted value and ratio comes from ch-7-2-05.props.json (data/make-props.py, from data/lab-7-2-cost/concurrency-power.csv,
// power-sweep.csv and idle-power.csv; RTX 3060, vLLM 0.34.0).
import { C, mono, grp, logScale, linScale, Marker, halo, HatchDef } from './kit.jsx';

export default function Ch7205Energy({ closed = [], open = [], idleW, limitW, closedRatio, openSpan }) {
  const { edge, grid, accent, cat2, ink, quiet, bg, tint } = C;
  const panels = [
    { id: 'c', x0: 62, x1: 382, title: 'closed loop, users in flight', pts: closed },
    { id: 'o', x0: 420, x1: 740, title: 'open loop, offered rate', pts: open },
  ];
  const top = 70;
  const bot = 262;
  const sTop = 276;
  const sBot = 346;
  const Y = logScale(0.04, 4, bot, top);
  const W = linScale(0, 180, sBot, sTop);

  const lblClosed = (p, i) => (i === 0 ? '1 user' : i === closed.length - 1 ? `${p.label} users` : [2, 4, 6].includes(i) ? p.label : null);
  const lblOpen = (p, i) => ([0, 2, 4, 8, 12].includes(i) ? `${p.label}/s` : null);

  const band = (pn) => {
    const X = logScale(10, 30000, pn.x0, pn.x1);
    return { X0: X(openSpan.tokFrom), X1: X(openSpan.tokTo) };
  };
  const ob = band(panels[1]);

  return (
    <svg
      viewBox="0 0 760 520"
      role="img"
      aria-label={`Measured on an RTX 3060: energy per output token falls almost as fast as throughput rises, because the board power barely changes. Closed loop, 1 to 256 users: output tokens per second rise ${closedRatio.tokens} times (${grp(closedRatio.tokFrom, 1)} to ${grp(closedRatio.tokTo, 1)}), board power ${closedRatio.power} times (${closedRatio.wFrom} to ${closedRatio.wTo} W), energy per output token falls ${closedRatio.energy} times (arithmetic). Open loop, 4 to 18 requests per second: throughput ${openSpan.tokens} times (${grp(openSpan.tokFrom, 1)} to ${grp(openSpan.tokTo, 1)} tokens per second), power ${openSpan.power} times (${openSpan.wFrom} to ${openSpan.wTo} W). Idle with the model loaded is ${idleW} W, the power limit is ${limitW} W. Board power from nvidia-smi, the host is not included; closed loops fix the concurrency on purpose and are not a latency test.`}
      fontSize="13"
    >
      <HatchDef id="idle72" size={5} width={1} />
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        The card draws about the same power at 1 user as at 256
      </text>
      <text x="20" y="43" fontSize="12" fill={quiet}>
        energy per output token, log axis shared by both panels; measured
      </text>

      {/* open-loop band 4 to 18 requests/s */}
      <rect x={ob.X0} y={top} width={ob.X1 - ob.X0} height={sBot - top} fill={tint} />

      {panels.map((pn) => {
        const X = logScale(10, 30000, pn.x0, pn.x1);
        const isC = pn.id === 'c';
        const path = (key, Yf) => pn.pts.map((p, i) => `${i ? 'L' : 'M'}${X(p.tok).toFixed(1)} ${Yf(p[key]).toFixed(1)}`).join(' ');
        const lastP = pn.pts[pn.pts.length - 1];
        const firstP = pn.pts[0];
        return (
          <g key={pn.id}>
            <text x={pn.x0} y="62" fontSize="12.5" fontWeight="700" fill={ink}>
              {pn.title}
            </text>
            {/* energy panel */}
            {[0.04, 0.1, 1, 4].map((v) => (
              <g key={v}>
                <line x1={pn.x0} y1={Y(v)} x2={pn.x1} y2={Y(v)} stroke={grid} strokeWidth="1" />
                {isC && (
                  <text x={pn.x0 - 8} y={Y(v) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
                    {v}
                  </text>
                )}
              </g>
            ))}
            {[10, 100, 1000, 10000].map((v) => (
              <line key={v} x1={X(v)} y1={top} x2={X(v)} y2={sBot} stroke={grid} strokeWidth="1" />
            ))}
            <rect x={pn.x0} y={top} width={pn.x1 - pn.x0} height={bot - top} fill="none" stroke={edge} strokeWidth="1.1" />
            <path d={path('j', Y)} fill="none" stroke={accent} strokeWidth="2.6" />
            {pn.pts.map((p, i) => (
              <Marker key={p.label} shape={isC ? 'circle' : 'diamond'} cx={X(p.tok)} cy={Y(p.j)} r={isC ? 3.4 : 3.2} stroke={accent} />
            ))}
            {pn.pts.map((p, i) => {
              const t = isC ? lblClosed(p, i) : lblOpen(p, i);
              if (!t) return null;
              const x = X(p.tok);
              const y = Y(p.j);
              const right = isC ? i === pn.pts.length - 1 : i === pn.pts.length - 1;
              const belowLeft = !isC && i === 8;
              return (
                <text
                  key={`t${p.label}`}
                  x={right ? x + 8 : belowLeft ? x - 2 : x + 6}
                  y={right ? y + 4 : belowLeft ? y + 15 : y - 8}
                  textAnchor={belowLeft ? 'end' : 'start'}
                  fontSize="11.5"
                  fontWeight="600"
                  fill={ink}
                  {...halo}
                >
                  {t}
                </text>
              );
            })}

            {/* power strip */}
            <rect x={pn.x0} y={sTop} width={pn.x1 - pn.x0} height={sBot - sTop} fill="none" stroke={edge} strokeWidth="1.1" />
            <rect x={pn.x0} y={W(idleW)} width={pn.x1 - pn.x0} height={sBot - W(idleW)} fill="url(#idle72)" />
            <line x1={pn.x0} y1={W(limitW)} x2={pn.x1} y2={W(limitW)} stroke={ink} strokeWidth="1.3" strokeDasharray="1.5 4" />
            <text x={pn.x0 + 4} y={W(limitW) - 3} fontSize="11.5" fontWeight="600" fill={ink} {...halo}>
              {`limit ${limitW} W`}
            </text>
            <text x={pn.x1 - 4} y={sBot - 12} textAnchor="end" fontSize="11.5" fontWeight="600" fill={ink} {...halo}>
              {`idle: ${idleW} W`}
            </text>
            <path d={path('w', W)} fill="none" stroke={cat2} strokeWidth="1.5" />
            {pn.pts.map((p) => (
              <circle key={p.label} cx={X(p.tok)} cy={W(p.w)} r="1.8" fill={cat2} />
            ))}
            <text x={X(firstP.tok) + (isC ? -6 : 6)} y={W(firstP.w) + (isC ? 4 : 14)} textAnchor={isC ? 'end' : 'start'} fontSize="11.5" fill={ink} {...halo}>
              {`${firstP.w} W`}
            </text>
            <text x={X(lastP.tok) + 6} y={W(lastP.w) + 4} fontSize="11.5" fill={ink} {...halo}>
              {`${lastP.w} W`}
            </text>
            {isC && (
              <g>
                <text x={pn.x0 - 8} y={W(100) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
                  100
                </text>
                <text x={pn.x0 - 8} y={W(0) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
                  0
                </text>
                <line x1={pn.x0} y1={W(100)} x2={pn.x1} y2={W(100)} stroke={grid} strokeWidth="1" />
              </g>
            )}
            {[10, 100, 1000, 10000].map((v) => (
              <text key={v} x={X(v)} y={sBot + 18} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
                {grp(v)}
              </text>
            ))}
            <text x={(pn.x0 + pn.x1) / 2} y={sBot + 36} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
              output tokens per second (log)
            </text>
          </g>
        );
      })}
      <text x="14" y={(top + bot) / 2} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink} transform={`rotate(-90 14 ${(top + bot) / 2})`}>
        J per output token
      </text>
      <text x="14" y={(sTop + sBot) / 2} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink} transform={`rotate(-90 14 ${(sTop + sBot) / 2})`}>
        board W
      </text>
      <text x={ob.X0 + 3} y={top + 14} fontSize="11.5" fontWeight="700" fill={ink}>
        {`${openSpan.from} to ${openSpan.to}/s`}
      </text>
      {/* rings on the span ends */}
      {[openSpan.tokFrom, openSpan.tokTo].map((t) => {
        const X = logScale(10, 30000, panels[1].x0, panels[1].x1);
        const p = open.find((q) => q.tok === t);
        return <Marker key={t} shape="diamond" filled={false} cx={X(t)} cy={Y(p.j)} r={6.5} stroke={ink} sw={1.3} />;
      })}

      {/* annotations */}
      <g fontSize="12" fill={ink}>
        <text x="62" y="410" fontWeight="700">
          1 to 256 users (arithmetic)
        </text>
        <text x="62" y="426">{`${closedRatio.tokens} x the tokens (${grp(closedRatio.tokTo, 1)} / ${closedRatio.tokFrom})`}</text>
        <text x="62" y="442">{`${closedRatio.power} x the power (${closedRatio.wTo} / ${closedRatio.wFrom})`}</text>
        <text x="62" y="458">{`${closedRatio.energy} x less energy per token`}</text>
        <text x="420" y="410" fontWeight="700">
          {`${openSpan.from} to ${openSpan.to} requests/s (arithmetic)`}
        </text>
        <text x="420" y="426">{`throughput ${openSpan.tokens.toFixed(1)} x (${grp(openSpan.tokFrom, 1)} to ${grp(openSpan.tokTo, 1)} tokens/s)`}</text>
        <text x="420" y="442">{`power ${openSpan.power.toFixed(2)} x (${openSpan.wFrom} to ${openSpan.wTo} W)`}</text>
      </g>
      <text x="20" y="486" fontSize="11.5" fill={quiet}>
        Board power from nvidia-smi, one-second average; the host is not included. Closed loops fix the concurrency
      </text>
      <text x="20" y="502" fontSize="11.5" fill={quiet}>
        on purpose and are not a latency test. Unlabelled markers are the runs between the labelled ones.
      </text>
    </svg>
  );
}
