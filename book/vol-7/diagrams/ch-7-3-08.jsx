// Ch 7.3, part 6: time to first token and cache use against the number of users (vLLM 0.34.0, Lab 6.2's load test read
// again by Lab 7.3). Every number comes from ch-7-3-08.props.json (data/make-props.py, from serving-alerts.csv and
// lab-6-2-batching/server-startup.csv). The thresholds are policy (dashed); the cache column is arithmetic (hatched).
import { C, grp, pct1, logScale, linScale, Marker, HatchDef, halo } from './kit.jsx';

export default function Ch7308Serving({ rows = [], sloMs, idleMs, idleMultiple, idleLimitMs, cacheAlertPct, kvTokens, cacheContext, cacheHolds, tokensPerRequest, tokensAtMax }) {
  const { edge, grid, accent, cat2, ink, quiet, bg } = C;
  const top = 84;
  const bot = 384;
  const X = logScale(1, 64, 70, 416);
  const Y = linScale(0, 1800, bot, top);
  const f1 = (v) => grp(v, 1);
  const last = rows[rows.length - 1] || {};
  const at = (u) => rows.find((r) => r.users === u) || {};
  const r32 = at(32);
  const under = sloMs - r32.p95;

  // right panel
  const bx0 = 566;
  const bp = 25;
  const BY = linScale(0, 100, bot, top);

  const pathOf = (key) => rows.map((r, i) => `${i === 0 ? 'M' : 'L'}${X(r.users).toFixed(1)} ${Y(r[key]).toFixed(1)}`).join(' ');
  const showPts = [1, 8, 32];

  return (
    <svg
      viewBox="0 0 760 498"
      role="img"
      aria-label={`Time to first token and cache use against the number of users, vLLM 0.34.0 on an RTX 3060, ${tokensPerRequest / 2} prompt and ${tokensPerRequest / 2} output tokens per request. Left: TTFT p50 and p95 for ${rows.map((r) => r.users).join(', ')} users; p95 is ${f1(at(1).p95)} ms at 1 user, ${f1(at(8).p95)} at 8, ${f1(r32.p95)} at 32 and ${f1(last.p95)} at ${last.users}. Policy line: p95 under ${grp(sloMs)} ms, which fires only at ${last.users} users, where ${pct1(last.shareOver1s)} percent of requests took over 1 s; at 32 users the p95 is ${f1(under)} ms under the line and no alert fires. Policy line: ${idleMultiple} times the idle p95 of ${f1(idleMs)} ms, ${f1(idleLimitMs)} ms, which fires from 8 users. Right: cache used, arithmetic, ${rows.map((r) => pct1(r.kvUsed)).join(', ')} percent, never near the ${cacheAlertPct} percent memory alert policy: ${last.users} users times ${tokensPerRequest} tokens is ${grp(tokensAtMax)} of ${grp(kvTokens)} tokens; the same cache holds ${cacheHolds} requests of ${grp(cacheContext)} tokens`}
      fontSize="13"
    >
      <defs>
        <HatchDef id="c73-08-hatch" size={6} width={1.4} />
      </defs>
      <text x="20" y="24" fontSize="15" fontWeight="600" fill={ink}>
        The first-token alert fires at 64 users; the memory alert never fires
      </text>
      <text x="20" y="56" fontSize="12.5" fontWeight="600" fill={ink}>time to first token (TTFT), measured</text>
      <text x="530" y="56" fontSize="12.5" fontWeight="600" fill={ink}>cache used, arithmetic</text>

      {/* left panel axes */}
      {[0, 500, 1000, 1500].map((v) => (
        <g key={v}>
          <line x1="70" y1={Y(v)} x2="416" y2={Y(v)} stroke={grid} strokeWidth="1" />
          <text x="62" y={Y(v) + 4} textAnchor="end" fontSize="11.5" fill={quiet}>{grp(v)}</text>
        </g>
      ))}
      {rows.map((r) => (
        <g key={r.users}>
          <line x1={X(r.users)} y1={top} x2={X(r.users)} y2={bot} stroke={grid} strokeWidth="1" />
          <text x={X(r.users)} y={bot + 17} textAnchor="middle" fontSize="11.5" fill={quiet}>{r.users}</text>
        </g>
      ))}
      <rect x="70" y={top} width={416 - 70} height={bot - top} fill="none" stroke={edge} strokeWidth="1.15" />
      <text x={(70 + 416) / 2} y={bot + 38} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>concurrent users (log scale)</text>
      <text x="18" y={(top + bot) / 2} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink} transform={`rotate(-90 18 ${(top + bot) / 2})`}>milliseconds</text>

      {/* policy lines */}
      <line x1="70" y1={Y(sloMs)} x2="416" y2={Y(sloMs)} stroke={ink} strokeWidth="1.5" strokeDasharray="6 4" />
      <text x="76" y={Y(sloMs) + 14} fontSize="11.5" fontWeight="600" fill={ink}>policy: p95 under 1 s</text>
      <line x1="70" y1={Y(idleLimitMs)} x2="416" y2={Y(idleLimitMs)} stroke={ink} strokeWidth="1.5" strokeDasharray="2.5 3.5" />
      <text x="412" y={Y(idleLimitMs) + 14} textAnchor="end" fontSize="11.5" fontWeight="600" fill={ink}>{`policy: ${idleMultiple} x idle (${f1(idleLimitMs)} ms)`}</text>

      {/* series */}
      <path d={pathOf('p50')} fill="none" stroke={cat2} strokeWidth="1.9" />
      {rows.map((r) => (
        <Marker key={`a${r.users}`} shape="circle" filled={false} cx={X(r.users)} cy={Y(r.p50)} r={3.8} stroke={cat2} sw={1.7} />
      ))}
      <path d={pathOf('p95')} fill="none" stroke={accent} strokeWidth="2.5" />
      {rows.map((r) => (
        <Marker key={`b${r.users}`} shape="square" filled cx={X(r.users)} cy={Y(r.p95)} r={3.9} stroke={accent} sw={1.5} />
      ))}

      {/* point labels (p95) */}
      <text x={X(1) + 8} y={Y(at(1).p95) - 9} fontSize="11.5" fontWeight="700" fill={ink} {...halo}>{f1(at(1).p95)}</text>
      <text x={X(8) - 7} y={Y(at(8).p95) - 8} textAnchor="end" fontSize="11.5" fontWeight="700" fill={ink} {...halo}>{f1(at(8).p95)}</text>
      <text x={X(32) + 8} y={Y(r32.p95) + 17} fontSize="11.5" fontWeight="700" fill={ink} {...halo}>{f1(r32.p95)}</text>

      {/* end labels */}
      <text x="422" y={Y(last.p95) + 4} fontSize="11.5" fontWeight="700" fill={ink}>{`p95 ${f1(last.p95)}`}</text>
      <text x="422" y={Y(last.p50) + 4} fontSize="11.5" fontWeight="600" fill={quiet}>{`p50 ${f1(last.p50)}`}</text>

      {/* annotations */}
      <text x={X(32) - 8} y={Y(sloMs) - 7} textAnchor="end" fontSize="11.5" fill={ink}>{`${f1(under)} ms under the line; no alert`}</text>
      <text x={X(32) - 20} y={Y(1700)} textAnchor="end" fontSize="11.5" fill={ink}>{`${pct1(last.shareOver1s)} % of requests over 1 s:`}</text>
      <text x={X(32) - 20} y={Y(1700) + 14} textAnchor="end" fontSize="11.5" fontWeight="700" fill={ink}>alert fires</text>

      {/* legend */}
      <g>
        <Marker shape="square" filled cx={80} cy={Y(1500)} r={3.9} stroke={accent} sw={1.5} />
        <text x="90" y={Y(1500) + 4} fontSize="11.5" fill={ink}>p95</text>
        <Marker shape="circle" filled={false} cx={122} cy={Y(1500)} r={3.8} stroke={cat2} sw={1.7} />
        <text x="132" y={Y(1500) + 4} fontSize="11.5" fill={ink}>p50</text>
      </g>

      {/* right panel */}
      {[0, 20, 40, 60, 80, 100].map((v) => (
        <g key={v}>
          <line x1={bx0 - 6} y1={BY(v)} x2={bx0 + bp * 7 + 2} y2={BY(v)} stroke={grid} strokeWidth="1" />
          <text x={bx0 - 10} y={BY(v) + 4} textAnchor="end" fontSize="11.5" fill={quiet}>{`${v} %`}</text>
        </g>
      ))}
      <line x1={bx0 - 6} y1={BY(cacheAlertPct)} x2={bx0 + bp * 7 + 2} y2={BY(cacheAlertPct)} stroke={ink} strokeWidth="1.5" strokeDasharray="6 4" />
      <text x={bx0 - 4} y={BY(cacheAlertPct) - 6} fontSize="11.5" fontWeight="600" fill={ink}>{`policy: memory alert at ${cacheAlertPct} %`}</text>
      {rows.map((r, i) => {
        const x = bx0 + i * bp + 3;
        const v = r.kvUsed * 100;
        return (
          <g key={r.users}>
            <rect x={x} y={BY(v)} width="19" height={bot - BY(v)} fill="url(#c73-08-hatch)" stroke={ink} strokeWidth="1.3" />
            <text x={x + 9.5} y={BY(v) - 5} textAnchor="middle" fontSize="11.5" fontWeight={i === rows.length - 1 ? 700 : 400} fill={ink}>{pct1(r.kvUsed)}</text>
            <text x={x + 9.5} y={bot + 17} textAnchor="middle" fontSize="11.5" fill={quiet}>{r.users}</text>
          </g>
        );
      })}
      <line x1={bx0 - 6} y1={bot} x2={bx0 + bp * 7 + 2} y2={bot} stroke={edge} strokeWidth="1.15" />
      <text x={bx0 + (bp * 7) / 2} y={bot + 38} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>concurrent users</text>

      {/* note */}
      <rect x="20" y="436" width="720" height="36" rx="8" fill={C.surface} stroke={edge} strokeWidth="1.2" />
      <text x="32" y="452" fontSize="12" fill={ink}>{`cache never reached: ${last.users} users x ${tokensPerRequest} tokens = ${grp(tokensAtMax)} of ${grp(kvTokens)} tokens;`}</text>
      <text x="32" y="466" fontSize="12" fill={ink}>{`the same cache holds ${cacheHolds} requests of ${grp(cacheContext)} tokens, not ${last.users} short ones`}</text>

      <text x="20" y="490" fontSize="11.5" fill={quiet}>{`vLLM 0.34.0, ${tokensPerRequest / 2} prompt + ${tokensPerRequest / 2} output tokens per request, RTX 3060; Lab 6.2 files re-read by Lab 7.3 section 7`}</text>
    </svg>
  );
}
