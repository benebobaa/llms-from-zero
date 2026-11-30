// CHART: time per generated token with and without the KV cache. Every point and annotation comes from
// ch-6-1-05.props.json (data/make-props.py, from data/lab-6-1-kvcache/time-per-token.csv; RTX 3060, float16).
import { C, mono, grp, linScale, Marker, halo } from './kit.jsx';

export default function Ch6105TimePerToken({
  noCache = [],
  cache = [],
  prefill,
  cacheMedianMs,
  noCacheMarks = [],
  lastContext,
  ratioAtLast,
  totalNoCacheS,
  totalCacheS,
  speedup,
}) {
  const { edge, grid, accent, cat2, ink, quiet, bg } = C;

  const W = 760;
  const H = 540;
  const pad = { top: 54, right: 122, bottom: 96, left: 64 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;
  const right = pad.left + plotW;
  const bottom = pad.top + plotH;
  const xMin = noCache[0][0];
  const xMax = lastContext;
  const X = linScale(xMin, xMax, pad.left, right);
  const Y = linScale(0, 90, bottom, pad.top);

  const path = (pts) => pts.map(([c, ms], i) => `${i === 0 ? 'M' : 'L'}${X(c).toFixed(1)} ${Y(ms).toFixed(1)}`).join('');
  const sampled = (pts) => pts.filter((_, i) => i % 8 === 0 || i === pts.length - 1);

  const at = (c) => noCacheMarks.find((m) => m.context === c);
  const jump = at(129);
  const end = at(lastContext);
  const cacheEnd = cache[cache.length - 1];

  const boxX = pad.left + 16;
  const boxY = pad.top + 12;

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`Measured time per generated token against the context length, ${xMin} to ${lastContext} tokens, on the RTX 3060. With the KV cache the step costs a median of ${cacheMedianMs.toFixed(2)} ms at every position. Without it the step costs ${at(33).ms.toFixed(2)} ms at 33 tokens and ${at(128).ms.toFixed(2)} ms at 128, jumps to ${jump.ms.toFixed(2)} ms at 129, then rises to ${at(160).ms.toFixed(2)} ms at 160, ${at(288).ms.toFixed(2)} ms at 288 and ${end.ms.toFixed(2)} ms at ${lastContext}, ${ratioAtLast} times the cached step. Totals for 512 tokens: ${totalNoCacheS} s without a cache, ${totalCacheS} s with one, ${speedup} times faster`}
      fontSize="13"
    >
      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Time per generated token, without and with the cache
      </text>

      {/* grid and axes */}
      {[0, 10, 20, 30, 40, 50, 60, 70, 80, 90].map((v) => (
        <g key={v}>
          <line x1={pad.left} y1={Y(v)} x2={right} y2={Y(v)} stroke={grid} strokeWidth="1" />
          {v % 20 === 0 && (
            <text x={pad.left - 9} y={Y(v) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
              {v}
            </text>
          )}
        </g>
      ))}
      {[xMin, 128, 256, 384, 512].map((v) => (
        <g key={v}>
          <line x1={X(v)} y1={pad.top} x2={X(v)} y2={bottom} stroke={grid} strokeWidth="1" />
          <text x={X(v)} y={bottom + 18} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {v}
          </text>
        </g>
      ))}
      <rect x={pad.left} y={pad.top} width={plotW} height={plotH} fill="none" stroke={edge} strokeWidth="1.15" />
      <text x={pad.left + plotW / 2} y={bottom + 40} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
        context length when the token is produced (tokens)
      </text>
      <text x="16" y={pad.top + plotH / 2} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink} transform={`rotate(-90 16 ${pad.top + plotH / 2})`}>
        milliseconds per token
      </text>

      {/* the knee: the two loops cost the same up to 128 */}
      <line x1={X(128)} y1={pad.top} x2={X(128)} y2={bottom} stroke={ink} strokeWidth="1.3" strokeDasharray="6 4" />
      <text x={X(128) + 8} y={Y(12) + 4} fontSize="11.5" fontWeight="600" fill={ink}>
        128: the two loops cost the same up to here
      </text>
      <text x={X(128) + 8} y={Y(7) + 4} fontSize="11.5" fill={ink}>
        (about 20 ms: Python issuing about 1,200 kernels, ch-6-1-07)
      </text>

      {/* series */}
      <path d={path(noCache)} fill="none" stroke={accent} strokeWidth="1.8" />
      <path d={path(cache)} fill="none" stroke={cat2} strokeWidth="1.8" strokeDasharray="7 4" />
      {sampled(noCache).map(([c, ms]) => (
        <Marker key={`n${c}`} shape="circle" filled cx={X(c)} cy={Y(ms)} r={3} stroke={accent} sw={1.3} />
      ))}
      {sampled(cache).map(([c, ms]) => (
        <Marker key={`c${c}`} shape="square" filled={false} cx={X(c)} cy={Y(ms)} r={3.2} stroke={cat2} sw={1.4} />
      ))}

      {/* labelled no-cache points */}
      {noCacheMarks.map((m) => (
        <circle key={m.context} cx={X(m.context)} cy={Y(m.ms)} r="6.5" fill="none" stroke={ink} strokeWidth="1.2" />
      ))}

      {/* prefill step of the cached loop */}
      <Marker shape="diamond" filled={false} cx={X(prefill.context)} cy={Y(prefill.ms)} r={4.4} stroke={ink} sw={1.6} />
      <path d={`M${X(prefill.context) + 5} ${Y(prefill.ms) - 6}L${X(prefill.context) + 22} ${Y(42) + 4}`} fill="none" stroke={edge} strokeWidth="1" />
      <text x={X(prefill.context) + 26} y={Y(42) + 4} fontSize="11.5" fill={ink} {...halo}>
        {`prefill step: ${prefill.ms.toFixed(2)} ms`}
      </text>

      {/* annotation box with the no-cache numbers */}
      <rect x={boxX} y={boxY} width="208" height="136" rx="6" fill={bg} stroke={edge} strokeWidth="1.1" />
      <text x={boxX + 10} y={boxY + 20} fontSize="12" fontWeight="600" fill={ink}>
        without the cache (circled)
      </text>
      {noCacheMarks.map((m, i) => (
        <g key={`t${m.context}`}>
          <text x={boxX + 10} y={boxY + 40 + i * 15} fontSize="11.5" fontFamily={mono} fill={ink}>
            {`${String(m.context).padStart(3, ' ')} tokens`}
          </text>
          <text x={boxX + 112} y={boxY + 40 + i * 15} fontSize="11.5" fontFamily={mono} fontWeight={m.context === 129 ? '600' : '400'} fill={ink}>
            {`${m.ms.toFixed(2)} ms${m.context === 129 ? ' jump' : ''}`}
          </text>
        </g>
      ))}

      {/* cache label */}
      <text x={X(300)} y={Y(26.5)} fontSize="11.5" fontWeight="600" fill={ink}>
        {`cache: median ${cacheMedianMs.toFixed(2)} ms at every position`}
      </text>

      {/* right margin: series names and the ratio bracket */}
      <path d={`M${right + 8} ${Y(end.ms)}V${Y(cacheEnd[1])}`} fill="none" stroke={ink} strokeWidth="1.3" />
      <path d={`M${right + 4} ${Y(end.ms)}H${right + 8}M${right + 4} ${Y(cacheEnd[1])}H${right + 8}`} fill="none" stroke={ink} strokeWidth="1.3" />
      <text x={right + 14} y={Y(end.ms) + 4} fontSize="12" fontWeight="600" fill={ink}>
        no cache
      </text>
      <text x={right + 14} y={Y(end.ms) + 19} fontSize="11.5" fill={quiet}>
        solid, circles
      </text>
      <text x={right + 14} y={(Y(end.ms) + Y(cacheEnd[1])) / 2 + 5} fontSize="14" fontWeight="600" fill={ink}>
        {`${ratioAtLast.toFixed(1)} ×`}
      </text>
      <text x={right + 14} y={Y(cacheEnd[1]) - 14} fontSize="12" fontWeight="600" fill={ink}>
        cache
      </text>
      <text x={right + 14} y={Y(cacheEnd[1]) + 1} fontSize="11.5" fill={quiet}>
        dashed, squares
      </text>

      <text x="20" y={H - 28} fontSize="11.5" fill={quiet}>
        {`Total for 512 tokens: no cache ${totalNoCacheS.toFixed(2)} s, cache ${totalCacheS.toFixed(2)} s (${speedup.toFixed(1)} ×).`}
      </text>
      <text x="20" y={H - 10} fontSize="11.5" fill={quiet}>
        RTX 3060, float16, median of 3 runs per step; markers on every 8th step; Lab 6.1
      </text>
    </svg>
  );
}
