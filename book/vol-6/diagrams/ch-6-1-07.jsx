// CHART: one decode step against the context length: wall time of the Python loop, GPU busy time, CUDA graph step
// and the bandwidth ceiling, plus the split of the GPU's growth. Every value comes from ch-6-1-07.props.json
// (data/make-props.py, from data/lab-6-1-kvcache/decode-vs-context.csv and decode-kernels.csv; RTX 3060, float16).
import { C, mono, grp, logScale, linScale, Marker, halo } from './kit.jsx';

export default function Ch6107DecodeVsContext({
  rows = [],
  kernelsPerStep,
  issueMsRange,
  growth,
  staticAttnMs,
  growingAttnMs,
  graphFromTokens,
  bandwidthGBs,
  weightsBytes,
}) {
  const { edge, grid, accent, cat2, cat3, cat4, ink, quiet, bg } = C;

  const W = 760;
  const H = 506;
  const padL = 70;
  const right = 470;
  const plotW = right - padL;
  const top = 58;
  const plotH = 340;
  const bottom = top + plotH;
  const X = logScale(rows[0].tokens, rows[rows.length - 1].tokens, padL, right);
  const Y = linScale(0, 45, bottom, top);

  const mib = (v) => (v < 10 ? v.toFixed(1) : grp(v));
  const path = (key, from = 0, to = rows.length) =>
    rows
      .slice(from, to)
      .map((r, i) => `${i === 0 ? 'M' : 'L'}${X(r.tokens).toFixed(1)} ${Y(r[key]).toFixed(1)}`)
      .join('');
  const firstStatic = rows.findIndex((r) => r.tokens >= graphFromTokens);
  const r0 = rows[0];
  const rN = rows[rows.length - 1];
  const r2048 = rows.find((r) => r.tokens === 2048);

  // stacked bar
  const bx = 512;
  const bw = 34;
  const bTop = 154;
  const scale = 190 / growth.totalMs;
  const hCat = growth.catMs * scale;
  const hAttn = growth.attnMs * scale;
  const hOther = growth.otherMs * scale;
  const yOther = bTop;
  const yAttn = yOther + hOther;
  const yCat = yAttn + hAttn;
  const lx = bx + bw + 12;

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`One decode step against the context length, ${r0.tokens} to ${grp(rN.tokens)} tokens, on the RTX 3060. The Python loop takes about ${r0.eagerMs.toFixed(2)} to ${rN.eagerMs.toFixed(2)} ms, flat. The GPU is busy from ${r0.gpuBusyMs.toFixed(2)} ms to ${rN.gpuBusyMs.toFixed(2)} ms. A CUDA graph replay takes ${r0.graphMs.toFixed(2)} ms at ${r0.tokens} tokens and ${r2048.graphMs.toFixed(2)} ms at 2,048, and more for 4,096 tokens and up because the static cache makes the library pick a different attention kernel, ${staticAttnMs} ms against ${growingAttnMs.toFixed(1)} ms. The bandwidth ceiling, a formula, rises from ${r0.ceilingMs.toFixed(2)} to ${rN.ceilingMs.toFixed(2)} ms. One step launches ${grp(kernelsPerStep)} kernels and, with the profiler recording, Python needs ${issueMsRange[0]} to ${issueMsRange[1]} ms to issue them. Of the ${growth.totalMs} ms the GPU time grows between ${r0.tokens} and ${grp(rN.tokens)} tokens, torch.cat copying the cache takes ${growth.catMs.toFixed(2)} ms, attention ${growth.attnMs.toFixed(2)} ms and other work ${growth.otherMs.toFixed(2)} ms`}
      fontSize="13"
    >
      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        One decode step against the context length
      </text>

      {/* grid */}
      {[0, 5, 10, 15, 20, 25, 30, 35, 40, 45].map((v) => (
        <g key={v}>
          <line x1={padL} y1={Y(v)} x2={right} y2={Y(v)} stroke={grid} strokeWidth="1" />
          {v % 10 === 0 && (
            <text x={padL - 9} y={Y(v) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
              {v}
            </text>
          )}
        </g>
      ))}
      {rows.map((r) => (
        <g key={r.tokens}>
          <line x1={X(r.tokens)} y1={top} x2={X(r.tokens)} y2={bottom} stroke={grid} strokeWidth="1" />
          <text x={X(r.tokens)} y={bottom + 16} textAnchor="middle" fontSize="11" fontFamily={mono} fill={quiet}>
            {grp(r.tokens)}
          </text>
          <text x={X(r.tokens)} y={bottom + 31} textAnchor="middle" fontSize="11" fontFamily={mono} fill={quiet}>
            {mib(r.kvMiB)}
          </text>
        </g>
      ))}
      <text x={padL - 14} y={bottom + 16} textAnchor="end" fontSize="11" fill={quiet}>
        tokens
      </text>
      <text x={padL - 14} y={bottom + 31} textAnchor="end" fontSize="11" fill={quiet}>
        cache MiB
      </text>
      <rect x={padL} y={top} width={plotW} height={plotH} fill="none" stroke={edge} strokeWidth="1.15" />
      <text x={padL + plotW / 2} y={bottom + 52} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
        context length (tokens, log scale), and the size of the cache
      </text>
      <text x="16" y={top + plotH / 2} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink} transform={`rotate(-90 16 ${top + plotH / 2})`}>
        milliseconds per generated token
      </text>

      {/* ceiling: formula */}
      <path d={path('ceilingMs')} fill="none" stroke={ink} strokeWidth="2" strokeDasharray="1 4" strokeLinecap="round" />
      <text x={padL + 8} y={Y(6.2) + 4} fontSize="11.5" fill={ink}>
        {`ceiling = (${grp(weightsBytes)} B + KV bytes) / ${bandwidthGBs} GB/s`}
      </text>
      <text x={padL + 8} y={Y(4.4) + 8} fontSize="11.5" fontWeight="600" fill={ink}>
        {`dotted: formula, ${r0.ceilingMs.toFixed(2)} to ${rN.ceilingMs.toFixed(2)} ms`}
      </text>
      <text x={padL + 8} y={Y(1.9) + 5} fontSize="11.5" fill={quiet}>
        {`${grp(kernelsPerStep)} kernels per step; profiled Python issue time ${issueMsRange[0]} to ${issueMsRange[1]} ms`}
      </text>

      {/* graph replay: solid part, then lighter static-cache part */}
      <path d={path('graphMs', 0, firstStatic + 1)} fill="none" stroke={cat3} strokeWidth="2" strokeDasharray="7 4" />
      <path d={path('graphMs', firstStatic, rows.length)} fill="none" stroke={cat4} strokeWidth="2" strokeDasharray="7 4" />
      {rows.map((r, i) => (
        <Marker key={`g${r.tokens}`} shape="triangle" filled={false} cx={X(r.tokens)} cy={Y(r.graphMs)} r={4} stroke={i < firstStatic ? cat2 : cat4} sw={i < firstStatic ? 1.5 : 1.7} />
      ))}

      {/* GPU busy */}
      <path d={path('gpuBusyMs')} fill="none" stroke={cat2} strokeWidth="2" />
      {rows.map((r) => (
        <Marker key={`b${r.tokens}`} shape="square" filled cx={X(r.tokens)} cy={Y(r.gpuBusyMs)} r={3.6} stroke={cat2} sw={1.3} />
      ))}

      {/* Python loop, wall */}
      <path d={path('eagerMs')} fill="none" stroke={accent} strokeWidth="2.2" />
      {rows.map((r) => (
        <Marker key={`e${r.tokens}`} shape="circle" filled cx={X(r.tokens)} cy={Y(r.eagerMs)} r={3.8} stroke={accent} sw={1.4} />
      ))}

      {/* direct labels */}
      <text x={X(r0.tokens) + 6} y={Y(23.6)} fontSize="12" fontWeight="600" fill={ink}>
        Python loop, wall time (solid, circles)
      </text>
      <text x={X(r0.tokens) + 6} y={Y(21.9)} fontSize="11.5" fill={ink}>
        {`${r0.eagerMs.toFixed(2)} ms at ${r0.tokens} ... ${rN.eagerMs.toFixed(2)} ms at ${grp(rN.tokens)}: flat`}
      </text>
      <text x={X(r0.tokens) + 6} y={Y(15.9)} fontSize="12" fontWeight="600" fill={ink}>
        GPU busy, profiler (solid, squares)
      </text>
      <text x={X(r0.tokens) + 6} y={Y(14.1)} fontSize="11.5" fill={ink}>
        {`${r0.gpuBusyMs.toFixed(2)} ms at ${r0.tokens} ... ${rN.gpuBusyMs.toFixed(2)} ms at ${grp(rN.tokens)}`}
      </text>

      {/* graph note */}
      <text x={padL + 8} y={Y(43.4)} fontSize="12" fontWeight="600" fill={ink}>
        CUDA graph replay (dashed, triangles)
      </text>
      <text x={padL + 8} y={Y(40.6)} fontSize="11.5" fill={ink}>
        {`${r0.graphMs.toFixed(2)} ms at ${r0.tokens}, ${r2048.graphMs.toFixed(2)} at 2,048; lighter from ${grp(graphFromTokens)}:`}
      </text>
      <text x={padL + 8} y={Y(38.2)} fontSize="11.5" fill={ink}>
        {`static cache: a different attention kernel (fmha_cutlassF,`}
      </text>
      <text x={padL + 8} y={Y(35.8)} fontSize="11.5" fill={ink}>
        {`${staticAttnMs} ms at ${grp(rN.tokens)} vs ${growingAttnMs.toFixed(1)} ms for flash_fwd_splitkv);`}
      </text>
      <text x={padL + 8} y={Y(33.4)} fontSize="11.5" fill={ink}>
        not the cost of the cache, see text
      </text>
      <path d={`M${X(r2048.tokens)} ${Y(32.2)}V${Y(r2048.graphMs) - 8}`} fill="none" stroke={edge} strokeWidth="1" strokeDasharray="2 2" />

      {/* stacked bar: where the GPU's growth went */}
      <text x={bx - 6} y="62" fontSize="12.5" fontWeight="600" fill={ink}>
        {`GPU time grows ${growth.totalMs.toFixed(2)} ms`}
      </text>
      <text x={bx - 6} y="79" fontSize="11.5" fill={ink}>
        {`between ${r0.tokens} and ${grp(rN.tokens)} tokens:`}
      </text>
      <text x={bx - 6} y="95" fontSize="11.5" fill={quiet}>
        {`(${r0.gpuBusyMs.toFixed(2)} to ${rN.gpuBusyMs.toFixed(2)} ms)`}
      </text>
      <rect x={bx} y={yOther} width={bw} height={Math.max(hOther, 2.5)} fill={cat4} stroke={ink} strokeWidth="1" />
      <rect x={bx} y={yAttn} width={bw} height={hAttn} fill={bg} stroke={ink} strokeWidth="1.3" />
      <rect x={bx} y={yCat} width={bw} height={hCat} fill={cat2} stroke={ink} strokeWidth="1.3" />
      <text x={lx} y={yOther - 4} fontSize="11.5" fill={ink}>
        {`other ${growth.otherMs.toFixed(2)} ms`}
      </text>
      <text x={lx} y={yAttn + hAttn / 2 - 14} fontSize="12" fontWeight="600" fill={ink}>
        {`attention ${growth.attnMs.toFixed(2)} ms`}
      </text>
      <text x={lx} y={yAttn + hAttn / 2 + 2} fontSize="11.5" fill={ink}>
        {`formula: read ${Math.round(growth.kvBytes / 1e6)} MB`}
      </text>
      <text x={lx} y={yAttn + hAttn / 2 + 17} fontSize="11.5" fill={ink}>
        {`= ${growth.attnFormulaMs.toFixed(2)} ms`}
      </text>
      <text x={lx} y={yCat + hCat / 2 - 18} fontSize="12" fontWeight="600" fill={ink}>
        {`torch.cat ${growth.catMs.toFixed(2)} ms`}
      </text>
      <text x={lx} y={yCat + hCat / 2 - 2} fontSize="11.5" fill={ink}>
        copy of the cache
      </text>
      <text x={lx} y={yCat + hCat / 2 + 14} fontSize="11.5" fill={ink}>
        {`formula: read + write`}
      </text>
      <text x={lx} y={yCat + hCat / 2 + 29} fontSize="11.5" fill={ink}>
        {`${Math.round(growth.kvBytes / 1e6)} MB = ${growth.catFormulaMs.toFixed(2)} ms`}
      </text>

      <text x="20" y={H - 28} fontSize="11.5" fill={quiet}>
        RTX 3060, float16, median of 30 steps (wall), one profiled step (busy); the growing cache is a tensor rebuilt by
      </text>
      <text x="20" y={H - 10} fontSize="11.5" fill={quiet}>
        concatenation at every step. Lab 6.1.
      </text>
    </svg>
  );
}
