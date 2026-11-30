// Ch 6.3, part 5: memory, quality and speed of the serving model in 16, 8 and 4 bits, and the 7 B sibling in 4 bits.
// Numbers come from ch-6-3-07.props.json (data/make-props.py, from formats.csv and decode-profile.csv; RTX 3060).
import { C, grp, linScale, HatchDef, halo } from './kit.jsx';

export default function Ch6307Formats({ formats = [], profile = [], vramBytes, vramGB, gb7b16, params7b, issueRangesMs = [], bandwidthGBs }) {
  const { edge, grid, accent, cat2, cat3, ink, quiet, bg } = C;
  const W = 760;
  const H = 760;
  const cats = [
    { a: '16-bit', b: '' },
    { a: '8-bit', b: '' },
    { a: '4-bit', b: '(NF4)' },
    { a: '7 B 4-bit', b: '(NF4)' },
  ];
  const f2 = (v) => Number(v).toFixed(2);
  const f3 = (v) => Number(v).toFixed(3);
  const bigFill = (i) => (i === 3 ? cat3 : accent);

  const small = (x0, x1, top, bot, max, ticks, key, fmt) => {
    const Y = linScale(0, max, bot, top);
    const cw = (x1 - x0) / 4;
    return (
      <g>
        {ticks.map((v) => (
          <g key={v}>
            <line x1={x0} y1={Y(v)} x2={x1} y2={Y(v)} stroke={grid} strokeWidth="1" />
            <text x={x0 - 6} y={Y(v) + 4} textAnchor="end" fontSize="11.5" fill={quiet}>{v}</text>
          </g>
        ))}
        <line x1={x0} y1={top} x2={x0} y2={bot} stroke={edge} strokeWidth="1.15" />
        <line x1={x0} y1={bot} x2={x1} y2={bot} stroke={edge} strokeWidth="1.15" />
        {formats.map((f, i) => {
          const cx = x0 + cw * i + cw / 2;
          return (
            <g key={i}>
              <rect x={cx - 21} y={Y(f[key])} width="42" height={bot - Y(f[key])} fill={bigFill(i)} stroke={ink} strokeWidth="1.3" />
              <text x={cx} y={Y(f[key]) - 5} textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>{fmt(f[key])}</text>
              <text x={cx} y={bot + 16} textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>{cats[i].a}</text>
              <text x={cx} y={bot + 30} textAnchor="middle" fontSize="11.5" fill={ink}>{cats[i].b}</text>
              {i === 3 && <text x={cx} y={bot + 44} textAnchor="middle" fontSize="11.5" fill={quiet}>{`${params7b} B parameters`}</text>}
            </g>
          );
        })}
      </g>
    );
  };

  // panel 3
  const p3x0 = 204;
  const p3x1 = 744;
  const p3top = 360;
  const p3bot = 548;
  const Y3 = linScale(0, 95, p3bot, p3top);
  const gw = (p3x1 - p3x0) / 4;
  const maxGraph = Math.max(...formats.map((f) => f.graphMs || 0));
  const tx = (i) => p3x0 + gw * i + gw / 2;
  const rowY = (k) => p3bot + 98 + k * 17;

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`Memory, quality and speed of the serving model in 16, 8 and 4 bits and of the 7 B sibling in 4 bits. Weights in memory: ${formats.map((f, i) => `${cats[i].a} ${f2(f.gb)} GB`).join(', ')}; the card has ${vramGB} GB (${grp(vramBytes)} bytes) and the 7 B model in 16 bits would need ${gb7b16} GB and raises OutOfMemoryError. Perplexity: ${formats.map((f, i) => `${cats[i].a} ${f3(f.ppl)}`).join(', ')}. Milliseconds per token, hand loop, CUDA graph and ceiling: ${formats.map((f, i) => `${cats[i].a} ${f2(f.eagerMs)}, ${f.graphMs === null ? 'graph capture failed' : f2(f.graphMs)}, ${f2(f.ceilingMs)}`).join('; ')}. Profiler of one decode step for 16, 8 and 4 bits: ${profile.map((p) => `${grp(p.kernels)} kernels, GPU busy ${f2(p.gpuBusyMs)} ms, Python issue ${f2(p.pythonMs)} ms`).join('; ')}`}
      fontSize="13"
    >
      <defs>
        <HatchDef id="c63-07-hatch" size={5} width={1.1} />
      </defs>
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Half the bytes, a little more perplexity, and a speed that depends on how the step is run
      </text>

      {/* panel 1 */}
      <text x="20" y="54" fontSize="12.5" fontWeight="600" fill={ink}>weights in memory (GB)</text>
      <text x="20" y="70" fontSize="11.5" fill={quiet}>{`7 B in 16 bits: ${gb7b16} GB, OutOfMemoryError`}</text>
      {small(56, 350, 100, 248, 14, [0, 4, 8, 12], 'gb', f2)}
      {(() => {
        const Y = linScale(0, 14, 248, 100);
        const y = Y(vramBytes / 1e9);
        return (
          <g>
            <line x1="56" y1={y} x2="350" y2={y} stroke={ink} strokeWidth="1.5" strokeDasharray="6 3" />
            <text x="60" y={y - 5} fontSize="11.5" fontWeight="700" fill={ink} {...halo}>{`12 GB card (${grp(vramBytes)} B)`}</text>
          </g>
        );
      })()}

      {/* panel 2 */}
      <text x="414" y="54" fontSize="12.5" fontWeight="600" fill={ink}>perplexity (lower is better)</text>
      <text x="414" y="70" fontSize="11.5" fill={quiet}>WikiText-2, 65,472 scored tokens</text>
      {small(450, 744, 100, 248, 14, [0, 4, 8, 12], 'ppl', f3)}

      {/* panel 3 */}
      <text x="20" y="318" fontSize="12.5" fontWeight="600" fill={ink}>milliseconds per decoded token</text>
      <text x="20" y="334" fontSize="11.5" fill={quiet}>{`hand loop (solid), CUDA graph (hatched), ceiling (dashed tick) = bytes read / ${bandwidthGBs} GB/s`}</text>
      {[0, 20, 40, 60, 80].map((v) => (
        <g key={v}>
          <line x1={p3x0} y1={Y3(v)} x2={p3x1} y2={Y3(v)} stroke={grid} strokeWidth="1" />
          <text x={p3x0 - 6} y={Y3(v) + 4} textAnchor="end" fontSize="11.5" fill={quiet}>{v}</text>
        </g>
      ))}
      <line x1={p3x0} y1={p3top} x2={p3x0} y2={p3bot} stroke={edge} strokeWidth="1.15" />
      <line x1={p3x0} y1={p3bot} x2={p3x1} y2={p3bot} stroke={edge} strokeWidth="1.15" />
      {formats.map((f, i) => {
        const cx = tx(i);
        return (
          <g key={i}>
            <rect x={cx - 40} y={Y3(f.eagerMs)} width="38" height={p3bot - Y3(f.eagerMs)} fill={bigFill(i)} stroke={ink} strokeWidth="1.3" />
            <text x={cx - 21} y={Y3(f.eagerMs) - 5} textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>{f2(f.eagerMs)}</text>
            {f.graphMs !== null ? (
              <g>
                <rect x={cx + 2} y={Y3(f.graphMs)} width="38" height={p3bot - Y3(f.graphMs)} fill="url(#c63-07-hatch)" stroke={ink} strokeWidth="1.3" />
                <text x={cx + 21} y={Y3(f.graphMs) - 5} textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>{f2(f.graphMs)}</text>
              </g>
            ) : (
              <text x={cx + 26} y={Y3(f.ceilingMs) - 10} fontSize="11.5" fill={quiet} transform={`rotate(-90 ${cx + 26} ${Y3(f.ceilingMs) - 10})`}>graph capture failed</text>
            )}
            <line x1={cx - 44} y1={Y3(f.ceilingMs)} x2={cx + 44} y2={Y3(f.ceilingMs)} stroke={bg} strokeWidth="4.5" />
            <line x1={cx - 44} y1={Y3(f.ceilingMs)} x2={cx + 44} y2={Y3(f.ceilingMs)} stroke={ink} strokeWidth="1.8" strokeDasharray="4 2.5" />
            <text x={cx} y={p3bot + 16} textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>{`${cats[i].a} ${cats[i].b}`.trim()}</text>
            <text x={cx} y={p3bot + 31} textAnchor="middle" fontSize="11.5" fill={ink}>{`ceiling ${f2(f.ceilingMs)} ms`}</text>
            {i === 3 && <text x={cx} y={p3bot + 45} textAnchor="middle" fontSize="11.5" fill={quiet}>{`${params7b} B parameters`}</text>}
          </g>
        );
      })}

      {/* profiler table */}
      <text x="20" y={p3bot + 82} fontSize="12.5" fontWeight="600" fill={ink}>what the profiler saw in one decode step (32-token context)</text>
      <line x1="20" y1={p3bot + 88} x2="744" y2={p3bot + 88} stroke={grid} strokeWidth="1" />
      {[
        { label: 'kernels per step', vals: profile.map((p) => grp(p.kernels)) },
        { label: 'GPU busy (ms)', vals: profile.map((p) => f2(p.gpuBusyMs)) },
        { label: 'Python issue (ms)', vals: profile.map((p) => f2(p.pythonMs)) },
      ].map((r, k) => (
        <g key={r.label}>
          <text x="20" y={rowY(k) + 6} fontSize="11.5" fill={ink}>{r.label}</text>
          {r.vals.map((v, i) => (
            <text key={i} x={tx(i)} y={rowY(k) + 6} textAnchor="middle" fontSize="12" fontWeight="700" fill={ink}>{v}</text>
          ))}
          <text x={tx(3)} y={rowY(k) + 6} textAnchor="middle" fontSize="11.5" fill={quiet}>not profiled</text>
        </g>
      ))}
      <text x="20" y={rowY(3) + 14} fontSize="11.5" fill={quiet}>
        {`Python issue time moves with the CPU load: over four executions ${issueRangesMs[0][0].toFixed(1)} to ${issueRangesMs[0][1].toFixed(1)}, ${issueRangesMs[1][0].toFixed(1)} to ${issueRangesMs[1][1].toFixed(1)}`}
      </text>
      <text x="20" y={rowY(3) + 28} fontSize="11.5" fill={quiet}>
        {`and ${issueRangesMs[2][0].toFixed(1)} to ${issueRangesMs[2][1].toFixed(1)} ms (16, 8, 4 bits); the kernel counts and the GPU times did not move.`}
      </text>

      <text x="20" y={H - 14} fontSize="11.5" fill={quiet}>RTX 3060, float16 compute, 32-token prompt, 96 tokens, median of 3 runs; ceiling = bytes read per token / 336.2 GB/s; Lab 6.3</text>
    </svg>
  );
}
