// Ch 6.2, part 1: a decode step for B users reads the weights once. Left: a schematic for B = 4. Right: the model
// (dashed: memory side and compute side, from the chapter's formulas) against the measured hand-loop step (solid).
// All numbers come from ch-6-2-02.props.json (data/make-props.py, from hand-loop-batch.csv and data/models.json).
import { C, mono, grp, logScale, linScale, Marker, halo, ArrowDefs, HatchDef } from './kit.jsx';

export default function Ch6202Batching({ weightsBytes, parameters, kvPerToken, bandwidthGBs, tflops, cacheTokens, weightReadMs, userComputeMs, userCacheMB, model = [], bAtWeights, bCross, measured = [], stepRatio64, tokenRatio64 }) {
  const { edge, grid, accent, cat2, cat3, ink, quiet, bg, surface, tint } = C;

  const W = 760;
  const H = 452;
  const left = 412;
  const right = 650;
  const top = 74;
  const bot = 356;
  const X = logScale(1, 128, left, right);
  const Y = linScale(0, 30, bot, top);

  const memMs = (b) => (weightsBytes + b * cacheTokens * kvPerToken) / (bandwidthGBs * 1e9) * 1000;
  const compMs = (b) => (b * 2 * parameters) / (tflops * 1e12) * 1000;
  const samples = Array.from({ length: 57 }, (_, i) => 2 ** (i / 8));
  const path = (f) => samples.map((b, i) => `${i === 0 ? 'M' : 'L'}${X(b).toFixed(1)} ${Y(f(b)).toFixed(1)}`).join('');
  const rowAt = (b) => model.find((r) => r.b === b);
  const m1 = rowAt(1);
  const m64 = rowAt(64);
  const m128 = rowAt(128);
  const mLast = measured[measured.length - 1];
  const mFirst = measured[0];
  const floorMs = mFirst.stepMs;

  const xTicks = [1, 2, 4, 8, 16, 32, 64, 128];
  const yTicks = [0, 5, 10, 15, 20, 25, 30];

  // left schematic: B = 4 users
  const users = [1, 2, 3, 4];
  const uy = (i) => 150 + i * 48;

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`One decode step for B users reads the ${grp(weightsBytes)} bytes of weights once; each user adds its own cache read (${userCacheMB.toFixed(1)} MB at ${cacheTokens} tokens) and its own arithmetic (${userComputeMs.toFixed(3)} ms). Per step, memory time is the weights plus B caches, compute time is B times ${userComputeMs.toFixed(3)} ms, and the step takes the larger. Chart, model: the memory side is ${m1.memMs.toFixed(2)} ms at B = 1, ${m64.memMs.toFixed(2)} at 64 and ${m128.memMs.toFixed(2)} at 128; the compute side is ${m1.compMs.toFixed(2)} ms at 1, ${m64.compMs.toFixed(2)} at 64 and ${m128.compMs.toFixed(2)} at 128. The arithmetic equals the weight read at about ${bAtWeights} users and the two curves cross at about ${bCross}. Measured, hand loop, Python-bound: ${mFirst.stepMs} ms at B = 1 to ${mLast.stepMs} ms at B = 64, a step ${stepRatio64} times longer for ${tokenRatio64} times the tokens, above a launch floor of the Python loop`}
      fontSize="13"
    >
      <ArrowDefs />
      <defs>
        <HatchDef id="floor-hatch" size={7} width={1} />
        <clipPath id="c62-02-plot">
          <rect x={left} y={top} width={right - left} height={bot - top} />
        </clipPath>
      </defs>
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Batching amortises the weight reads
      </text>

      {/* left: schematic for B = 4 */}
      <text x="20" y="54" fontSize="12.5" fontWeight="600" fill={ink}>
        one decode step, B = 4 drawn (schematic)
      </text>
      <rect x="20" y="66" width="326" height="48" rx="6" fill={surface} stroke={ink} strokeWidth="1.4" />
      <text x="34" y="88" fontSize="16" fontWeight="700" fill={ink}>
        W
      </text>
      <text x="58" y="86" fontSize="12" fill={ink}>
        {`${grp(weightsBytes)} B,`}
      </text>
      <text x="58" y="102" fontSize="12" fill={ink}>
        read once per step
      </text>
      <path d="M40 114V324" stroke={edge} strokeWidth="1.4" fill="none" />
      {users.map((u, i) => (
        <g key={u}>
          <path d={`M40 ${uy(i) + 9}H62`} stroke={edge} strokeWidth="1.4" fill="none" markerEnd="url(#arrow)" />
          <rect x="64" y={uy(i)} width="128" height="18" rx="3" fill={bg} stroke={ink} strokeWidth="1.2" />
          <text x="128" y={uy(i) + 13} textAnchor="middle" fontSize="11.5" fill={ink}>
            {`user ${u}: x [1, 1536]`}
          </text>
          <rect x="200" y={uy(i)} width="146" height="18" rx="3" fill={tint} stroke={edge} strokeWidth="1.1" />
          <text x="208" y={uy(i) + 13} fontSize="11.5" fill={ink}>
            {`its cache: ${userCacheMB.toFixed(1)} MB`}
          </text>
          <rect x="200" y={uy(i) + 21} width="146" height="18" rx="3" fill={bg} stroke={edge} strokeWidth="1.1" strokeDasharray="4 2.5" />
          <text x="208" y={uy(i) + 34} fontSize="11.5" fill={ink}>
            {`its arithmetic: ${userComputeMs.toFixed(3)} ms`}
          </text>
        </g>
      ))}
      <text x="20" y="346" fontSize="11.5" fill={quiet}>
        {`cache sizes are at ${cacheTokens} tokens each (256 prompt + half of a`}
      </text>
      <text x="20" y="361" fontSize="11.5" fill={quiet}>
        256-token answer)
      </text>
      <rect x="20" y="378" width="326" height="52" rx="6" fill={bg} stroke={edge} strokeWidth="1.2" />
      <text x="32" y="396" fontSize="12" fill={ink}>
        per step: memory = weights + B × cache
      </text>
      <text x="32" y="411" fontSize="12" fill={ink}>
        {`compute = B × ${userComputeMs.toFixed(3)} ms; step = the larger`}
      </text>
      <text x="32" y="425" fontSize="11.5" fill={quiet}>
        {`(${weightReadMs.toFixed(2)} ms weight read at ${bandwidthGBs} GB/s)`}
      </text>

      {/* right: chart */}
      <text x={left - 56} y="54" fontSize="12.5" fontWeight="600" fill={ink}>
        time of one decode step against users B
      </text>
      {yTicks.map((v) => (
        <g key={v}>
          <line x1={left} y1={Y(v)} x2={right} y2={Y(v)} stroke={grid} strokeWidth="1" />
          <text x={left - 8} y={Y(v) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {v}
          </text>
        </g>
      ))}
      {xTicks.map((v) => (
        <g key={v}>
          <line x1={X(v)} y1={top} x2={X(v)} y2={bot} stroke={grid} strokeWidth="1" />
          <text x={X(v)} y={bot + 16} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {v}
          </text>
        </g>
      ))}
      <rect x={left} y={top} width={right - left} height={bot - top} fill="none" stroke={edge} strokeWidth="1.15" />
      <text x={left - 44} y={(top + bot) / 2} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink} transform={`rotate(-90 ${left - 44} ${(top + bot) / 2})`}>
        ms per decode step
      </text>
      <text x={(left + right) / 2} y={bot + 36} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
        users B (log scale)
      </text>

      {/* launch floor band */}
      <rect x={left} y={Y(floorMs)} width={right - left} height={Y(weightReadMs) - Y(floorMs)} fill="url(#floor-hatch)" stroke={edge} strokeWidth="0.8" strokeDasharray="2 3" />
      <text x={left + 6} y={Y(floorMs) + 15} fontSize="11.5" fill={ink} {...halo}>
        launch floor of the
      </text>
      <text x={left + 6} y={Y(floorMs) + 29} fontSize="11.5" fill={ink} {...halo}>
        Python loop (Ch 6.1)
      </text>

      {/* model curves (dashed) */}
      <path d={path(memMs)} fill="none" stroke={cat2} strokeWidth="2" strokeDasharray="7 4" clipPath="url(#c62-02-plot)" />
      <path d={path(compMs)} fill="none" stroke={cat3} strokeWidth="2.2" strokeDasharray="2 4" clipPath="url(#c62-02-plot)" />
      {[1, 64, 128].map((b) => (
        <g key={b}>
          <Marker shape="triangle" filled={false} cx={X(b)} cy={Y(rowAt(b).memMs)} r={3.4} stroke={cat2} sw={1.3} />
          <Marker shape="diamond" filled={false} cx={X(b)} cy={Y(rowAt(b).compMs)} r={3.2} stroke={cat3} sw={1.3} />
        </g>
      ))}
      <text x={right + 8} y={Y(m128.compMs) - 5} fontSize="12" fontWeight="600" fill={ink}>
        model: compute
      </text>
      <text x={right + 8} y={Y(m128.compMs) + 9} fontSize="11.5" fill={quiet}>
        {`side ${m128.compMs.toFixed(2)} ms`}
      </text>
      <text x={right + 8} y={Y(m128.memMs) + 20} fontSize="12" fontWeight="600" fill={ink}>
        model: memory
      </text>
      <text x={right + 8} y={Y(m128.memMs) + 34} fontSize="11.5" fill={quiet}>
        {`side ${m128.memMs.toFixed(2)} ms`}
      </text>
      {/* the two marks: arithmetic = weight read (a), and where the curves cross (b) */}
      <path d={`M${X(bAtWeights)} ${Y(weightReadMs)}V${Y(28)}`} stroke={ink} strokeWidth="1.2" strokeDasharray="1 3" fill="none" />
      <circle cx={X(bAtWeights)} cy={Y(weightReadMs)} r="6" fill="none" stroke={ink} strokeWidth="1.3" />
      <path d={`M${X(bCross)} ${Y(Math.max(memMs(bCross), compMs(bCross)))}V${Y(28)}`} stroke={ink} strokeWidth="1.2" strokeDasharray="1 3" fill="none" />
      <text x={X(bAtWeights) - 5} y={Y(28) - 4} textAnchor="end" fontSize="13" fontWeight="700" fill={ink}>
        a
      </text>
      <text x={X(bCross) + 5} y={Y(28) - 4} fontSize="13" fontWeight="700" fill={ink}>
        b
      </text>
      <text x={left + 8} y={Y(8.2)} fontSize="11.5" fill={ink} {...halo}>
        <tspan fontWeight="700">a</tspan>
        {` about ${bAtWeights} users: arithmetic`}
      </text>
      <text x={left + 22} y={Y(8.2) + 14} fontSize="11.5" fill={ink} {...halo}>
        = weight read
      </text>
      <text x={left + 8} y={Y(8.2) + 29} fontSize="11.5" fill={ink} {...halo}>
        <tspan fontWeight="700">b</tspan>
        {` about ${bCross}: curves cross`}
      </text>

      {/* measured */}
      <path d={measured.map((r, i) => `${i === 0 ? 'M' : 'L'}${X(r.b).toFixed(1)} ${Y(r.stepMs).toFixed(1)}`).join('')} fill="none" stroke={accent} strokeWidth="2.3" />
      {measured.map((r) => (
        <Marker key={r.b} shape="circle" filled cx={X(r.b)} cy={Y(r.stepMs)} r={3.7} stroke={accent} sw={1.4} />
      ))}
      <text x={X(1) + 8} y={Y(mFirst.stepMs) - 8} fontSize="11.5" fontFamily={mono} fill={ink} {...halo}>
        {`${mFirst.stepMs.toFixed(2)}`}
      </text>
      <text x={X(64) - 7} y={Y(mLast.stepMs) - 8} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={ink} {...halo}>
        {`${mLast.stepMs.toFixed(2)}`}
      </text>
      <text x={left + 8} y={top + 18} fontSize="12" fontWeight="700" fill={ink}>
        measured (solid), hand loop,
      </text>
      <text x={left + 8} y={top + 33} fontSize="12" fontWeight="700" fill={ink}>
        Python-bound; B = 1 to 64:
      </text>
      <text x={left + 8} y={top + 48} fontSize="12" fill={ink}>
        {`step × ${stepRatio64}, tokens × ${tokenRatio64}`}
      </text>

      <text x="20" y={H - 8} fontSize="11.5" fill={quiet}>
        {`dashed and dotted lines: model (${bandwidthGBs} GB/s, ${tflops} TFLOP/s measured, T = ${cacheTokens}); solid: measured, Lab 6.2, RTX 3060, float16`}
      </text>
    </svg>
  );
}
