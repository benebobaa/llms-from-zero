// Ch 6.3, part 8: measured speed-up of speculative decoding against k, with the formula's prediction. Numbers come from
// ch-6-3-11.props.json (data/make-props.py, from spec-decode.csv, spec-library.csv, spec-differences.csv).
import { C, linScale, Marker, halo } from './kit.jsx';

export default function Ch6311SpecSpeedup({ ks = [], graphMeasured = [], graphFormula = [], eagerMeasured = [], eagerFormula = [], nf4Ks = [], nf4Measured = [], graphBand = [], best, k3, alphaByPrompt = [], stepMs, cEager, cGraph, library, runs, differing, gap }) {
  const { edge, grid, accent, cat2, cat3, ink, quiet, bg, tint } = C;
  const W = 760;
  const H = 452;
  const x0 = 64;
  const x1 = 402;
  const top = 100;
  const bot = 360;
  const X = linScale(0, 9, x0, x1);
  const Y = linScale(0.4, 1.6, bot, top);
  const f2 = (v) => Number(v).toFixed(2);
  const f3 = (v) => Number(v).toFixed(3);
  const line = (vals, kk = ks) => kk.map((k, i) => `${X(k)},${Y(vals[i])}`).join(' ');
  const lastI = ks.length - 1;

  const ax0 = 626; // alpha bars
  const ax1 = 744;
  const AX = linScale(0, 1, ax0, ax1);

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`Measured speed-up of speculative decoding against plain decoding of the same target, against k, means over six prompts, with a 0.5 B draft. Replayed from CUDA graphs, measured: ${ks.map((k, i) => `k = ${k}: ${f2(graphMeasured[i])}`).join(', ')}; the formula predicts ${graphFormula.map(f2).join(', ')}. In the eager Python loop, measured: ${eagerMeasured.map(f2).join(', ')}; the formula predicts ${eagerFormula.map(f2).join(', ')}. A 4-bit target replayed from graphs is slower: ${nf4Measured.map(f2).join(' and ')} at k = ${nf4Ks.join(' and ')}. At k = 3 the speed-up over the prompts ranges from ${f2(k3.min)} (the ${k3.minPrompt}) to ${f2(k3.max)} (the ${k3.maxPrompt}); the best single run is ${f3(best.speedup)} times (${best.prompt}, k = ${best.k}, alpha ${f2(best.alpha)}). Acceptance rate alpha per prompt, mean over k in the eager runs: ${alphaByPrompt.map((a) => `${a.prompt} ${f2(a.alpha)}`).join(', ')}. The draft step costs ${f2(cEager)} of a target step in the eager loop (${f2(stepMs.eager.draft)} and ${f2(stepMs.eager.target)} ms) and ${f2(cGraph)} from graphs (${f2(stepMs.graph.draft)} and ${f2(stepMs.graph.target)} ms). The library's generate with an assistant model runs at ${f2(library.speedup)} times (${f2(library.assistedS)} s against ${f2(library.plainS)} s for ${library.newTokens} tokens). ${differing} of ${runs} runs differ from plain decoding: one near-tie with a logit gap of ${gap}`}
      fontSize="13"
    >
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        The formula is optimistic: on this pair the best average speed-up is about 5 %
      </text>

      {/* main panel */}
      <text x="20" y="54" fontSize="12.5" fontWeight="600" fill={ink}>speed-up against plain decoding of the same target</text>
      <text x="20" y="70" fontSize="11.5" fill={quiet}>mean over 6 prompts, 1.5 B 16-bit target, 0.5 B draft; above 1.0 is faster</text>
      {[0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6].map((v) => (
        <g key={v}>
          <line x1={x0} y1={Y(v)} x2={x1} y2={Y(v)} stroke={grid} strokeWidth="1" />
          <text x={x0 - 6} y={Y(v) + 4} textAnchor="end" fontSize="11.5" fill={quiet}>{v.toFixed(1)}</text>
        </g>
      ))}
      <line x1={x0} y1={top} x2={x0} y2={bot} stroke={edge} strokeWidth="1.15" />
      <line x1={x0} y1={bot} x2={x1} y2={bot} stroke={edge} strokeWidth="1.15" />
      {ks.map((k) => (
        <g key={k}>
          <line x1={X(k)} y1={bot} x2={X(k)} y2={bot + 4} stroke={edge} strokeWidth="1.1" />
          <text x={X(k)} y={bot + 17} textAnchor="middle" fontSize="11.5" fill={quiet}>{k}</text>
        </g>
      ))}
      <text x={(x0 + x1) / 2} y={bot + 36} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>k: drafted tokens per round</text>

      {/* spread band over prompts, graph mode */}
      <polygon
        points={`${graphBand.map((b) => `${X(b.k)},${Y(b.max)}`).join(' ')} ${[...graphBand].reverse().map((b) => `${X(b.k)},${Y(b.min)}`).join(' ')}`}
        fill={tint}
        stroke={edge}
        strokeWidth="0.8"
      />

      {/* break-even */}
      <line x1={x0} y1={Y(1)} x2={x1} y2={Y(1)} stroke={ink} strokeWidth="1.6" />
      <text x={X(8) + 9} y={Y(1) - 6} fontSize="11.5" fontWeight="700" fill={ink}>break-even 1.0</text>

      {/* series */}
      <polyline points={line(graphFormula)} fill="none" stroke={accent} strokeWidth="1.6" strokeDasharray="6 3" />
      <polyline points={line(eagerFormula)} fill="none" stroke={cat2} strokeWidth="1.6" strokeDasharray="6 3" />
      <polyline points={line(graphMeasured)} fill="none" stroke={accent} strokeWidth="2.2" />
      <polyline points={line(eagerMeasured)} fill="none" stroke={cat2} strokeWidth="2.2" />
      <polyline points={line(nf4Measured, nf4Ks)} fill="none" stroke={cat3} strokeWidth="2.2" />
      {ks.map((k, i) => (
        <g key={k}>
          <Marker shape="circle" filled={false} cx={X(k)} cy={Y(graphFormula[i])} r={3.6} stroke={accent} sw={1.5} />
          <Marker shape="square" filled={false} cx={X(k)} cy={Y(eagerFormula[i])} r={3.6} stroke={cat2} sw={1.5} />
          <Marker shape="circle" cx={X(k)} cy={Y(graphMeasured[i])} r={4.4} stroke={accent} />
          <Marker shape="square" cx={X(k)} cy={Y(eagerMeasured[i])} r={4.4} stroke={cat2} />
        </g>
      ))}
      {nf4Ks.map((k, i) => (
        <Marker key={k} shape="triangle" cx={X(k)} cy={Y(nf4Measured[i])} r={4.6} stroke={cat3} />
      ))}

      {/* best single run, spread at k = 3 */}
      <Marker shape="diamond" cx={X(best.k)} cy={Y(best.speedup)} r={4.6} stroke={ink} sw={1.8} />
      <text x={X(best.k) - 10} y={Y(best.speedup) - 6} textAnchor="end" fontSize="11.5" fontWeight="700" fill={ink}>{`best single run: ${f3(best.speedup)} x`}</text>
      <text x={X(best.k) - 10} y={Y(best.speedup) + 8} textAnchor="end" fontSize="11.5" fill={ink}>{`(${best.prompt}, k = ${best.k}, α ${f2(best.alpha)})`}</text>
      <text x={x0 + 6} y="138" fontSize="11.5" fill={ink}>k = 3, over the prompts:</text>
      <text x={x0 + 6} y="152" fontSize="11.5" fill={ink}>{`${f2(k3.min)} (${k3.minPrompt}) to ${f2(k3.max)}`}</text>
      <text x={x0 + 6} y="166" fontSize="11.5" fill={ink}>{`(${k3.maxPrompt})`}</text>
      <line x1={X(3) + 9} y1={Y(k3.max)} x2={X(3) + 9} y2={Y(k3.min)} stroke={ink} strokeWidth="1.3" />
      <line x1={X(3) + 5} y1={Y(k3.max)} x2={X(3) + 13} y2={Y(k3.max)} stroke={ink} strokeWidth="1.3" />
      <line x1={X(3) + 5} y1={Y(k3.min)} x2={X(3) + 13} y2={Y(k3.min)} stroke={ink} strokeWidth="1.3" />

      {/* direct labels */}
      <text x={X(8) + 9} y={Y(graphFormula[lastI]) - 3} fontSize="11.5" fontWeight="700" fill={ink}>graph, formula</text>
      <text x={X(8) + 9} y={Y(graphMeasured[lastI]) + 14} fontSize="11.5" fontWeight="700" fill={ink}>graph, measured</text>
      <text x={X(8) + 9} y={Y(eagerFormula[lastI]) - 3} fontSize="11.5" fontWeight="700" fill={ink}>eager, formula</text>
      <text x={X(8) + 9} y={Y(eagerMeasured[lastI]) + 14} fontSize="11.5" fontWeight="700" fill={ink}>eager, measured</text>
      <text x={X(2) - 6} y={Y(nf4Measured[0]) + 36} fontSize="11.5" fontWeight="700" fill={ink}>4-bit target, graph, measured</text>
      <line x1={X(4) - 2} y1={Y(nf4Measured[1]) + 6} x2={X(4) - 4} y2={Y(nf4Measured[1]) + 24} stroke={ink} strokeWidth="1" />

      {/* right: alpha per prompt */}
      <text x="490" y="54" fontSize="12.5" fontWeight="600" fill={ink}>acceptance rate α per prompt</text>
      <text x="490" y="70" fontSize="11.5" fill={quiet}>mean over k, eager runs</text>
      {alphaByPrompt.map((a, i) => {
        const y = 94 + i * 24;
        return (
          <g key={a.prompt}>
            <text x={ax0 - 6} y={y + 14} textAnchor="end" fontSize="11.5" fill={ink}>{a.prompt}</text>
            <rect x={ax0} y={y} width={AX(a.alpha) - ax0} height="18" fill={cat3} stroke={ink} strokeWidth="1.2" />
            <text x={AX(a.alpha) - 4} y={y + 14} textAnchor="end" fontSize="11.5" fontWeight="700" fill={ink} {...halo}>{f2(a.alpha)}</text>
          </g>
        );
      })}
      <line x1={ax0} y1="90" x2={ax0} y2="240" stroke={edge} strokeWidth="1.15" />

      {/* annotations */}
      <rect x="470" y="262" width="274" height="146" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
      <text x="482" y="282" fontSize="11.5" fontWeight="700" fill={ink}>draft step / target step</text>
      <text x="482" y="297" fontSize="11.5" fill={ink}>{`c = ${f2(cEager)} eager (${f2(stepMs.eager.draft)} / ${f2(stepMs.eager.target)} ms),`}</text>
      <text x="482" y="311" fontSize="11.5" fill={ink}>{`${f2(cGraph)} graph (${f2(stepMs.graph.draft)} / ${f2(stepMs.graph.target)} ms)`}</text>
      <text x="482" y="332" fontSize="11.5" fontWeight="700" fill={ink}>library generate(assistant_model=...)</text>
      <text x="482" y="347" fontSize="11.5" fill={ink}>{`${f2(library.speedup)} x (${f2(library.assistedS)} s vs ${f2(library.plainS)} s, ${library.newTokens} tokens;`}</text>
      <text x="482" y="361" fontSize="11.5" fill={ink}>{`${f2(library.range[0])} to ${f2(library.range[1])} over four executions)`}</text>
      <text x="482" y="382" fontSize="11.5" fontWeight="700" fill={ink}>{`${differing} of ${runs} runs differ from plain`}</text>
      <text x="482" y="396" fontSize="11.5" fill={ink}>{`decoding: one near-tie, logit gap ${f3(gap)}`}</text>

      <text x="20" y={H - 14} fontSize="11.5" fill={quiet}>128 new tokens per run, 6 prompts, RTX 3060; shaded: spread over prompts (graph, measured); dashed: formula; Lab 6.3</text>
    </svg>
  );
}
