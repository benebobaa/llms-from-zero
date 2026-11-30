// Lab 6.3: what you will build. Numbers come from lab-6-3-01.props.json (data/make-props.py, from the Lab 6.3 CSVs and
// the failure-playground values the notebook printed; RTX 3060, float16).
import { C, ArrowDefs } from './kit.jsx';

export default function Lab6301WhatYouWillBuild({ matrices, ratioMin, ratioMax, int4OneScalePct, int4G128Pct, gb = [], ppl = [], eagerMs = [], graphMs = [], slower, faster, channelMax, channelMedian, splitErrorPct, alpha, bestGraphSpeedup, eagerSpeedupMin, eagerSpeedupMax, identical, runs, playground7a, ppl256, ppl1024, gpt2Alpha, gpt2Speedup }) {
  const { edge, accent, ink, quiet, bg, surface, tint } = C;
  const bw = 138;
  const gap = 7.5;
  const bx = (i) => 20 + i * (bw + gap);
  const top = 50;
  const bh = 258;
  const f1 = (v) => Number(v).toFixed(1);
  const f2 = (v) => Number(v).toFixed(2);
  const f3 = (v) => Number(v).toFixed(3);
  const g = (v) => (v === null ? 'n.a.' : f2(v));
  const comma = (v) => Number(v).toLocaleString('en-US');

  const steps = [
    { title: ['Quantize', 'by hand'], lines: ['scale, int8 / int4,', 'group sizes'], badge: [`${matrices} matrices,`, `max/std ${f1(ratioMin)} to ${f1(ratioMax)}`, 'int4, one scale:', `${Math.round(int4OneScalePct)} % error;`, 'groups of 128:', `${f1(int4G128Pct)} % error`] },
    { title: ['Load 16 / 8 /', '4 bits'], lines: ['bitsandbytes'], badge: [`${f2(gb[0])} / ${f2(gb[1])} /`, `${f2(gb[2])} GB;`, `perplexity ${f3(ppl[0])} /`, `${f3(ppl[1])} / ${f3(ppl[2])};`, '7 B in 4 bits:', `${f2(gb[3])} GB, ${f3(ppl[3])}`] },
    { title: ['Measure', 'the step'], lines: ['hand loop (ms):'], badge: [`${f2(eagerMs[0])} / ${f2(eagerMs[1])} /`, `${f2(eagerMs[2])}; graph:`, `${g(graphMs[0])} / ${g(graphMs[1])} / ${g(graphMs[2])};`, 'one matrix: own', `unpack ${slower} x slower,`, `fused kernel ${f2(faster)} x`, 'faster'] },
    { title: ['Outliers in', 'activations'], lines: ['channels of one layer,', 'LLM.int8 split'], badge: ['largest channel', `${comma(channelMax)} vs median`, `${f2(channelMedian)}; LLM.int8`, `split: ${f2(splitErrorPct)} % error`] },
    { title: ['Speculative', 'decoding'], lines: ['by hand, 0.5 B', 'draft, 1.5 B target'], badge: [`alpha about ${f2(alpha)};`, `${f2(bestGraphSpeedup)} x best average`, 'from graphs,', `${f2(eagerSpeedupMin)} to ${f2(eagerSpeedupMax)} x eager;`, `${identical} of ${runs} runs`, 'identical to greedy'], strong: true },
  ];

  const play = [
    { id: '7a', lines: ['one scale + one outlier:', `${f1(playground7a.zeroPct)} % of weights become 0,`, `${Math.round(playground7a.outputErrorPct)} % output error`] },
    { id: '7b', lines: [`perplexity ${f1(ppl256)} or ${f1(ppl1024)} for the same`, 'model: it depends on the', 'window'] },
    { id: '7c', lines: ['GPT-2 as the draft:', `alpha ${f2(gpt2Alpha)}, ${f2(gpt2Speedup)} x speed`] },
  ];

  return (
    <svg
      viewBox="0 0 760 478"
      role="img"
      aria-label={`Lab 6.3, what you will build, left to right in five steps. 1: quantize by hand, scale, int8 and int4 and group sizes; ${matrices} matrices scanned with max over std from ${f1(ratioMin)} to ${f1(ratioMax)}; int4 with one scale ${Math.round(int4OneScalePct)} percent error, groups of 128 ${f1(int4G128Pct)} percent. 2: load the model in 16, 8 and 4 bits, ${gb.slice(0, 3).map(f2).join(', ')} GB, perplexity ${ppl.slice(0, 3).map(f3).join(', ')}; the 7 B model in 4 bits is ${f2(gb[3])} GB with perplexity ${f3(ppl[3])}. 3: measure the step, hand loop ${eagerMs.map(f2).join(', ')} ms, graph ${graphMs.map(g).join(', ')} ms; one matrix, own unpack ${slower} times slower, fused kernel ${f2(faster)} times faster. 4: outliers in activations, largest channel ${comma(channelMax)} against median ${f2(channelMedian)}, LLM.int8 split ${f2(splitErrorPct)} percent error. 5: speculative decoding by hand with a 0.5 B draft and a 1.5 B target, alpha about ${f2(alpha)}, ${f2(bestGraphSpeedup)} times best average from graphs, ${f2(eagerSpeedupMin)} to ${f2(eagerSpeedupMax)} times eager, ${identical} of ${runs} runs identical to plain greedy. Three failure playgrounds: 7a one scale and one outlier, ${f1(playground7a.zeroPct)} percent of weights become 0 and ${Math.round(playground7a.outputErrorPct)} percent output error; 7b perplexity ${f1(ppl256)} or ${f1(ppl1024)} for the same model depending on the window; 7c GPT-2 as the draft, alpha ${f2(gpt2Alpha)} and ${f2(gpt2Speedup)} times speed`}
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Lab 6.3: quantize by hand, load 16, 8 and 4 bits, measure the step, then speculate
      </text>
      {steps.map((s, i) => (
        <g key={i}>
          <rect x={bx(i)} y={top} width={bw} height={bh} rx="8" fill={s.strong ? surface : bg} stroke={s.strong ? accent : edge} strokeWidth={s.strong ? 1.9 : 1.3} />
          <circle cx={bx(i) + 18} cy={top + 20} r="11" fill={accent} />
          <text x={bx(i) + 18} y={top + 25} textAnchor="middle" fontSize="13" fontWeight="700" fill={bg}>{i + 1}</text>
          {s.title.map((t, k) => (
            <text key={t} x={bx(i) + 36} y={top + 18 + k * 16} fontSize="13" fontWeight="700" fill={ink}>{t}</text>
          ))}
          {s.lines.map((t, k) => (
            <text key={t} x={bx(i) + 10} y={top + 58 + k * 15} fontSize="11.5" fill={quiet}>{t}</text>
          ))}
          <line x1={bx(i) + 10} y1={top + 98} x2={bx(i) + bw - 10} y2={top + 98} stroke={edge} strokeWidth="1" strokeDasharray="2 3" />
          {s.badge.map((t, k) => (
            <text key={t} x={bx(i) + 10} y={top + 116 + k * 16} fontSize="11.5" fontWeight={k % 2 === 0 && false ? 700 : 400} fill={ink}>{t}</text>
          ))}
          {i < steps.length - 1 && <path d={`M${bx(i) + bw} ${top + bh / 2}H${bx(i + 1)}`} stroke={edge} strokeWidth="1.5" markerEnd="url(#arrow)" fill="none" />}
        </g>
      ))}

      <text x="20" y="338" fontSize="12.5" fontWeight="600" fill={ink}>failure playgrounds (a pre-broken script each: symptom, diagnose, fix)</text>
      {play.map((p, i) => (
        <g key={p.id}>
          <rect x={20 + i * 243} y="348" width="234" height="74" rx="8" fill={tint} stroke={ink} strokeWidth="1.3" strokeDasharray="5 3" />
          <text x={32 + i * 243} y="368" fontSize="13" fontWeight="700" fill={ink}>{p.id}</text>
          {p.lines.map((t, k) => (
            <text key={k} x={56 + i * 243} y={368 + k * 15} fontSize="11.5" fill={ink}>{t}</text>
          ))}
        </g>
      ))}
      <text x="20" y="446" fontSize="11.5" fill={quiet}>Runs on: an NVIDIA GPU with 12 GB for everything (T4 16 GB without the 7 B cell); CPU runs the</text>
      <text x="20" y="461" fontSize="11.5" fill={quiet}>by-hand sections with the 0.5 B sibling. Numbers: the book's run on an RTX 3060 12 GB, float16.</text>
    </svg>
  );
}
