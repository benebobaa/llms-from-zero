// Lab 6.1: what you will build. Numbers come from lab-6-1-01.props.json (data/make-props.py, from data/models.json
// and the Lab 6.1 CSVs; RTX 3060, float16). The 7a counts have no CSV: they are the lab page's printed result.
import { C, grp, ArrowDefs } from './kit.jsx';

export default function Lab6101WhatYouWillBuild({ facts, playgrounds }) {
  const { edge, accent, ink, quiet, bg, surface } = C;
  const f = facts;
  const pg = playgrounds;

  const bw = 136;
  const gap = 10;
  const bx = (i) => 20 + i * (bw + gap);
  const top = 50;
  const bh = 196;

  const steps = [
    { bold: [0, 3], title: ['Load and read', 'the shape'], lines: [`${f.layers} layers`, `${f.kvHeads} key-value heads`, `${grp(f.weightsBytes)} B`, `${grp(f.kvPerToken)} B per token`] },
    { bold: [1, 3], title: ['Write two', 'loops'], lines: ['A: no cache,', `${grp(f.positionsNoCache)} positions`, 'B: with cache,', `${grp(f.positionsCache)} positions`, 'identical tokens'] },
    { title: ['Measure', 'the loop'], lines: ['time per token', 'against position;', 'TTFT for prompts of', `1 to ${grp(f.maxPromptTokens)} tokens`] },
    {
      bold: [4],
      title: ['Measure', 'the ceiling'],
      lines: ['decode vs context:', `loop ${f.loopMs} ms`, `GPU busy ${f.gpuBusyMs} ms`, `graph ${f.graphMs} ms`, `ceiling ${f.ceilingMs.toFixed(2)} ms`],
    },
    { bold: [1], title: ['Measure', 'the cache'], lines: ['bytes measured', '= formula', 'for every batch', 'and length'] },
  ];

  const cardW = 232;
  const cardGap = 12;
  const cx = (i) => 20 + i * (cardW + cardGap);
  const cardTop = 296;
  const cards = [
    { k: '7a', lines: ['a copy of the cache is', 'thrown away:', `${pg.a.distinctBuggy} distinct tokens in ${pg.a.ofTokens}`] },
    { k: '7b', lines: ['position ids restart at 0:', `${pg.b.equalTokens} of ${pg.b.ofTokens} tokens match`, 'the correct run'] },
    { k: '7c', lines: ['OutOfMemoryError from', `${pg.c.failBatch} sequences of 4,096 tokens`, `(${pg.c.largestFitBatch} fit), a score table at`, `${grp(pg.c.scoreTokens)} tokens`] },
  ];

  return (
    <svg
      viewBox="0 0 760 442"
      role="img"
      aria-label={`What you will build in Lab 6.1, five steps. 1 load the model and read its shape: ${f.layers} layers, ${f.kvHeads} key-value heads, ${grp(f.weightsBytes)} bytes of weights, ${grp(f.kvPerToken)} bytes of cache per token. 2 write loop A without a cache, ${grp(f.positionsNoCache)} positions, and loop B with one, ${f.positionsCache} positions, with identical tokens. 3 measure the loop: time per token against position and time to first token from 1 to ${grp(f.maxPromptTokens)} tokens. 4 measure the ceiling: loop ${f.loopMs} ms, GPU busy ${f.gpuBusyMs} ms, graph ${f.graphMs} ms, ceiling ${f.ceilingMs} ms. 5 measure the cache: bytes measured equal the formula. Then three failure playgrounds: 7a a thrown-away copy of the cache gives ${pg.a.distinctBuggy} distinct tokens in ${pg.a.ofTokens}; 7b position ids restarting at 0 match ${pg.b.equalTokens} of ${pg.b.ofTokens} tokens; 7c OutOfMemoryError at ${pg.c.failBatch} sequences of 4,096 tokens and at a score table of ${grp(pg.c.scoreTokens)} tokens`}
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Lab 6.1: write the loop, then measure five things
      </text>

      {steps.map((s, i) => (
        <g key={i}>
          <rect x={bx(i)} y={top} width={bw} height={bh} rx="8" fill={surface} stroke={edge} strokeWidth="1.25" />
          <circle cx={bx(i) + 20} cy={top + 22} r="11" fill={accent} />
          <text x={bx(i) + 20} y={top + 27} textAnchor="middle" fontSize="13" fontWeight="700" fill={bg}>
            {i + 1}
          </text>
          {s.title.map((t, k) => (
            <text key={t} x={bx(i) + 38} y={top + 20 + k * 16} fontSize="12.5" fontWeight="600" fill={ink}>
              {t}
            </text>
          ))}
          <line x1={bx(i) + 12} y1={top + 52} x2={bx(i) + bw - 12} y2={top + 52} stroke={edge} strokeWidth="1" />
          {s.lines.map((t, k) => (
            <text key={t} x={bx(i) + 12} y={top + 76 + k * 20} fontSize="12" fontWeight={s.bold && s.bold.includes(k) ? '600' : '400'} fill={ink}>
              {t}
            </text>
          ))}
          {i < steps.length - 1 && <path d={`M${bx(i) + bw + 1} ${top + bh / 2}H${bx(i + 1) - 2}`} fill="none" stroke={edge} strokeWidth="1.5" markerEnd="url(#arrow)" />}
        </g>
      ))}

      <text x="20" y="282" fontSize="13" fontWeight="600" fill={ink}>
        Then break it three ways (failure playgrounds)
      </text>
      {cards.map((c, i) => (
        <g key={c.k}>
          <rect x={cx(i)} y={cardTop} width={cardW} height="88" rx="8" fill={bg} stroke={edge} strokeWidth="1.25" strokeDasharray="5 3" />
          <text x={cx(i) + 12} y={cardTop + 22} fontSize="14" fontWeight="700" fill={ink}>
            {c.k}
          </text>
          {c.lines.map((t, k) => (
            <text key={t} x={cx(i) + 46} y={cardTop + 22 + k * 16} fontSize="12" fontWeight={(i === 0 && k === 2) || (i === 1 && k === 1) ? '600' : '400'} fill={ink}>
              {t}
            </text>
          ))}
        </g>
      ))}

      <text x="20" y="410" fontSize="11.5" fill={quiet}>
        Runs on: Kaggle / Colab T4 or any NVIDIA GPU with 8 GB or more; CPU runs the code with the
      </text>
      <text x="20" y="426" fontSize="11.5" fill={quiet}>
        0.5 B sibling and small sizes. Numbers shown: RTX 3060, float16.
      </text>
    </svg>
  );
}
