// Lab 5.1 'What you will build': five pipeline stages + three failure playgrounds.
// CSV-derived figures come from lab-5-1-01.props.json (data/make-props.py from data/lab-5-1-memory/*.csv).
export default function Lab5101WhatYouWillBuild({
  paramsM = '',
  staticMB = '',
  staticBpp = '',
  eager1024 = '',
  sdpaFp32_1024 = '',
  sdpaBf16_1024 = '',
  cfgFp32 = '',
  cfgAll3 = '',
  maxBatchLo = 54,
  maxBatchHi = 185,
  accumDiffFp32 = '',
}) {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // Five stages summing to 676 px + 4 x 11 px gaps = 720 px (x = 20..740)
  const stages = [
    {
      w: 136,
      num: '1',
      title: ['Model &', 'estimator'],
      sub: [`SmallGPT ${paramsM}`, '16 B/param formula'],
      badge: ['master stall:', '1.000000'],
    },
    {
      w: 128,
      num: '2',
      title: ['Static', 'breakdown'],
      sub: ['components.csv'],
      badge: [staticMB, `= ${staticBpp}`],
    },
    {
      w: 152,
      num: '3',
      title: ['Activation', 'growth'],
      sub: ['T = 128…1,024'],
      badge: [`eager ${eager1024}`, `SDPA ${sdpaFp32_1024}/${sdpaBf16_1024}`],
    },
    {
      w: 136,
      num: '4',
      title: ['Six configs', '& max batch'],
      sub: ['configs + max-batch'],
      badge: [`${cfgFp32} → ${cfgAll3}`, `max B: ${maxBatchLo} → ${maxBatchHi}`],
      highlight: true,
    },
    {
      w: 124,
      num: '5',
      title: ['Accumulation', 'check'],
      sub: ['accum-equiv.csv'],
      badge: ['max |Δg| (fp32):', accumDiffFp32],
    },
  ];

  const gap = 11;
  let cursor = 20;
  const laid = stages.map((s) => {
    const x = cursor;
    cursor += s.w + gap;
    return { ...s, x, cx: x + s.w / 2 };
  });

  const playgrounds = [
    {
      x: 34,
      w: 222,
      tag: '7a',
      title: 'unscaled fp16',
      l1: 'loss 0.024 → 27.31 % zero',
      l2: 'block grads (bf16: 0.00 %)',
    },
    {
      x: 269,
      w: 222,
      tag: '7b',
      title: 'accum without / K',
      l1: 'K = 8 without / 8 → 8× grad',
      l2: 'norm; SGD diverges',
    },
    {
      x: 504,
      w: 222,
      tag: '7c',
      title: 'read a CUDA OOM',
      l1: 'fp32 B = 64, T = 512 → OOM',
      l2: '1024.00 MiB (fp32 logits)',
    },
  ];

  const title =
    'Lab 5.1 builds a 29.7M SmallGPT and memory estimator, measures static memory, activation growth, six training configurations, maximum batch size, and accumulation equivalence on an RTX 3060, and diagnoses three failure playgrounds.';

  return (
    <svg
      viewBox="0 0 760 392"
      role="img"
      aria-label={`What you will build in Lab 5.1: ${title} Static breakdown ${staticMB} (${staticBpp}); activation growth at T=1024 eager ${eager1024} vs SDPA ${sdpaFp32_1024} and ${sdpaBf16_1024}; six configs ${cfgFp32} to ${cfgAll3} and max batch ${maxBatchLo} to ${maxBatchHi}; accumulation max delta g ${accumDiffFp32} in fp32. Three failure playgrounds: 7a unscaled fp16, 7b unscaled accumulation, 7c CUDA OOM diagnosis. Runs on NVIDIA GPU (RTX 3060, Kaggle, Colab) with a non-CUDA quick path on laptop CPU or Apple MPS.`}
      fontSize="13"
    >
      <title>{title}</title>
      <defs>
        <marker
          id="l511-arrow"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="5.5"
          markerHeight="5.5"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        What you will build in Lab 5.1
      </text>

      {/* Connecting arrows */}
      <g fill="none" stroke={edge} strokeWidth="1.3">
        {laid.slice(0, -1).map((s, i) => (
          <path key={`arr-${i}`} d={`M${s.x + s.w} 126H${laid[i + 1].x - 1}`} markerEnd="url(#l511-arrow)" />
        ))}
        <path d="M380 206V226" strokeDasharray="4 3" markerEnd="url(#l511-arrow)" />
      </g>

      {/* Five stage boxes */}
      {laid.map((s) => (
        <g key={s.num}>
          <rect
            x={s.x}
            y="48"
            width={s.w}
            height="158"
            rx="8"
            fill={s.highlight ? accent : bg}
            fillOpacity={s.highlight ? 0.06 : 1}
            stroke={s.highlight ? accent : edge}
            strokeWidth={s.highlight ? 1.6 : 1.2}
          />
          <text x={s.cx} y="66" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={quiet}>
            {s.num}
          </text>
          {s.title.map((line, i) => (
            <text
              key={`t-${i}`}
              x={s.cx}
              y={84 + i * 15}
              textAnchor="middle"
              fontSize="12"
              fontWeight="700"
              fill={ink}
            >
              {line}
            </text>
          ))}
          {s.sub.map((line, i) => (
            <text
              key={`s-${i}`}
              x={s.cx}
              y={119 + i * 14}
              textAnchor="middle"
              fontSize="11.5"
              fill={quiet}
            >
              {line}
            </text>
          ))}
          {s.badge.map((line, i) => (
            <text
              key={`b-${i}`}
              x={s.cx}
              y={168 + i * 16}
              textAnchor="middle"
              fontSize="11.5"
              fontFamily={mono}
              fontWeight="700"
              fill={ink}
            >
              {line}
            </text>
          ))}
        </g>
      ))}

      {/* Failure playground band */}
      <rect
        x="20"
        y="228"
        width="720"
        height="128"
        rx="10"
        fill={surface}
        stroke={accent}
        strokeWidth="1.25"
        strokeDasharray="4 3"
      />
      <text
        x="34"
        y="250"
        fontSize="11.5"
        fontFamily={mono}
        fontWeight="700"
        letterSpacing="0.05em"
        fill={ink}
      >
        THREE FAILURE PLAYGROUNDS (SYMPTOM → DIAGNOSE → FIX)
      </text>

      {playgrounds.map((pg) => (
        <g key={pg.tag}>
          <rect x={pg.x} y="262" width={pg.w} height="80" rx="7" fill={bg} stroke={edge} strokeWidth="1.15" />
          <text x={pg.x + 12} y="284" fontSize="12" fontWeight="700" fill={ink}>
            {pg.tag} · {pg.title}
          </text>
          <text x={pg.x + 12} y="306" fontSize="11.5" fill={quiet}>
            {pg.l1}
          </text>
          <text x={pg.x + 12} y="325" fontSize="11.5" fill={quiet}>
            {pg.l2}
          </text>
        </g>
      ))}

      {/* Footer */}
      <text x="20" y="378" fontSize="11.5" fill={quiet}>
        Runs on: NVIDIA GPU (RTX 3060 / Kaggle / Colab); non-CUDA quick path runs on any laptop CPU or Apple MPS
      </text>
    </svg>
  );
}
