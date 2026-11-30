// Lab 4.3 'what you will build': five stages + three failure playgrounds.
// Measured RTX 3060 badges come from lab-4-3-01.props.json (data/make-props.py,
// from data/lab-4-3-triton/{softmax,attention-bench,io-model}.csv).
import { C, mono } from './kit.jsx';

export default function Lab4301WhatYouWillBuild({
  softmaxMs = '',
  softmaxGbs = '',
  softmaxSpeedup = '',
  triton4kMs = '',
  triton4kTflops = '',
  sdpaSpeedup4k = '',
  sdpa16kMib = '',
  sdpa8kMib = '',
  oomT = '',
  oomInputsMib = '',
  oomMatrixGib = '',
  tiledFp32Diff = '',
  tritonSdpaDiff = '',
}) {
  const { edge, accent, ink, quiet, bg, surface } = C;

  const top = 48;
  const cardH = 210;
  const cardW = 132;
  const gap = 15;
  const xOf = (i) => 20 + i * (cardW + gap);

  const stages = [
    {
      n: '1',
      title: ['Triton fused', 'softmax'],
      badge: [
        { t: '16 lines Python' },
        { t: `${softmaxMs} ms`, bold: true },
        { t: `${softmaxGbs} GB/s`, bold: true },
        { t: `${softmaxSpeedup} vs naive` },
        { t: '4,096 × 4,096' },
      ],
      hot: false,
    },
    {
      n: '2',
      title: ['Online softmax', 'by hand'],
      badge: [
        { t: '[2,1] + [4,0]' },
        { t: '2-chunk trace' },
        { t: 'o = 27.489343', bold: true },
        { t: '|diff| = 0.00', bold: true },
        { t: 'exact in 1 pass' },
      ],
      hot: false,
    },
    {
      n: '3',
      title: ['Tiled PyTorch', 'attention'],
      badge: [
        { t: 'plain PyTorch' },
        { t: 'no T×T tensor' },
        { t: 'fp32 causal:' },
        { t: `diff ${tiledFp32Diff}`, bold: true },
        { t: 'runs on CPU' },
      ],
      hot: false,
    },
    {
      n: '4',
      title: ['Triton', 'FlashAttention'],
      badge: [
        { t: '~70-line kernel' },
        { t: `${triton4kMs} ms (T=4K)`, bold: true },
        { t: `${triton4kTflops} TFLOP/s`, bold: true },
        { t: 'vs SDPA fp16:' },
        { t: `diff ${tritonSdpaDiff}` },
      ],
      hot: true,
    },
    {
      n: '5',
      title: ['Scaling', 'benchmark'],
      badge: [
        { t: 'T = 512 … 16K' },
        { t: 'naive OOM @ 8K', bold: true },
        { t: `SDPA ${sdpaSpeedup4k}`, bold: true },
        { t: 'faster (T=4K)' },
        { t: `${sdpa16kMib} MiB @ 16K` },
      ],
      hot: false,
    },
  ];

  const playgrounds = [
    {
      x: 36,
      tag: '8a · no α rescaling',
      l1: 'o = 20.15 instead of 27.49,',
      l2: 'l = 2.386 vs 1.203 (2× off)',
      l3: 'silent bug — no NaN, no crash',
    },
    {
      x: 270,
      tag: `8b · naive OOM at T = ${oomT}`,
      l1: `only ${oomInputsMib} MiB of Q, K, V`,
      l2: `→ ${oomMatrixGib} GiB OOM error`,
      l3: `SDPA finishes in ${sdpa8kMib} MiB`,
    },
    {
      x: 504,
      tag: '8c · torch.equal in fp16',
      l1: 'torch.equal is False in fp16',
      l2: '(322K/524K differ), yet Flash',
      l3: 'is closer to fp32 than naive',
    },
  ];

  const point = `What you will build in Lab 4.3: five stages verified on the RTX 3060 — 1 Triton fused softmax (16 lines of Python, ${softmaxMs} ms, ${softmaxGbs} GB/s, ${softmaxSpeedup} vs naive on 4,096 by 4,096); 2 Online softmax by hand (2-chunk trace [2, 1] plus [4, 0] gives o = 27.489343, |diff| = 0.00); 3 Tiled PyTorch attention (no T by T tensor, max diff ${tiledFp32Diff} in fp32); 4 Triton FlashAttention (~70-line forward kernel, ${triton4kMs} ms and ${triton4kTflops} TFLOP/s at T=4,096, max diff ${tritonSdpaDiff} vs SDPA); 5 Scaling benchmark (T=512 to 16,384: naive OOM at ${oomT}, SDPA ${sdpaSpeedup4k} faster at 4,096, ${sdpa16kMib} MiB at 16,384). Below, three failure playgrounds: 8a no alpha rescaling, 8b naive OOM at T=${oomT}, 8c torch.equal False in fp16.`;

  return (
    <svg viewBox="0 0 760 458" role="img" aria-label={point} fontSize="13">
      <title>{point}</title>
      <defs>
        <marker id="lab43-arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        What you will build in Lab 4.3
      </text>

      {/* Pipeline connectors */}
      <g fill="none" stroke={edge} strokeWidth="1.4">
        {[0, 1, 2, 3].map((i) => (
          <path
            key={`pa-${i}`}
            d={`M${xOf(i) + cardW + 2} ${top + 98}H${xOf(i + 1) - 2}`}
            markerEnd="url(#lab43-arr)"
          />
        ))}
        <path
          d={`M${xOf(4) + cardW / 2} ${top + cardH + 1}V${top + cardH + 14}H380V${top + cardH + 24}`}
          strokeDasharray="4 3"
          markerEnd="url(#lab43-arr)"
        />
      </g>

      {/* Five stage cards */}
      {stages.map((s, i) => {
        const x = xOf(i);
        const cx = x + cardW / 2;
        const badgeY = top + 102;
        const badgeH = 98;
        return (
          <g key={s.n}>
            <rect
              x={x}
              y={top}
              width={cardW}
              height={cardH}
              rx="9"
              fill={s.hot ? accent : surface}
              fillOpacity={s.hot ? 0.08 : 1}
              stroke={s.hot ? accent : edge}
              strokeWidth={s.hot ? 1.75 : 1.25}
            />
            <circle cx={cx} cy={top + 22} r="11" fill={bg} stroke={accent} strokeWidth="1.5" />
            <text x={cx} y={top + 26} textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
              {s.n}
            </text>
            {s.title.map((line, j) => (
              <text
                key={`${s.n}-t-${j}`}
                x={cx}
                y={top + 52 + j * 16}
                textAnchor="middle"
                fontSize={j === 0 ? '12.5' : '11.5'}
                fontWeight={j === 0 ? '600' : '500'}
                fill={j === 0 ? ink : quiet}
              >
                {line}
              </text>
            ))}

            {/* Verified RTX 3060 badge */}
            <rect
              x={x + 6}
              y={badgeY}
              width={cardW - 12}
              height={badgeH}
              rx="6"
              fill={bg}
              stroke={s.hot ? accent : edge}
              strokeWidth={s.hot ? 1.4 : 1.15}
            />
            {s.badge.map((line, j) => (
              <text
                key={`${s.n}-b-${j}`}
                x={cx}
                y={badgeY + 18 + j * 16.5}
                textAnchor="middle"
                fontSize="11.5"
                fontFamily={mono}
                fontWeight={line.bold ? '700' : '400'}
                fill={line.bold ? ink : quiet}
              >
                {line.t}
              </text>
            ))}
          </g>
        );
      })}

      {/* Failure playgrounds band */}
      <rect
        x="20"
        y="286"
        width="720"
        height="136"
        rx="10"
        fill={surface}
        stroke={accent}
        strokeWidth="1.25"
        strokeDasharray="4 3"
      />
      <text x="36" y="308" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.05em" fill={ink}>
        THREE FAILURE PLAYGROUNDS (SYMPTOM → DIAGNOSE → FIX)
      </text>

      {playgrounds.map((p) => (
        <g key={p.tag}>
          <rect x={p.x} y="320" width="220" height="88" rx="8" fill={bg} stroke={edge} strokeWidth="1.2" />
          <text x={p.x + 12} y="340" fontSize="12" fontWeight="700" fill={ink}>
            {p.tag}
          </text>
          <text x={p.x + 12} y="360" fontSize="11.5" fill={quiet}>
            {p.l1}
          </text>
          <text x={p.x + 12} y="377" fontSize="11.5" fill={quiet}>
            {p.l2}
          </text>
          <text x={p.x + 12} y="395" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
            {p.l3}
          </text>
        </g>
      ))}

      {/* Footer */}
      <text x="20" y="444" fontSize="11.5" fill={quiet}>
        Runs on: Kaggle / Colab GPU or any NVIDIA GPU with Triton; online softmax &amp; precision cells also run on CPU
      </text>
    </svg>
  );
}
