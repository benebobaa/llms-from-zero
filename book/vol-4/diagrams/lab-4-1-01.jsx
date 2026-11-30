// What you will build in Lab 4.1. Badges come from lab-4-1-01.props.json (data/make-props.py, from the
// Lab 4.1 CSVs). The three playground figures are quoted from the chapter (printed by the lab, not saved as CSV).
import { C, mono, grp } from './kit.jsx';

export default function Lab4101WhatYouWillBuild({ facts, playgrounds }) {
  const { edge, accent, ink, quiet, bg, surface, tint, border } = C;
  const f = facts;

  const bw = 130;
  const bx = (i) => 21 + i * 147;
  const stages = [
    { title: 'Spec sheet', sub: ['read from the driver'], badge: [`ridge ${f.ridgeSpec}`] },
    { title: 'Bandwidth', sub: ['copy and add,', '4 K to 256 M', 'elements'], badge: [`${f.bestBandwidthGBs} GB/s`, `${f.bestBandwidthPct} % of spec`] },
    { title: 'Matmul', sub: ['float32 / float16', 'n = 64 ... 8,192'], badge: [`${grp(f.mm4096Fp32, 1)} f32`, `${grp(f.mm4096Fp16, 1)} f16`, 'GFLOP/s, n=4096'] },
    { title: 'Launch and fusion', sub: ['tiny op, then a', 'fused chain'], badge: [`${f.launchBackToBackUs} µs`, 'per tiny op', `fused ${f.fusionSpeedup.toFixed(2)} ×`] },
    { title: 'Roofline', sub: ['every point on', 'one chart'], badge: [`${f.rooflinePoints} points`] },
  ];
  const top = 60;
  const bh = 168;

  const plays = [
    { x: 20, tag: '7a', title: 'a speed above the peak', sub: ["a speed above the chip's", 'peak (no synchronize)'] },
    { x: 266, tag: '7b', title: 'exp, tanh, erf', sub: [`all take ${playgrounds.expTanhErfMs} ms`, 'as much as x + 1'] },
    { x: 512, tag: '7c', title: 'the first call', sub: [`first call ${playgrounds.firstCallMs} ms,`, `second ${playgrounds.secondCallMs} ms`] },
  ];

  const mid = (i) => bx(i) + bw / 2;

  return (
    <svg
      viewBox="0 0 760 450"
      role="img"
      aria-label={`What you will build in Lab 4.1: five steps, read the spec sheet from the driver (ridge ${f.ridgeSpec}), measure bandwidth (${f.bestBandwidthGBs} GB per second, ${f.bestBandwidthPct} percent of spec), matrix multiply in float32 and float16 (${grp(f.mm4096Fp32, 1)} and ${grp(f.mm4096Fp16, 1)} GFLOP per second at n = 4096), launch cost and fusion (${f.launchBackToBackUs} microseconds per tiny operation, fused chain ${f.fusionSpeedup.toFixed(2)} times faster), and put every point on one roofline. A side branch from bandwidth to launch and fusion asks where the weights-times-batch time starts to grow. Three failure playgrounds 7a, 7b and 7c break the measurements`}
      fontSize="13"
    >
      <defs>
        <marker id="lab4-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
      </defs>

      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        What you will build in Lab 4.1
      </text>

      {/* connectors between stages */}
      <g fill="none" stroke={edge} strokeWidth="1.35">
        {[0, 1, 2, 3].map((i) => (
          <path key={i} d={`M${bx(i) + bw + 1} ${top + bh / 2}H${bx(i + 1) - 2}`} markerEnd="url(#lab4-arrow)" />
        ))}
        {/* side branch: bandwidth -> launch and fusion */}
        <path d={`M${mid(1)} ${top + bh + 1}V${top + bh + 30}H${mid(3)}V${top + bh + 2}`} strokeDasharray="5 3" markerEnd="url(#lab4-arrow)" />
      </g>

      {stages.map((s, i) => {
        const last = i === stages.length - 1;
        return (
          <g key={s.title}>
            <rect
              x={bx(i)}
              y={top}
              width={bw}
              height={bh}
              rx="8"
              fill={last ? tint : i === 0 ? surface : bg}
              stroke={last ? accent : edge}
              strokeWidth={last ? 1.8 : 1.25}
            />
            <circle cx={bx(i) + 16} cy={top + 18} r="9.5" fill={accent} />
            <text x={bx(i) + 16} y={top + 22} textAnchor="middle" fontSize="11.5" fontWeight="600" fill={bg}>
              {i + 1}
            </text>
            <text x={bx(i) + 32} y={top + 23} fontSize="12.5" fontWeight="600" fill={ink}>
              {s.title.length > 12 ? s.title.split(' ')[0] : s.title}
            </text>
            {s.title === 'Launch and fusion' && (
              <text x={bx(i) + 32} y={top + 38} fontSize="12.5" fontWeight="600" fill={ink}>
                and fusion
              </text>
            )}
            {s.sub.map((t, k) => (
              <text key={t} x={bx(i) + 10} y={top + 58 + k * 15} fontSize="11.5" fill={quiet}>
                {t}
              </text>
            ))}
            <rect x={bx(i) + 6} y={top + 108} width={bw - 12} height={s.badge.length * 15 + 8} rx="5" fill={bg} stroke={edge} strokeWidth="1.1" />
            {s.badge.map((t, k) => (
              <text key={t} x={bx(i) + bw / 2} y={top + 123 + k * 15} textAnchor="middle" fontSize="11" fontFamily={mono} fontWeight={k === 0 ? '600' : '400'} fill={ink}>
                {t}
              </text>
            ))}
          </g>
        );
      })}

      <text x={(mid(1) + mid(3)) / 2} y={top + bh + 48} textAnchor="middle" fontSize="11.5" fill={ink}>
        weights × batch: where does the time start to grow?
      </text>

      {/* failure playgrounds */}
      <rect x="20" y="288" width="720" height="104" rx="10" fill={surface} stroke={accent} strokeWidth="1.25" strokeDasharray="4 3" />
      <text x="36" y="310" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={ink}>
        THREE FAILURE PLAYGROUNDS (SYMPTOM → DIAGNOSE → FIX)
      </text>
      {plays.map((p) => (
        <g key={p.tag}>
          <rect x={p.x + 12} y="320" width="204" height="60" rx="8" fill={bg} stroke={edge} strokeWidth="1.2" />
          <text x={p.x + 24} y="340" fontSize="12" fontWeight="600" fill={ink}>
            {p.tag} · {p.title}
          </text>
          {p.sub.map((t, k) => (
            <text key={t} x={p.x + 24} y={357 + k * 14} fontSize="11.5" fill={quiet}>
              {t}
            </text>
          ))}
        </g>
      ))}

      <text x="20" y="418" fontSize="11.5" fill={quiet}>
        Numbers are from the book's RTX 3060 run (yours will differ).
      </text>
      <text x="20" y="438" fontSize="12" fill={ink}>
        Runs on: Kaggle / Colab T4 or any NVIDIA GPU; CPU runs the code with small sizes.
      </text>
    </svg>
  );
}
