// One training step (left) and the learning-rate schedule of the reference run (right).
// The curve and every printed value come from ch-3-3-04.props.json (data/make-props.py, from
// data/lab-3-3-tinygpt/lr-schedule.csv and config.json); none is typed here.
import { C, mono, grp, linScale, Box, ArrowDefs, halo } from './kit.jsx';

const sci = (v, d = 1) => v.toExponential(d);

export default function Ch3304StepAndSchedule({
  steps = 0, warmup = 0, maxLr = 0, minLrRatio = 0, clip = 0, weightDecay = 0, B = 0, T = 0,
  evalEvery = 0, evalWindows = 0, step = [], lr = [], marks = [],
  quickSteps = 0, quickWarmup = 0, quickStep = [], quickLr = [],
}) {
  const title = `One training step and the learning-rate schedule. The step: get a batch of ${B} random windows, forward and loss, backward, clip the gradient norm to ${clip.toFixed(1)}, AdamW step, repeat. The schedule: the learning rate rises linearly over ${warmup} steps to ${sci(maxLr)} and then falls along a cosine to ${minLrRatio} times the peak at step ${grp(steps)}.`;
  if (!step.length) return null;

  // ---------- chart geometry ----------
  const px0 = 410, px1 = 738, py0 = 84, py1 = 360;
  const X = linScale(0, steps, px0, px1);
  const Y = linScale(0, maxLr, py1, py0);
  const path = step.map((s, i) => `${i ? 'L' : 'M'}${X(s).toFixed(1)} ${Y(lr[i]).toFixed(1)}`).join('');
  const xt = [0, steps / 4, steps / 2, (3 * steps) / 4, steps];
  const yt = [0, 0.25, 0.5, 0.75, 1].map((f) => f * maxLr);
  const [m0, m1, m2, m3] = marks;

  // ---------- loop geometry ----------
  const bx = 40, bw = 250;
  const arrow = (d) => <path d={d} fill="none" stroke={C.edge} strokeWidth="1.4" markerEnd="url(#arrow)" />;

  return (
    <svg viewBox="0 0 760 520" role="img" aria-label={title} fontSize="12">
      <title>{title}</title>
      <ArrowDefs />

      <text x="15" y="24" fontSize="15" fontWeight="600" fill={C.ink}>One step of the loop, and the learning rate it uses</text>

      {/* ============ left: the loop ============ */}
      <Box x={bx} y={50} w={bw} h={54} lines={[{ t: 'get_batch:', bold: true }, `${B} random windows [${B}, ${T}]`]} size={12.5} />
      {arrow(`M165 105V126`)}
      <Box x={bx} y={127} w={bw} h={54} lines={[{ t: 'forward → loss', bold: true }, '(bfloat16 on the GPU)']} size={12.5} />
      {arrow(`M165 182V203`)}
      <Box x={bx} y={204} w={bw} h={40} lines={[{ t: 'backward', bold: true }]} size={12.5} />
      {arrow(`M165 245V266`)}
      <Box x={bx} y={267} w={bw} h={44} lines={[{ t: 'clip', bold: true }, `total gradient norm ≤ ${clip.toFixed(1)}`]} size={12.5} />
      {arrow(`M165 312V333`)}
      <Box x={bx} y={334} w={bw} h={64} lines={[{ t: 'AdamW step', bold: true }, '(lr from the schedule;', `weight decay ${weightDecay} on matrices)`]} size={12.5} fill={C.tint} stroke={C.accent} sw={1.8} />
      <path d={`M${bx - 1} 366H20V77H${bx - 2}`} fill="none" stroke={C.accent} strokeWidth="1.8" markerEnd="url(#arrow-dark)" />
      <text x="14" y="228" fontSize="11.5" fill={C.quiet} transform="rotate(-90 14 228)" textAnchor="middle">next step</text>

      {/* side box: every 250 steps */}
      <path d={`M165 399V422`} fill="none" stroke={C.edge} strokeWidth="1.4" strokeDasharray="4 3" markerEnd="url(#arrow)" />
      <Box x={bx} y={423} w={bw} h={80} dash="5 4" lines={[
        { t: `every ${evalEvery} steps:`, bold: true },
        `loss on ${evalWindows} fixed train windows`,
        `and ${evalWindows} fixed validation windows,`,
        'print, save checkpoint',
      ]} size={12} />

      {/* ============ right: the learning-rate chart ============ */}
      <text x="330" y="52" fontSize="13.5" fontWeight="700" fill={C.ink}>learning rate by step (reference run)</text>
      {yt.map((v, i) => (
        <g key={i}>
          <line x1={px0} y1={Y(v)} x2={px1} y2={Y(v)} stroke={C.grid} strokeWidth="1" />
          <text x={px0 - 6} y={Y(v) + 4} textAnchor="end" fontSize="11.5" fill={C.quiet}>{v === 0 ? '0' : sci(v)}</text>
        </g>
      ))}
      {xt.map((v, i) => (
        <g key={i}>
          <line x1={X(v)} y1={py1} x2={X(v)} y2={py1 + 4} stroke={C.edge} strokeWidth="1" />
          <text x={X(v)} y={py1 + 17} textAnchor={i === 0 ? 'start' : i === xt.length - 1 ? 'end' : 'middle'} fontSize="11.5" fill={C.quiet}>{grp(v)}</text>
        </g>
      ))}
      <line x1={px0} y1={py1} x2={px1} y2={py1} stroke={C.edge} strokeWidth="1.2" />
      <line x1={px0} y1={py0} x2={px0} y2={py1} stroke={C.edge} strokeWidth="1.2" />
      <text x={(px0 + px1) / 2} y={py1 + 36} textAnchor="middle" fontSize="12.5" fill={C.ink}>step</text>
      <text x="326" y={(py0 + py1) / 2} textAnchor="middle" fontSize="12.5" fill={C.ink} transform={`rotate(-90 326 ${(py0 + py1) / 2})`}>learning rate</text>

      {/* warm-up shading */}
      <rect x={px0} y={py0} width={X(warmup) - px0} height={py1 - py0} fill={C.muted} fillOpacity="0.55" />
      <line x1={X(warmup)} y1={py0} x2={X(warmup)} y2={py1} stroke={C.edge} strokeWidth="1" strokeDasharray="3 3" />

      <path d={path} fill="none" stroke={C.accent} strokeWidth="2.4" strokeLinejoin="round" />

      {/* four marked points */}
      {marks.map((k, i) => (
        <circle key={i} cx={X(k.step)} cy={Y(k.lr)} r="4.6" fill={i === 1 ? C.accent : C.bg} stroke={C.accent} strokeWidth="2" />
      ))}
      <text x={X(m0.step) + 10} y={Y(m0.lr) - 8} fontSize="12" fontFamily={mono} fill={C.ink} {...halo}>{`step ${grp(m0.step)}: ${sci(m0.lr)}`}</text>
      <text x={X(m1.step) + 10} y={Y(m1.lr) - 8} fontSize="12" fontFamily={mono} fontWeight="700" fill={C.ink} {...halo}>{`step ${grp(m1.step)}: ${sci(m1.lr)} (peak)`}</text>
      <text x={X(m2.step) + 12} y={Y(m2.lr) - 12} fontSize="12" fontFamily={mono} fill={C.ink} {...halo}>{`step ${grp(m2.step)}: ${sci(m2.lr, 3)}`}</text>
      <text x={X(m3.step) - 6} y={Y(m3.lr) + 19} textAnchor="end" fontSize="12" fontFamily={mono} fill={C.ink} {...halo}>{`step ${grp(m3.step)}: ${sci(m3.lr)}`}</text>

      {/* region labels */}
      <path d={`M${X(warmup) + 2} 250L${X(warmup) + 22} 250`} fill="none" stroke={C.ink} strokeWidth="1.2" />
      <text x={X(warmup) + 26} y="248" fontSize="12.5" fontWeight="600" fill={C.ink}>warm-up: linear,</text>
      <text x={X(warmup) + 26} y="263" fontSize="12.5" fontWeight="600" fill={C.ink}>{`${warmup} steps`}</text>
      <text x="600" y="118" fontSize="12.5" fontWeight="600" fill={C.ink}>cosine decay to</text>
      <text x="600" y="133" fontSize="12.5" fontWeight="600" fill={C.ink}>{`${minLrRatio} × peak`}</text>
      {/* the quick setting on its own x axis (optional small chart) */}
      {quickStep.length > 0 && (() => {
        const qx0 = px0, qx1 = px1, qy0 = 424, qy1 = 476;
        const QX = linScale(0, quickSteps, qx0, qx1);
        const QY = linScale(0, maxLr, qy1, qy0);
        const qp = quickStep.map((s, i) => `${i ? 'L' : 'M'}${QX(s).toFixed(1)} ${QY(quickLr[i]).toFixed(1)}`).join('');
        return (
          <g>
            <text x={qx0} y="412" fontSize="12" fill={C.quiet}>{`the quick setting: ${grp(quickSteps)} steps, warm-up ${quickWarmup}, same shape`}</text>
            <line x1={qx0} y1={qy1} x2={qx1} y2={qy1} stroke={C.edge} strokeWidth="1" />
            <line x1={qx0} y1={qy0} x2={qx0} y2={qy1} stroke={C.edge} strokeWidth="1" />
            <path d={qp} fill="none" stroke={C.cat3} strokeWidth="1.8" strokeDasharray="5 3" />
            <text x={qx0} y={qy1 + 14} fontSize="11.5" fill={C.quiet}>0</text>
            <text x={qx1} y={qy1 + 14} textAnchor="end" fontSize="11.5" fill={C.quiet}>{grp(quickSteps)}</text>
            <text x={qx0 - 6} y={qy0 + 4} textAnchor="end" fontSize="11.5" fill={C.quiet}>{sci(maxLr)}</text>
          </g>
        );
      })()}
    </svg>
  );
}
