// Training and validation loss of the reference run. Every point and value comes from
// ch-3-3-05.props.json (data/make-props.py, from data/lab-3-3-tinygpt/loss-curves-reference.csv,
// samples.json and config.json); the two reference lines are the printed log V and unigram loss (props).
import { C, mono, grp, linScale, Marker, halo } from './kit.jsx';

export default function Ch3305LossCurves({
  step = [], trainLoss = [], valLoss = [], trainFinal = '', valFinal = '', logV = 0, unigram = 0,
  sampleSteps = [], tokensSeen = 0, passes = 0, elapsedS = 0, machine = '',
}) {
  const title = `Training and validation loss of the reference run on an ${machine}: both start at log V = ${logV}, fall below the unigram loss ${unigram} before step 250, and end at ${trainFinal} (train) and ${valFinal} (validation); a zoom on steps 1,000 to 8,000 shows the curves separating.`;
  if (!step.length) return null;
  const last = step.length - 1;
  const maxStep = step[last];
  const x0 = 70, x1 = 640;
  const X = linScale(0, maxStep, x0, x1);

  const series = [
    { name: 'train', ys: trainLoss, col: C.accent, shape: 'circle', filled: true, dash: undefined, lab: `train ${trainFinal}` },
    { name: 'validation', ys: valLoss, col: C.cat3, shape: 'square', filled: false, dash: '6 3', lab: `validation ${valFinal}` },
  ];

  function panel({ top, bottom, lo, hi, ticks, xticks, from, labelDy }) {
    const Y = linScale(lo, hi, bottom, top);
    const idx = step.map((s, i) => i).filter((i) => step[i] >= from);
    const px = (s) => linScale(from, maxStep, x0, x1)(s);
    return (
      <g>
        {ticks.map((v) => (
          <g key={v}>
            <line x1={x0} y1={Y(v)} x2={x1} y2={Y(v)} stroke={C.grid} strokeWidth="1" />
            <text x={x0 - 8} y={Y(v) + 4} textAnchor="end" fontSize="11.5" fill={C.quiet}>{v.toFixed(v < 2.8 ? 1 : 0)}</text>
          </g>
        ))}
        <line x1={x0} y1={top} x2={x0} y2={bottom} stroke={C.edge} strokeWidth="1.2" />
        <line x1={x0} y1={bottom} x2={x1} y2={bottom} stroke={C.edge} strokeWidth="1.2" />
        {xticks.map((s) => (
          <g key={s}>
            <line x1={px(s)} y1={bottom} x2={px(s)} y2={bottom + 4} stroke={C.edge} strokeWidth="1" />
            <text x={px(s)} y={bottom + 27} textAnchor={s === from ? 'start' : s === maxStep ? 'end' : 'middle'} fontSize="11.5" fill={C.quiet}>{grp(s)}</text>
          </g>
        ))}
        {/* sample ticks */}
        {sampleSteps.filter((s) => s >= from).map((s) => (
          <line key={s} x1={px(s)} y1={bottom} x2={px(s)} y2={bottom + 12} stroke={C.accent} strokeWidth="3" />
        ))}
        {series.map((se) => (
          <g key={se.name}>
            <path
              d={idx.map((i, k) => `${k ? 'L' : 'M'}${px(step[i]).toFixed(1)} ${Y(se.ys[i]).toFixed(1)}`).join('')}
              fill="none" stroke={se.col} strokeWidth="1.8" strokeDasharray={se.dash} strokeLinejoin="round"
            />
            {idx.map((i) => (
              <Marker key={i} shape={se.shape} filled={se.filled} cx={px(step[i])} cy={Y(se.ys[i])} r={2.7} stroke={se.col} sw={1.3} />
            ))}
          </g>
        ))}
        {/* direct labels at the right end */}
        <text x={x1 + 10} y={Y(trainLoss[last]) + labelDy[0]} fontSize="12.5" fontWeight="700" fill={C.ink}>{series[0].lab}</text>
        <text x={x1 + 10} y={Y(valLoss[last]) + labelDy[1]} fontSize="12.5" fontWeight="700" fill={C.quiet}>{series[1].lab}</text>
      </g>
    );
  }

  // main panel geometry
  const mTop = 60, mBot = 300;
  const mY = linScale(1.8, 10, mBot, mTop);
  // zoom panel geometry
  const zTop = 398, zBot = 540;

  return (
    <svg viewBox="0 0 760 632" role="img" aria-label={title} fontSize="12">
      <title>{title}</title>

      {/* legend */}
      <g>
        <line x1="70" y1="26" x2="104" y2="26" stroke={C.accent} strokeWidth="1.8" />
        <Marker shape="circle" filled cx={87} cy={26} r={2.9} stroke={C.accent} sw={1.3} />
        <text x="110" y="30" fontSize="12.5" fill={C.ink}>train loss (256 fixed windows)</text>
        <line x1="310" y1="26" x2="344" y2="26" stroke={C.cat3} strokeWidth="1.8" strokeDasharray="6 3" />
        <Marker shape="square" filled={false} cx={327} cy={26} r={2.9} stroke={C.cat3} sw={1.3} />
        <text x="350" y="30" fontSize="12.5" fill={C.ink}>validation loss (256 fixed windows)</text>
        <line x1="580" y1="19" x2="580" y2="33" stroke={C.accent} strokeWidth="3" />
        <text x="588" y="30" fontSize="12.5" fill={C.ink}>samples in the chapter</text>
      </g>

      {panel({ top: mTop, bottom: mBot, lo: 1.8, hi: 10, ticks: [2, 4, 6, 8, 10], xticks: [0, 2000, 4000, 6000, 8000], from: 0, labelDy: [14, -6] })}
      <text x="26" y={(mTop + mBot) / 2} textAnchor="middle" fontSize="12.5" fill={C.ink} transform={`rotate(-90 26 ${(mTop + mBot) / 2})`}>loss (nats per token)</text>
      <text x={(x0 + x1) / 2} y={mBot + 46} textAnchor="middle" fontSize="12.5" fill={C.ink}>step</text>

      {/* reference lines */}
      <line x1={x0} y1={mY(logV)} x2={x1} y2={mY(logV)} stroke={C.ink} strokeWidth="1.5" strokeDasharray="1.5 4" strokeLinecap="round" />
      <text x={x1 - 4} y={mY(logV) + 15} textAnchor="end" fontSize="12" fill={C.ink} {...halo}>{`log V = ${logV.toFixed(4)}: a model that has learned nothing`}</text>
      <line x1={x0} y1={mY(unigram)} x2={x1} y2={mY(unigram)} stroke={C.ink} strokeWidth="1.5" strokeDasharray="7 4" />
      <text x={x1 - 4} y={mY(unigram) - 22} textAnchor="end" fontSize="12" fontWeight="600" fill={C.ink} {...halo}>{`unigram loss ${unigram.toFixed(4)}`}</text>
      <text x={x1 - 4} y={mY(unigram) - 7} textAnchor="end" fontSize="12" fill={C.ink} {...halo}>a model that ignores context: predicts every token from its frequency</text>

      <line x1="15" y1="360" x2="745" y2="360" stroke={C.grid} strokeWidth="1.2" />

      <text x="15" y="382" fontSize="13.5" fontWeight="700" fill={C.ink}>Zoom: steps 1,000 to {grp(maxStep)}, loss 1.95 to 2.7</text>
      {panel({ top: zTop, bottom: zBot, lo: 1.95, hi: 2.7, ticks: [2.0, 2.2, 2.4, 2.6], xticks: [1000, 2000, 4000, 6000, 8000], from: 1000, labelDy: [14, -3] })}
      <text x="26" y={(zTop + zBot) / 2} textAnchor="middle" fontSize="12.5" fill={C.ink} transform={`rotate(-90 26 ${(zTop + zBot) / 2})`}>loss</text>
      <text x={(x0 + x1) / 2} y={zBot + 46} textAnchor="middle" fontSize="12.5" fill={C.ink}>step</text>

      <text x="15" y="622" fontSize="12.5" fill={C.ink}>
        {`${grp(tokensSeen)} tokens, ${passes.toFixed(2)} passes over the data; a run on an ${machine} took ${elapsedS} s`}
      </text>
    </svg>
  );
}
