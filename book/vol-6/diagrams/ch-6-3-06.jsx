// Ch 6.3, part 4: activation outliers. Left: max channel / median channel of the input of every linear layer
// (activation-outliers.csv, 512 tokens). Right: output error of four ways to compute one layer (w8a8-error.csv).
// Numbers come from ch-6-3-06.props.json (data/make-props.py).
import { C, grp, logScale, linScale, halo } from './kit.jsx';

export default function Ch6306ActivationOutliers({ ratios = [], median, medianLayer, medianLayerIndex, top = [], errorLayer, errors = [], outlierChannels }) {
  const { edge, grid, accent, cat2, cat3, cat4, ink, quiet, bg } = C;
  const W = 760;
  const H = 396;
  const lx0 = 64;
  const lx1 = 396;
  const t = 100;
  const b = 340;
  const Y = logScale(0.1, 10000, b, t);
  const X = (i) => lx0 + 8 + (i / (ratios.length - 1)) * (lx1 - lx0 - 16);
  const f1 = (v) => Number(v).toFixed(1);

  const labels = ['activations 16-bit', 'int8, one scale per tensor', 'int8, one scale per token', `LLM.int8 split (${outlierChannels} outlier channels in 16-bit)`];
  const fills = [cat4, cat2, cat3, accent];
  const rx0 = 452;
  const rx1 = 700;
  const RX = linScale(0, 6, rx0, rx1);

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`Activation outliers. Left: for each of the ${ratios.length} linear layers, the largest input channel divided by the median channel, on a log axis. The median layer is ${f1(median)} (${medianLayer}). The top points are ${top.map((p) => `${p.layer} at ${grp(p.ratio)}`).join(', ')}; for ${top[0].layer} the largest channel reaches ${grp(top[0].channelMax)} while the median channel's largest value is ${top[0].channelMedian}. Right: the output error of ${errorLayer} against the 16-bit answer, weights int8 per row throughout: ${labels.map((l, i) => `${l} ${errors[i].toFixed(2)} percent`).join('; ')}`}
      fontSize="13"
    >
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        A handful of activation channels reach thousands while the rest stay below one
      </text>

      {/* left panel */}
      <text x="20" y="54" fontSize="12.5" fontWeight="600" fill={ink}>largest channel / median channel, per layer</text>
      <text x="20" y="70" fontSize="11.5" fill={quiet}>{`one dot per linear layer (${ratios.length}), log axis`}</text>
      {[0.1, 1, 10, 100, 1000, 10000].map((v) => (
        <g key={v}>
          <line x1={lx0} y1={Y(v)} x2={lx1} y2={Y(v)} stroke={grid} strokeWidth="1" />
          <text x={lx0 - 6} y={Y(v) + 4} textAnchor="end" fontSize="11.5" fill={quiet}>{grp(v, v < 1 ? 1 : 0)}</text>
        </g>
      ))}
      <line x1={lx0} y1={t} x2={lx0} y2={b} stroke={edge} strokeWidth="1.15" />
      <line x1={lx0} y1={b} x2={lx1} y2={b} stroke={edge} strokeWidth="1.15" />
      {ratios.map((v, i) => (
        <circle key={i} cx={X(i)} cy={Y(v)} r="2.3" fill={cat3} stroke={ink} strokeWidth="0.5" />
      ))}
      <line x1={lx0} y1={Y(median)} x2={lx1} y2={Y(median)} stroke={ink} strokeWidth="1.3" strokeDasharray="6 3" />
      <line x1={lx0 + 10} y1={Y(0.45)} x2={lx0 + 34} y2={Y(0.45)} stroke={ink} strokeWidth="1.3" strokeDasharray="6 3" />
      <text x={lx0 + 40} y={Y(0.45) + 4} fontSize="11.5" fill={ink}>{`median layer ${f1(median)} (${medianLayer})`}</text>
      {top.map((p, k) => {
        const x = X(p.index);
        const y = Y(p.ratio);
        const left = k === 2;
        const tx = left ? x + 12 : x + 11;
        const ty = k === 0 ? y + 4 : k === 1 ? y + 36 : y + 24;
        return (
          <g key={p.layer}>
            {k === 1 && <line x1={x + 2} y1={y + 5} x2={x + 10} y2={ty - 4} stroke={ink} strokeWidth="1" />}
            <circle cx={x} cy={y} r="5" fill={accent} stroke={ink} strokeWidth="1.5" />
            <text x={tx} y={ty} textAnchor={left ? 'end' : 'start'} fontSize="11.5" fontWeight={k === 0 ? 700 : 400} fill={ink} {...halo}>{`${p.layer}: ${grp(p.ratio)}`}</text>
            {k === 0 && <text x={X(top[1].index) + 11} y={ty + 14} fontSize="11.5" fill={ink} {...halo}>{`(largest channel ${grp(p.channelMax)}, median channel ${p.channelMedian.toFixed(2)})`}</text>}
          </g>
        );
      })}
      <text x={(lx0 + lx1) / 2} y={b + 22} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>linear layers, in network order</text>

      {/* right panel */}
      <text x={rx0 - 30} y="54" fontSize="12.5" fontWeight="600" fill={ink}>output error of one layer (%)</text>
      <text x={rx0 - 30} y="70" fontSize="11.5" fill={quiet}>{errorLayer}</text>
      <text x={rx0 - 30} y="84" fontSize="11.5" fill={quiet}>against the 16-bit answer; weights int8 per row</text>
      {errors.map((e, i) => {
        const y = 118 + i * 58;
        return (
          <g key={i}>
            <text x={rx0 - 30} y={y} fontSize="11.5" fontWeight={i === 3 ? 700 : 400} fill={ink}>{labels[i]}</text>
            <rect x={rx0 - 30} y={y + 6} width={Math.max(RX(e) - (rx0 - 30), 1)} height="20" fill={fills[i]} stroke={ink} strokeWidth="1.3" />
            <text x={rx0 - 30 + Math.max(RX(e) - (rx0 - 30), 1) + 6} y={y + 21} fontSize="12" fontWeight="700" fill={ink}>{`${e.toFixed(2)} %`}</text>
          </g>
        );
      })}
      <line x1={rx0 - 30} y1="108" x2={rx0 - 30} y2="340" stroke={edge} strokeWidth="1.15" />

      <text x="20" y={H - 14} fontSize="11.5" fill={quiet}>512 tokens of WikiText-2; 16-bit serving model; Lab 6.3</text>
    </svg>
  );
}
