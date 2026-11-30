// Ch 6.3, part 1: the mapping from floats to integers. The eight weights are the chapter's worked example (not
// measured); every derived number below is computed here from them (scale, integers, rounded values, errors).
import { C, ArrowDefs, halo } from './kit.jsx';

const WEIGHTS = [0.12, -0.31, 0.05, 0.27, -0.08, 0.19, -0.22, 1.6];

export default function Ch6302FloatToInt() {
  const { edge, grid, accent, cat3, ink, quiet, bg, tint } = C;
  const W = 760;
  const H = 556;

  const max = Math.max(...WEIGHTS.map(Math.abs));
  const s4 = max / 7;
  const s8 = max / 127;
  const q4 = WEIGHTS.map((w) => Math.round(w / s4));
  const hat4 = q4.map((q) => q * s4);
  const err4 = WEIGHTS.map((w, i) => Math.abs(w - hat4[i]));
  const q8 = WEIGHTS.map((w) => Math.round(w / s8));
  const err8 = WEIGHTS.map((w, i) => Math.abs(w - q8[i] * s8));
  const lo = Math.min(...WEIGHTS);
  const sa = (max - lo) / 15;
  const z = Math.round(-lo / sa);
  const erra = WEIGHTS.map((w) => {
    const q = Math.min(15, Math.max(0, Math.round(w / sa) + z));
    return Math.abs(w - (q - z) * sa);
  });
  const maxErr4 = Math.max(...err4);
  const maxErr8 = Math.max(...err8);
  const maxErrA = Math.max(...erra);
  const fmt = (v, d = 3) => (Math.abs(v) < 5e-4 ? '0.0' : v.toFixed(d));

  // the float axis: linear from -0.5 to 0.4, compressed from 0.4 to 1.5, linear again to 1.7
  const fx = (v) => {
    if (v <= 0.4) return 40 + ((v + 0.5) / 0.9) * 340;
    if (v <= 1.5) return 380 + ((v - 0.4) / 1.1) * 50;
    return 430 + ((v - 1.5) / 0.2) * 100;
  };
  const yF = 120; // float axis
  const yG = 236; // grid axis
  const order = WEIGHTS.map((w, i) => ({ w, i })).sort((a, b) => a.w - b.w);

  const ticks = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7];
  const barX = (i) => 52 + i * 40;
  const barBase = 446;
  const barH = (e) => (e / maxErr4) * 52;

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`The mapping from floats to integers with a scale. Eight example weights, ${WEIGHTS.join(', ')}, sit on a float axis. For int4 with one scale ${(max / 7).toFixed(4)} (the largest weight ${max.toFixed(2)} divided by 7) the grid has the points q times the scale; each weight rounds to the nearest grid point, q = round(w / s), and comes back as w-hat = q times s. The integers are ${q4.join(', ')}; the largest error is ${fmt(maxErr4)}. With int8 the scale is ${s8.toFixed(4)}, the grid is so fine it looks like a ruler and the largest error is ${fmt(maxErr8)}, half a step. The asymmetric form with scale ${sa.toFixed(4)} and zero point ${z} has a largest error of ${fmt(maxErrA)}. The float axis is compressed between 0.4 and 1.5 to fit the outlier 1.60`}
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        The scale sets the spacing of the integer grid; rounding to the nearest point is the error
      </text>

      {/* float axis */}
      <text x="40" y="52" fontSize="12.5" fontWeight="700" fill={ink}>the eight weights, on the float axis</text>
      <line x1={fx(-0.5)} y1={yF} x2={fx(0.4)} y2={yF} stroke={edge} strokeWidth="1.4" />
      <line x1={fx(0.4)} y1={yF} x2={fx(1.5)} y2={yF} stroke={edge} strokeWidth="1.4" strokeDasharray="2 3" />
      <line x1={fx(1.5)} y1={yF} x2={fx(1.7)} y2={yF} stroke={edge} strokeWidth="1.4" />
      {[-0.5, 0, 0.4, 1.5, 1.7].map((v) => (
        <g key={v}>
          <line x1={fx(v)} y1={yF - 4} x2={fx(v)} y2={yF + 4} stroke={edge} strokeWidth="1.2" />
          <text x={fx(v)} y={yF + 17} textAnchor="middle" fontSize="11.5" fill={quiet} {...halo}>
            {v}
          </text>
        </g>
      ))}
      <text x={(fx(0.4) + fx(1.5)) / 2} y={yF - 12} textAnchor="middle" fontSize="11.5" fill={quiet}>
        axis compressed
      </text>
      {order.map(({ w, i }, k) => {
        const lvl = k % 2 === 0 ? 0 : 1;
        const ty = yF - 28 - lvl * 15;
        return (
          <g key={i}>
            <line x1={fx(w)} y1={yF} x2={fx(w)} y2={ty + 4} stroke={grid} strokeWidth="1" />
            <text x={fx(w)} y={ty} textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>
              {w}
            </text>
            <circle cx={fx(w)} cy={yF} r="4.6" fill={accent} stroke={bg} strokeWidth="1.2" />
          </g>
        );
      })}

      {/* arrows from each weight to its nearest grid point */}
      {WEIGHTS.map((w, i) => (
        <line key={i} x1={fx(w)} y1={yF + 24} x2={fx(hat4[i]) + (i === 3 ? 4 : i === 5 ? -3 : 0)} y2={yG - 8} stroke={edge} strokeWidth="1.1" markerEnd="url(#arrow)" />
      ))}

      {/* grid axis */}
      <line x1={fx(-0.5)} y1={yG} x2={fx(0.4)} y2={yG} stroke={edge} strokeWidth="1.4" />
      <line x1={fx(0.4)} y1={yG} x2={fx(1.5)} y2={yG} stroke={edge} strokeWidth="1.4" strokeDasharray="2 3" />
      <line x1={fx(1.5)} y1={yG} x2={fx(1.7)} y2={yG} stroke={edge} strokeWidth="1.4" />
      {ticks.map((q) => (
        <g key={q}>
          <line x1={fx(q * s4)} y1={yG - 7} x2={fx(q * s4)} y2={yG + 7} stroke={ink} strokeWidth="1.6" />
          <text x={fx(q * s4)} y={yG + 22} textAnchor="middle" fontSize="11.5" fill={ink}>
            {q}
          </text>
        </g>
      ))}
      <text x={fx(-0.5) - 2} y={yG + 22} textAnchor="end" fontSize="11.5" fill={quiet}>q =</text>
      {/* rounded values under the used ticks */}
      {[
        { q: -1, t: ['-0.229'] },
        { q: 0, t: ['0.0', '-0.0'] },
        { q: 1, t: ['0.229'] },
        { q: 7, t: ['1.6'] },
      ].map(({ q, t }) => (
        <g key={q}>
          {t.map((s, k) => (
            <text key={s} x={fx(q * s4)} y={yG + 40 + k * 14} textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>
              {s}
            </text>
          ))}
        </g>
      ))}
      <text x="40" y={yG + 76} fontSize="12.5" fontWeight="700" fill={ink}>
        {`the int4 grid, one scale s = ${max.toFixed(2)} / 7 = ${s4.toFixed(4)}`}
      </text>
      <text x="40" y={yG + 92} fontSize="11.5" fill={quiet}>
        grid points q x s; the rounded value is written under its point; q = -7 to -3 lie left of the axis
      </text>

      {/* error bars */}
      <text x="40" y="364" fontSize="12.5" fontWeight="700" fill={ink}>the error of each weight, |w - w-hat|</text>
      <line x1="44" y1={barBase} x2={barX(7) + 40} y2={barBase} stroke={edge} strokeWidth="1.2" />
      {WEIGHTS.map((w, i) => (
        <g key={i}>
          <rect x={barX(i)} y={barBase - barH(err4[i])} width="26" height={Math.max(barH(err4[i]), 1.2)} fill={err4[i] === maxErr4 ? accent : cat3} stroke={ink} strokeWidth="1" />
          <text x={barX(i) + 13} y={barBase - barH(err4[i]) - 5} textAnchor="middle" fontSize="11.5" fontWeight={err4[i] === maxErr4 ? 700 : 400} fill={ink}>
            {fmt(err4[i])}
          </text>
          <text x={barX(i) + 13} y={barBase + 15} textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>
            {w}
          </text>
          <text x={barX(i) + 13} y={barBase + 29} textAnchor="middle" fontSize="11.5" fill={quiet}>
            {fmt(hat4[i], 3)}
          </text>
        </g>
      ))}
      <text x="40" y={barBase + 29} textAnchor="end" fontSize="11.5" fill={quiet} />
      <text x={barX(7) + 56} y={barBase + 15} fontSize="11.5" fill={quiet}>w</text>
      <text x={barX(7) + 56} y={barBase + 29} fontSize="11.5" fill={quiet}>w-hat</text>

      {/* callouts */}
      <rect x="440" y="350" width="304" height="118" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
      <text x="452" y="372" fontSize="12.5" fontWeight="700" fill={ink}>{`scale = ${max.toFixed(2)} / 7 = ${s4.toFixed(4)}`}</text>
      <text x="452" y="394" fontSize="12" fill={ink} fontFamily="ui-monospace, Menlo, Consolas, monospace">q = round(w / s)</text>
      <text x="452" y="412" fontSize="12" fill={ink} fontFamily="ui-monospace, Menlo, Consolas, monospace">w-hat = q x s</text>
      <text x="452" y="436" fontSize="12" fontWeight="700" fill={ink}>{`largest error ${fmt(maxErr4)} (0.12 rounds to 0.229)`}</text>
      <text x="452" y="454" fontSize="11.5" fill={ink}>0.05 rounds to 0, 0.27 to 0.229</text>

      {/* right: int8 */}
      <rect x="560" y="52" width="184" height="232" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
      <text x="572" y="72" fontSize="12.5" fontWeight="700" fill={ink}>int8, same weights</text>
      <text x="572" y="89" fontSize="12" fill={ink}>{`scale ${max.toFixed(2)} / 127 = ${s8.toFixed(4)}`}</text>
      <circle cx={573 + 22 * 3 + 1.2} cy="116" r="4.6" fill={accent} />
      <text x={573 + 22 * 3 + 1.2} y="107" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>0.12</text>
      <line x1={573 + 22 * 3 + 1.2} y1="122" x2={573 + 22 * 3 + 3} y2="134" stroke={edge} strokeWidth="1.1" markerEnd="url(#arrow)" />
      <line x1="572" y1="144" x2="732" y2="144" stroke={edge} strokeWidth="1.2" />
      {Array.from({ length: 54 }, (_, k) => (
        <line key={k} x1={573 + k * 3} y1="138" x2={573 + k * 3} y2="150" stroke={ink} strokeWidth="0.9" />
      ))}
      <text x="572" y="168" fontSize="11.5" fill={quiet}>grid so fine it looks like</text>
      <text x="572" y="182" fontSize="11.5" fill={quiet}>a ruler (schematic)</text>
      <text x="572" y="206" fontSize="11.5" fill={ink}>{`integers ${q8.slice(0, 4).join(', ')},`}</text>
      <text x="572" y="221" fontSize="11.5" fill={ink}>{`${q8.slice(4).join(', ')}`}</text>
      <text x="572" y="246" fontSize="12" fontWeight="700" fill={ink}>{`largest error ${fmt(maxErr8)},`}</text>
      <text x="572" y="262" fontSize="12" fontWeight="700" fill={ink}>half a step</text>

      {/* bottom strip: asymmetric */}
      <rect x="20" y="490" width="724" height="52" rx="8" fill={tint} stroke={ink} strokeWidth="1.3" />
      <text x="32" y="510" fontSize="12.5" fontWeight="700" fill={ink}>asymmetric form</text>
      <text x="154" y="510" fontSize="12" fill={ink} fontFamily="ui-monospace, Menlo, Consolas, monospace">s = (max - min) / (2^bits - 1)</text>
      <text x="32" y="530" fontSize="12" fill={ink}>{`zero point z = ${z} for these numbers, scale ${sa.toFixed(4)}, largest error ${fmt(maxErrA)}; it fits values that are not centred on 0`}</text>
    </svg>
  );
}
