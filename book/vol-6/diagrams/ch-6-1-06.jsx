// CHART: time to first token against prompt length, with the compute floor and the weight-read floor, and the
// prefill speed in a second panel. All values come from ch-6-1-06.props.json (data/make-props.py, from
// data/lab-6-1-kvcache/ttft.csv and time-per-token.csv; RTX 3060, float16).
import { C, mono, grp, logScale, linScale, Marker, halo } from './kit.jsx';

export default function Ch6106Ttft({ rows = [], weightReadMs, decodeMedianMs, computeTflops, bodyParameters, bandwidthGBs, stepsAt4096, pctOfComputeFloor, peakTokPerS }) {
  const { edge, grid, accent, cat2, cat3, ink, quiet, bg } = C;

  const W = 760;
  const H = 628;
  const padL = 70;
  const padR = 150;
  const right = W - padR;
  const plotW = right - padL;
  const top1 = 46;
  const h1 = 320;
  const bot1 = top1 + h1;
  const top2 = 410;
  const h2 = 110;
  const bot2 = top2 + h2;

  const X = logScale(1, 16384, padL, right);
  const Y1 = logScale(5, 4000, bot1, top1);
  const Y2 = linScale(0, 9000, bot2, top2);

  const by = (n) => rows.find((r) => r.tokens === n);
  const flat = rows.filter((r) => r.tokens <= 128);
  const flatLo = Math.min(...flat.map((r) => r.ttftMs));
  const flatHi = Math.max(...flat.map((r) => r.ttftMs));
  const last = rows[rows.length - 1];
  const r256 = by(256);
  const r4096 = by(4096);
  const r128 = by(128);
  const r1 = by(1);

  const line1 = (key) => rows.map((r, i) => `${i === 0 ? 'M' : 'L'}${X(r.tokens).toFixed(1)} ${Y1(r[key]).toFixed(1)}`).join('');
  const lineTps = rows.map((r, i) => `${i === 0 ? 'M' : 'L'}${X(r.tokens).toFixed(1)} ${Y2(r.tokPerS).toFixed(1)}`).join('');

  const xTicks = [1, 4, 16, 64, 256, 1024, 4096, 16384];
  const yTicks = [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 4000];

  const ring = (x, y) => <circle cx={x} cy={y} r="7.5" fill="none" stroke={ink} strokeWidth="1.2" />;
  const tag = (x, y, t, anchor = 'end') => (
    <text x={x} y={y} textAnchor={anchor} fontSize="12.5" fontWeight="700" fill={ink} {...halo}>
      {t}
    </text>
  );

  const bx = padL + 12;
  const by0 = top1 + 10;
  const notes = [
    ['a', `1 to 128 tokens: ${flatLo.toFixed(2)} to ${flatHi.toFixed(2)} ms,`],
    ['', 'the same fixed cost as a decode step'],
    ['b', `256 tokens: ${r256.ttftMs.toFixed(2)} ms`],
    ['c', `4,096 tokens: ${r4096.ttftMs.toFixed(2)} ms = ${stepsAt4096} decode steps`],
    ['', `of ${decodeMedianMs.toFixed(2)} ms; ${pctOfComputeFloor['4096']} % of the compute floor (${r4096.computeMs.toFixed(1)} ms)`],
    ['d', `${grp(last.tokens)} tokens: ${grp(last.ttftMs)} ms, ${pctOfComputeFloor['16384']} % of the compute floor`],
  ];

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`Measured time to first token against prompt length on the RTX 3060, log-log, from 1 to ${grp(last.tokens)} tokens. From 1 to 128 tokens it is flat at ${flatLo.toFixed(2)} to ${flatHi.toFixed(2)} ms, the same fixed cost as a decode step, above the ${weightReadMs.toFixed(2)} ms weight-read floor. It is ${r256.ttftMs.toFixed(2)} ms at 256 tokens, ${r4096.ttftMs.toFixed(2)} ms at 4,096, which is ${stepsAt4096} decode steps and ${pctOfComputeFloor['4096']} percent of the compute floor, and ${grp(last.ttftMs)} ms at ${grp(last.tokens)}, ${pctOfComputeFloor['16384']} percent of the compute floor. A second panel shows prefill speed: ${r1.tokPerS.toFixed(0)} tokens per second at 1 token, ${grp(r128.tokPerS)} at 128, a peak of ${grp(peakTokPerS.value)} at ${grp(peakTokPerS.tokens)}, ${grp(last.tokPerS)} at ${grp(last.tokens)}, because attention grows with the square of the length`}
      fontSize="13"
    >
      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Time to first token against prompt length
      </text>

      {/* main panel grid */}
      {yTicks.map((v) => (
        <g key={v}>
          <line x1={padL} y1={Y1(v)} x2={right} y2={Y1(v)} stroke={grid} strokeWidth="1" />
          <text x={padL - 9} y={Y1(v) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {grp(v)}
          </text>
        </g>
      ))}
      {xTicks.map((v) => (
        <g key={v}>
          <line x1={X(v)} y1={top1} x2={X(v)} y2={bot1} stroke={grid} strokeWidth="1" />
          <text x={X(v)} y={bot1 + 17} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {grp(v)}
          </text>
        </g>
      ))}
      <rect x={padL} y={top1} width={plotW} height={h1} fill="none" stroke={edge} strokeWidth="1.15" />
      <text x="16" y={top1 + h1 / 2} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink} transform={`rotate(-90 16 ${top1 + h1 / 2})`}>
        time to first token, ms (log scale)
      </text>

      <defs>
        <clipPath id="plot1">
          <rect x={padL} y={top1} width={plotW} height={h1} />
        </clipPath>
      </defs>

      {/* floors */}
      <path d={`M${padL} ${Y1(weightReadMs)}H${right}`} stroke={cat3} strokeWidth="2" strokeDasharray="2 4" fill="none" />
      <text x={right - 8} y={Y1(weightReadMs) - 7} textAnchor="end" fontSize="11.5" fill={ink} {...halo}>
        {`weight-read floor ${weightReadMs.toFixed(2)} ms (formula)`}
      </text>
      <path d={line1('computeMs')} fill="none" stroke={cat2} strokeWidth="1.9" strokeDasharray="7 4" clipPath="url(#plot1)" />
      {rows.filter((r) => r.computeMs >= 5).map((r) => (
        <Marker key={`f${r.tokens}`} shape="triangle" filled={false} cx={X(r.tokens)} cy={Y1(r.computeMs)} r={3.4} stroke={cat2} sw={1.3} />
      ))}

      {/* measured */}
      <path d={line1('ttftMs')} fill="none" stroke={accent} strokeWidth="2.2" />
      {rows.map((r) => (
        <Marker key={`m${r.tokens}`} shape="circle" filled cx={X(r.tokens)} cy={Y1(r.ttftMs)} r={3.6} stroke={accent} sw={1.4} />
      ))}

      {/* rings and tags */}
      <path d={`M${X(1)} ${Y1(31)}V${Y1(27)}H${X(128)}V${Y1(31)}`} fill="none" stroke={ink} strokeWidth="1.2" />
      {tag(X(11), Y1(31) - 5, 'a', 'middle')}
      {ring(X(256), Y1(r256.ttftMs))}
      {tag(X(256) - 11, Y1(r256.ttftMs) - 6, 'b')}
      {ring(X(4096), Y1(r4096.ttftMs))}
      {tag(X(4096) - 11, Y1(r4096.ttftMs) - 6, 'c')}
      {ring(X(last.tokens), Y1(last.ttftMs))}
      {tag(X(last.tokens) - 12, Y1(last.ttftMs) - 6, 'd')}

      {/* notes box */}
      <rect x={bx - 6} y={by0 - 4} width="358" height="108" rx="6" fill={bg} stroke={edge} strokeWidth="1.1" />
      {notes.map(([k, t], i) => (
        <g key={t}>
          {k && (
            <text x={bx + 2} y={by0 + 14 + i * 16} fontSize="12" fontWeight="700" fill={ink}>
              {k}
            </text>
          )}
          <text x={bx + 18} y={by0 + 14 + i * 16} fontSize="11.5" fill={ink}>
            {t}
          </text>
        </g>
      ))}

      {/* right margin labels */}
      <text x={right + 14} y={Y1(last.ttftMs) - 4} fontSize="12" fontWeight="600" fill={ink}>
        measured TTFT
      </text>
      <text x={right + 14} y={Y1(last.ttftMs) + 10} fontSize="11.5" fill={quiet}>
        solid, circles
      </text>
      <text x={right + 14} y={Y1(last.computeMs) + 24} fontSize="12" fontWeight="600" fill={ink}>
        compute floor
      </text>
      <text x={right + 14} y={Y1(last.computeMs) + 38} fontSize="11.5" fill={quiet}>
        formula, dashed,
      </text>
      <text x={right + 14} y={Y1(last.computeMs) + 52} fontSize="11.5" fill={quiet}>
        triangles
      </text>

      {/* second panel: prefill speed */}
      {[0, 2000, 4000, 6000, 8000].map((v) => (
        <g key={v}>
          <line x1={padL} y1={Y2(v)} x2={right} y2={Y2(v)} stroke={grid} strokeWidth="1" />
          <text x={padL - 9} y={Y2(v) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {grp(v)}
          </text>
        </g>
      ))}
      {xTicks.map((v) => (
        <g key={`p${v}`}>
          <line x1={X(v)} y1={top2} x2={X(v)} y2={bot2} stroke={grid} strokeWidth="1" />
          <text x={X(v)} y={bot2 + 17} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {grp(v)}
          </text>
        </g>
      ))}
      <rect x={padL} y={top2} width={plotW} height={h2} fill="none" stroke={edge} strokeWidth="1.15" />
      <text x="16" y={top2 + h2 / 2} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink} transform={`rotate(-90 16 ${top2 + h2 / 2})`}>
        prefill tokens/s
      </text>
      <text x={padL} y={top2 - 8} fontSize="12" fontWeight="600" fill={ink}>
        Prefill speed: prompt tokens per second
      </text>
      <path d={lineTps} fill="none" stroke={accent} strokeWidth="2.2" />
      {rows.map((r) => (
        <Marker key={`t${r.tokens}`} shape="circle" filled cx={X(r.tokens)} cy={Y2(r.tokPerS)} r={3.4} stroke={accent} sw={1.3} />
      ))}
      <text x={X(1) + 12} y={Y2(r1.tokPerS) - 8} fontSize="11.5" fontFamily={mono} fill={ink} {...halo}>
        {`${Math.round(r1.tokPerS)} at 1`}
      </text>
      <text x={X(128) - 9} y={Y2(r128.tokPerS) - 7} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={ink} {...halo}>
        {`${grp(r128.tokPerS)} at 128`}
      </text>
      <text x={X(peakTokPerS.tokens)} y={Y2(peakTokPerS.value) - 9} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink} {...halo}>
        {`peak ${grp(peakTokPerS.value)} at ${grp(peakTokPerS.tokens)}`}
      </text>
      <text x={X(last.tokens) - 9} y={Y2(last.tokPerS) + 18} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={ink} {...halo}>
        {`${grp(last.tokPerS)} at ${grp(last.tokens)}`}
      </text>
      <text x={padL + 10} y={top2 + 18} fontSize="11.5" fill={quiet}>
        attention grows with the square of the length
      </text>

      <text x={padL + plotW / 2} y={bot2 + 40} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
        prompt length L (tokens, log scale)
      </text>
      <text x="20" y={H - 28} fontSize="11.5" fill={quiet}>
        {`RTX 3060, float16; compute floor counts 2 × ${grp(bodyParameters)} × L plus causal attention, at ${computeTflops} TFLOP/s measured;`}
      </text>
      <text x="20" y={H - 10} fontSize="11.5" fill={quiet}>
        {`weight-read floor = weights / ${bandwidthGBs} GB/s; Lab 6.1`}
      </text>
    </svg>
  );
}
