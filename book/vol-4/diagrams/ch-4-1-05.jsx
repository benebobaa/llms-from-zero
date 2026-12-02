// Achieved bandwidth against bytes moved. Reads ch-4-1-05.props.json (data/make-props.py, from
// data/lab-4-1-roofline/bandwidth.csv and specs.csv). No measured number is typed in this file.
import { C, mono, grp, Marker } from './kit.jsx';

function bytesLabel(b) {
  if (b >= 2 ** 30) return `${b / 2 ** 30} GiB`;
  if (b >= 2 ** 20) return `${b / 2 ** 20} MiB`;
  return `${b / 2 ** 10} KiB`;
}

export default function Ch4105Bandwidth({ series = [], specGBs, bestGBs, bestLabel, bestPct, l2Bytes, floorUs, floorSpan, peakCopy }) {
  const { edge, grid, accent, cat2, ink, quiet, bg } = C;

  const pad = { top: 56, right: 118, bottom: 74, left: 62 };
  const W = 760;
  const H = 440;
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const xMin = 15; // 2^15 = 32 KiB
  const xMax = 32; // 2^32 = 4 GiB
  const yMax = 600;
  const toX = (b) => pad.left + ((Math.log2(b) - xMin) / (xMax - xMin)) * plotW;
  const toY = (g) => pad.top + (1 - g / yMax) * plotH;

  const xTicks = [15, 20, 25, 30].map((e) => 2 ** e);
  const yTicks = [0, 100, 200, 300, 400, 500, 600];

  const style = {
    copy: { stroke: accent, dash: undefined, shape: 'circle', filled: true },
    add: { stroke: cat2, dash: '6 3.5', shape: 'square', filled: false },
  };
  const get = (id) => series.find((s) => s.id === id);
  const copy = get('copy');
  const add = get('add');
  const lastOf = (s) => s.points[s.points.length - 1];
  const endX = pad.left + plotW;
  const l2x = toX(l2Bytes);

  const firstCopy = copy.points[0];
  const floorEnd = copy.points.filter((p) => p.bytes <= firstCopy.bytes * floorSpan).slice(-1)[0];

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`Measured on the RTX 3060: achieved bandwidth of copy and add against bytes moved. Small tensors sit on a launch floor of ${floorUs} microseconds; a 2 MiB copy shows ${peakCopy.gbs} GB per second, which is only its bytes divided by the launch floor, not a memory speed (the L2 cache is ${l2Bytes / 2 ** 20} MiB); large tensors plateau at ${bestGBs} GB per second, ${bestPct} percent of the ${specGBs} GB per second spec sheet`}
      fontSize="13"
    >
      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        Achieved bandwidth against tensor size
      </text>

      {yTicks.map((v) => (
        <g key={v}>
          <line x1={pad.left} y1={toY(v)} x2={endX} y2={toY(v)} stroke={grid} strokeWidth="1" />
          <text x={pad.left - 9} y={toY(v) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {v}
          </text>
        </g>
      ))}
      {xTicks.map((b) => (
        <g key={b}>
          <line x1={toX(b)} y1={pad.top} x2={toX(b)} y2={pad.top + plotH} stroke={grid} strokeWidth="1" />
          <text x={toX(b)} y={pad.top + plotH + 18} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {bytesLabel(b)}
          </text>
        </g>
      ))}
      <rect x={pad.left} y={pad.top} width={plotW} height={plotH} fill="none" stroke={edge} strokeWidth="1.15" />
      <text x={pad.left + plotW / 2} y={pad.top + plotH + 44} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
        bytes moved by one operation (log scale)
      </text>
      <text x="16" y={pad.top + plotH / 2} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink} transform={`rotate(-90 16 ${pad.top + plotH / 2})`}>
        achieved GB/s
      </text>

      {/* L2 boundary */}
      <line x1={l2x} y1={pad.top} x2={l2x} y2={pad.top + plotH} stroke={edge} strokeWidth="1.3" strokeDasharray="5 4" />
      <text x={l2x - 6} y={pad.top + plotH - 10} textAnchor="end" fontSize="11.5" fontWeight="600" fill={ink}>
        L2 = {l2Bytes / 2 ** 20} MiB
      </text>

      {/* spec and best-measured lines */}
      <line x1={pad.left} y1={toY(specGBs)} x2={endX} y2={toY(specGBs)} stroke={edge} strokeWidth="1.4" strokeDasharray="7 4" />
      <text x={endX - 6} y={toY(specGBs) - 6} textAnchor="end" fontSize="11.5" fontWeight="600" fill={ink}>
        spec sheet {specGBs} GB/s
      </text>
      <line x1={pad.left} y1={toY(bestGBs)} x2={endX} y2={toY(bestGBs)} stroke={ink} strokeWidth="1.2" />
      <text x={endX - 6} y={toY(bestGBs) + 30} textAnchor="end" fontSize="11.5" fill={ink}>
        best measured {bestGBs} GB/s ({bestLabel})
      </text>

      {/* series */}
      {[copy, add].map((s) => {
        const st = style[s.id];
        const d = s.points.map((p, i) => `${i === 0 ? 'M' : 'L'}${toX(p.bytes).toFixed(1)} ${toY(p.gbs).toFixed(1)}`).join(' ');
        return (
          <g key={s.id}>
            <path d={d} fill="none" stroke={st.stroke} strokeWidth="1.9" strokeDasharray={st.dash} />
            {s.points.map((p) => (
              <Marker key={p.bytes} shape={st.shape} filled={st.filled} cx={toX(p.bytes)} cy={toY(p.gbs)} r={3.4} stroke={st.stroke} sw={1.4} />
            ))}
          </g>
        );
      })}

      {/* direct labels at the right end */}
      <g>
        <line x1={endX + 4} y1={toY(lastOf(add).gbs)} x2={endX + 14} y2={toY(lastOf(add).gbs) - 12} stroke={edge} strokeWidth="1" />
        <Marker shape="square" filled={false} cx={endX + 22} cy={toY(lastOf(add).gbs) - 14} r={3.4} stroke={cat2} sw={1.4} />
        <text x={endX + 30} y={toY(lastOf(add).gbs) - 10} fontSize="11.5" fontWeight="600" fill={ink}>
          add
        </text>
        <line x1={endX + 4} y1={toY(lastOf(copy).gbs)} x2={endX + 14} y2={toY(lastOf(copy).gbs) + 12} stroke={edge} strokeWidth="1" />
        <Marker shape="circle" filled cx={endX + 22} cy={toY(lastOf(copy).gbs) + 14} r={3.4} stroke={accent} sw={1.4} />
        <text x={endX + 30} y={toY(lastOf(copy).gbs) + 18} fontSize="11.5" fontWeight="600" fill={ink}>
          copy
        </text>
        <text x={endX + 8} y={toY(bestGBs) - 44} fontSize="11.5" fill={quiet}>
          {bestPct} %
        </text>
        <text x={endX + 8} y={toY(bestGBs) - 30} fontSize="11.5" fill={quiet}>
          of spec
        </text>
      </g>

      {/* annotations */}
      <text x={toX(peakCopy.bytes) + 12} y={toY(peakCopy.gbs) + 4} fontSize="11.5" fontWeight="600" fill={ink}>
        2 MiB ÷ floor: {peakCopy.gbs} GB/s
      </text>
      <g>
        <text x={pad.left + 10} y={toY(540)} fontSize="11.5" fill={ink}>
          launch floor:
        </text>
        <text x={pad.left + 10} y={toY(540) + 14} fontSize="11.5" fill={ink}>
          {floorUs} µs for {bytesLabel(firstCopy.bytes)}
        </text>
        <text x={pad.left + 10} y={toY(540) + 28} fontSize="11.5" fill={ink}>
          and {floorSpan} times more
        </text>
        <circle cx={toX(firstCopy.bytes)} cy={toY(firstCopy.gbs)} r="8" fill="none" stroke={ink} strokeWidth="1.2" strokeDasharray="2.5 2" />
        <circle cx={toX(floorEnd.bytes)} cy={toY(floorEnd.gbs)} r="8" fill="none" stroke={ink} strokeWidth="1.2" strokeDasharray="2.5 2" />
        <path d={`M${toX(firstCopy.bytes) + 4} ${toY(firstCopy.gbs) - 8}L${pad.left + 34} ${toY(540) + 36}`} stroke={edge} strokeWidth="1" fill="none" strokeDasharray="2 2" />
        <path d={`M${toX(floorEnd.bytes) - 4} ${toY(floorEnd.gbs) - 8}L${pad.left + 120} ${toY(540) + 36}`} stroke={edge} strokeWidth="1" fill="none" strokeDasharray="2 2" />
      </g>

      <text x="20" y="428" fontSize="11.5" fill={quiet}>
        RTX 3060, median of 7 timed loops, CUDA events; Lab 4.1. Solid line with circles: copy (2 tensors); dashed with squares: add (3 tensors).
      </text>
    </svg>
  );
}
