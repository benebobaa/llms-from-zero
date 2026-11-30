// Weights times a batch of b vectors. Reads ch-4-1-09.props.json (data/make-props.py, from
// data/lab-4-1-roofline/skinny.csv). No measured number is typed in this file.
import { C, mono, grp, Marker } from './kit.jsx';

export default function Ch4109WeightsTimesBatch({ n, weightsMiB, ridgeFp16, ridgeBatch, ridgeBatchRounded, series = [] }) {
  const { edge, grid, accent, cat2, ink, quiet, bg } = C;
  const halo = { stroke: bg, strokeWidth: 3.5, paintOrder: 'stroke' };

  const W = 760;
  const H = 604;
  const pad = { left: 70, right: 150 };
  const plotW = W - pad.left - pad.right;
  const right = pad.left + plotW;
  const xLo = -0.4;
  const xHi = 9.4;
  const X = (b) => pad.left + ((Math.log2(b) - xLo) / (xHi - xLo)) * plotW;

  const top1 = 72;
  const h1 = 280;
  const top2 = 404;
  const h2 = 112;
  const msMax = 3;
  const gfMax = 28000;
  const Y1 = (v) => top1 + (1 - v / msMax) * h1;
  const Y2 = (v) => top2 + (1 - v / gfMax) * h2;

  const f16 = series.find((s) => s.id === 'float16').points;
  const f32 = series.find((s) => s.id === 'float32').points;
  const at = (arr, b) => arr.find((p) => p.b === b);
  const bs = f16.map((p) => p.b);

  const styles = {
    float16: { stroke: accent, dash: undefined, shape: 'circle', filled: true },
    float32: { stroke: cat2, dash: '6 3.5', shape: 'square', filled: false },
  };

  // polyline clipped at the top of the panel (points beyond msMax leave the chart)
  function clippedPath(points, key, Y, vMax) {
    let d = '';
    let clip = null;
    for (let i = 0; i < points.length; i += 1) {
      const p = points[i];
      const x = X(p.b);
      if (p[key] <= vMax) {
        d += `${d ? 'L' : 'M'}${x.toFixed(1)} ${Y(p[key]).toFixed(1)}`;
      } else {
        if (i > 0 && points[i - 1][key] <= vMax) {
          const q = points[i - 1];
          const t = (vMax - q[key]) / (p[key] - q[key]);
          const cx = X(q.b) + t * (x - X(q.b));
          d += `L${cx.toFixed(1)} ${Y(vMax).toFixed(1)}`;
          clip = { x: cx, y: Y(vMax) };
        }
        break;
      }
    }
    return { d, clip };
  }

  const ridgeX = X(ridgeBatch);
  const p1 = at(f16, 1);
  const p64 = at(f16, 64);
  const p128 = at(f16, 128);
  const p512 = at(f16, 512);
  const off = f32.filter((p) => p.ms > msMax);
  const more = Math.round((p64.ms / p1.ms - 1) * 100);

  const Panel = ({ top, h, Y, ticks, fmt, label }) => (
    <g>
      <text x={pad.left} y={top - 10} fontSize="11.5" fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        {label}
      </text>
      {ticks.map((v) => (
        <g key={v}>
          <line x1={pad.left} y1={Y(v)} x2={right} y2={Y(v)} stroke={grid} strokeWidth="1" />
          <text x={pad.left - 9} y={Y(v) + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {fmt(v)}
          </text>
        </g>
      ))}
      {bs.map((b) => (
        <line key={b} x1={X(b)} y1={top} x2={X(b)} y2={top + h} stroke={grid} strokeWidth="1" />
      ))}
      <rect x={pad.left} y={top} width={plotW} height={h} fill="none" stroke={edge} strokeWidth="1.15" />
    </g>
  );

  const clip16 = clippedPath(f16, 'ms', Y1, msMax);
  const clip32 = clippedPath(f32, 'ms', Y1, msMax);

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`Measured on the RTX 3060: time for one multiply of a ${grp(n)} by ${grp(n)} matrix (${weightsMiB} MiB in float16) by b vectors, and the GFLOP per second achieved. In float16 the time barely moves from ${p1.ms.toFixed(4)} ms at b = 1 to ${p64.ms.toFixed(4)} ms at b = 64, ${more} percent more for 64 times the work, then grows past the ridge at about b = ${ridgeBatchRounded}: ${p128.ms.toFixed(4)} ms at b = 128 and ${p512.ms.toFixed(3)} ms at b = 512. The float32 curve is higher and leaves the chart`}
      fontSize="13"
    >
      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        Weights times a batch: one read of the weights serves b vectors
      </text>

      <Panel top={top1} h={h1} Y={Y1} ticks={[0, 1, 2, 3]} fmt={(v) => v} label="TIME PER MULTIPLY, MS" />
      <Panel top={top2} h={h2} Y={Y2} ticks={[0, 10000, 20000]} fmt={(v) => grp(v)} label="ACHIEVED GFLOP/S" />

      {/* x axis labels under the lower panel */}
      {bs.map((b) => (
        <text key={b} x={X(b)} y={top2 + h2 + 18} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
          {b}
        </text>
      ))}
      <text x={pad.left + plotW / 2} y={top2 + h2 + 42} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
        batch b: vectors multiplied at once (log scale)
      </text>

      {/* ridge */}
      <line x1={ridgeX} y1={top1} x2={ridgeX} y2={top2 + h2} stroke={ink} strokeWidth="1.4" strokeDasharray="6 4" />
      <text x={ridgeX - 7} y={top1 + 16} textAnchor="end" fontSize="11.5" fontWeight="600" fill={ink} {...halo}>
        float16 ridge {ridgeFp16} FLOP/byte
      </text>
      <text x={ridgeX - 7} y={top1 + 31} textAnchor="end" fontSize="11.5" fill={ink} {...halo}>
        (b ≈ {ridgeBatchRounded})
      </text>

      {/* series, time panel */}
      {[
        { id: 'float32', pts: f32, c: clip32 },
        { id: 'float16', pts: f16, c: clip16 },
      ].map(({ id, pts, c }) => {
        const st = styles[id];
        return (
          <g key={id}>
            <path d={c.d} fill="none" stroke={st.stroke} strokeWidth="2" strokeDasharray={st.dash} />
            {pts.filter((p) => p.ms <= msMax).map((p) => (
              <Marker key={p.b} shape={st.shape} filled={st.filled} cx={X(p.b)} cy={Y1(p.ms)} r={3.4} stroke={st.stroke} sw={1.4} />
            ))}
            {c.clip && (
              <polygon points={`${c.clip.x},${c.clip.y - 9} ${c.clip.x - 5},${c.clip.y + 1} ${c.clip.x + 5},${c.clip.y + 1}`} fill={st.stroke} />
            )}
          </g>
        );
      })}

      {/* series, GFLOP/s panel */}
      {[
        { id: 'float32', pts: f32 },
        { id: 'float16', pts: f16 },
      ].map(({ id, pts }) => {
        const st = styles[id];
        const d = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${X(p.b).toFixed(1)} ${Y2(p.gflops).toFixed(1)}`).join(' ');
        return (
          <g key={id}>
            <path d={d} fill="none" stroke={st.stroke} strokeWidth="2" strokeDasharray={st.dash} />
            {pts.map((p) => (
              <Marker key={p.b} shape={st.shape} filled={st.filled} cx={X(p.b)} cy={Y2(p.gflops)} r={3.2} stroke={st.stroke} sw={1.3} />
            ))}
            <text x={right + 10} y={Y2(pts[pts.length - 1].gflops) + 4} fontSize="11.5" fontWeight="600" fill={ink}>
              {id} {grp(pts[pts.length - 1].gflops)}
            </text>
          </g>
        );
      })}

      {/* legend */}
      <g transform={`translate(${pad.left + 10}, ${top1 + 12})`}>
        <line x1="0" y1="0" x2="22" y2="0" stroke={accent} strokeWidth="2" />
        <Marker shape="circle" filled cx={11} cy={0} r={3.4} stroke={accent} sw={1.4} />
        <text x="30" y="4" fontSize="11.5" fill={ink}>
          float16 (solid)
        </text>
        <line x1="0" y1="18" x2="22" y2="18" stroke={cat2} strokeWidth="2" strokeDasharray="6 3.5" />
        <Marker shape="square" filled={false} cx={11} cy={18} r={3.4} stroke={cat2} sw={1.4} />
        <text x="30" y="22" fontSize="11.5" fill={ink}>
          float32 (dashed)
        </text>
      </g>

      {/* annotations */}
      <text x={pad.left + 8} y={top1 + h1 - 12} fontSize="11.5" fill={ink}>
        {p1.ms.toFixed(4)} ms at b = 1: {p1.gbs.toFixed(1)} GB/s, {Math.round(p1.gflops)} GFLOP/s
      </text>
      <g>
        <text x={X(64) + 4} y={Y1(p64.ms) - 34} textAnchor="end" fontSize="11.5" fill={ink}>
          {p64.ms.toFixed(4)} ms at b = 64
        </text>
        <text x={X(64) + 4} y={Y1(p64.ms) - 20} textAnchor="end" fontSize="11.5" fill={ink}>
          ({more} % more for 64 × the work)
        </text>
        <line x1={X(64)} y1={Y1(p64.ms) - 15} x2={X(64)} y2={Y1(p64.ms) - 6} stroke={edge} strokeWidth="1" />
      </g>
      <text x={X(128) + 10} y={Y1(p128.ms) + 20} fontSize="11.5" fill={ink}>
        {p128.ms.toFixed(4)} ms at b = 128
      </text>
      <g>
        <line x1={X(512) + 5} y1={Y1(p512.ms)} x2={right + 10} y2={Y1(p512.ms) + 20} stroke={edge} strokeWidth="1" />
        <text x={right + 12} y={Y1(p512.ms) + 24} fontSize="11.5" fill={ink}>
          {p512.ms.toFixed(3)} ms
        </text>
        <text x={right + 12} y={Y1(p512.ms) + 38} fontSize="11.5" fill={ink}>
          at b = 512
        </text>
      </g>
      <g>
        <text x={pad.left + 10} y={top1 + 64} fontSize="11.5" fontWeight="600" fill={ink}>
          ▲ float32 leaves the chart:
        </text>
        {off.map((p, i) => (
          <text key={p.b} x={pad.left + 26} y={top1 + 79 + i * 14} fontSize="11.5" fill={ink}>
            {p.ms.toFixed(3)} ms at b = {p.b}
          </text>
        ))}
      </g>

      <text x="20" y={H - 12} fontSize="11.5" fill={quiet}>
        {grp(n)} × {grp(n)} weights ({weightsMiB} MiB in float16); one read of the weights serves b vectors. RTX 3060, Lab 4.1.
      </text>
    </svg>
  );
}
