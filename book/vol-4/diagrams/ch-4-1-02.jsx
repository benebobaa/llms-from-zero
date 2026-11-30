// CPU against GPU organisation: two schematic floorplans and the Lab 0.1 matmul figures (ch-4-1-02.props.json).
import { C, grp } from './kit.jsx';

export default function Ch4102CpuVsGpu({ facts }) {
  const { edge, accent, ink, quiet, bg, surface, tint, muted, border } = C;
  const f = facts;
  const top = 66;
  const bottom = 352;

  // ---- CPU floorplan (left chip x 20..370) ----
  const cx0 = 20;
  const chipW = 350;
  const cores = [0, 1, 2, 3].map((i) => ({
    x: cx0 + 12 + (i % 2) * 165,
    y: 96 + Math.floor(i / 2) * 76,
    w: 161,
    h: 70,
    n: i + 1,
  }));

  // ---- GPU floorplan (right chip x 390..740) ----
  const gx0 = 390;
  const cols = 7;
  const smW = 40;
  const smGap = 6.5;
  const gridX = gx0 + (chipW - (cols * smW + (cols - 1) * smGap)) / 2;
  const rowsY = [114, 158, 232, 276];
  const smH = 40;

  const bars = [
    { label: 'PC CPU, 10 cores in a VM', v: f.cpuGflops, tone: muted },
    { label: 'RTX 3060 GPU', v: f.gpuGflops, tone: accent },
  ];
  const barMax = 400;
  const ratio = f.gpuGflops / f.cpuGflops;

  return (
    <svg
      viewBox="0 0 760 488"
      role="img"
      aria-label={`A CPU spends its silicon on a few strong cores with control logic and big caches to finish one task soon; a GPU spends it on ${f.sms} small streaming multiprocessors with ${grp(f.lanes)} simple lanes to finish many tasks per second. Lab 0.1, 4096 by 4096 float32 matrix multiply: PC CPU ${Math.round(f.cpuGflops)} GFLOP/s, RTX 3060 ${grp(f.gpuGflops)} GFLOP/s. Floorplans are schematic`}
      fontSize="13"
    >
      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        Two designs: few strong cores against many simple lanes
      </text>

      {/* ---------- CPU ---------- */}
      <text x={cx0} y="56" fontSize="13" fontWeight="600" fill={ink}>
        CPU, latency-optimised
      </text>
      <rect x={cx0} y={top} width={chipW} height={bottom - top} rx="10" fill={surface} stroke={edge} strokeWidth="1.4" />
      <text x={cx0 + chipW / 2} y="86" textAnchor="middle" fontSize="11.5" fontWeight="600" fill={quiet}>
        a few strong cores (4 drawn)
      </text>
      {cores.map((c) => (
        <g key={c.n}>
          <rect x={c.x} y={c.y} width={c.w} height={c.h} rx="4" fill={bg} stroke={edge} strokeWidth="1.3" />
          <rect x={c.x} y={c.y} width={c.w} height="30" rx="4" fill={tint} stroke={edge} strokeWidth="1.1" />
          <text x={c.x + c.w / 2} y={c.y + 13} textAnchor="middle" fontSize="11" fill={ink}>
            control / branch
          </text>
          <text x={c.x + c.w / 2} y={c.y + 26} textAnchor="middle" fontSize="11" fill={ink}>
            prediction
          </text>
          <text x={c.x + c.w / 2} y={c.y + 54} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
            core {c.n}
          </text>
        </g>
      ))}
      <rect x={cx0 + 12} y="252" width={chipW - 24} height="56" rx="4" fill={tint} stroke={edge} strokeWidth="1.3" />
      <text x={cx0 + chipW / 2} y="285" textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
        big shared cache
      </text>
      <rect x={cx0 + 12} y="318" width={chipW - 24} height="22" rx="3" fill={bg} stroke={edge} strokeWidth="1.2" strokeDasharray="4 3" />
      <text x={cx0 + chipW / 2} y="333" textAnchor="middle" fontSize="11.5" fill={ink}>
        memory controller
      </text>
      <text x={cx0 + chipW / 2} y="376" textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
        one task, finished soon (latency)
      </text>

      {/* ---------- GPU ---------- */}
      <text x={gx0} y="56" fontSize="13" fontWeight="600" fill={ink}>
        GPU, throughput-optimised
      </text>
      <rect x={gx0} y={top} width={chipW} height={bottom - top} rx="10" fill={surface} stroke={edge} strokeWidth="1.4" />
      <text x={gx0 + chipW / 2} y="86" textAnchor="middle" fontSize="11.5" fontWeight="600" fill={quiet}>
        {f.sms} SMs, {grp(f.lanes)} lanes
      </text>
      <rect x={gx0 + 12} y="92" width={chipW - 24} height="16" rx="3" fill={bg} stroke={edge} strokeWidth="1.2" strokeDasharray="4 3" />
      <text x={gx0 + chipW / 2} y="104" textAnchor="middle" fontSize="11" fill={ink}>
        memory controllers
      </text>
      {rowsY.map((y, r) =>
        Array.from({ length: cols }, (_, c) => {
          const x = gridX + c * (smW + smGap);
          return (
            <g key={`${r}-${c}`}>
              <rect x={x} y={y} width={smW} height={smH} rx="2" fill={bg} stroke={edge} strokeWidth="1.1" />
              <rect x={x} y={y} width={smW} height="7" fill={tint} stroke={edge} strokeWidth="1" />
              <rect x={x + 5} y={y + 14} width={smW - 10} height="20" fill={muted} />
            </g>
          );
        }),
      )}
      <rect x={gx0 + 12} y="204" width={chipW - 24} height="22" rx="3" fill={tint} stroke={edge} strokeWidth="1.3" />
      <text x={gx0 + chipW / 2} y="219" textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
        L2 cache (small, shared)
      </text>
      <rect x={gx0 + 12} y="322" width={chipW - 24} height="16" rx="3" fill={bg} stroke={edge} strokeWidth="1.2" strokeDasharray="4 3" />
      <text x={gx0 + chipW / 2} y="334" textAnchor="middle" fontSize="11" fill={ink}>
        memory controllers
      </text>
      <text x={gx0 + chipW / 2} y="376" textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
        many tasks per second (throughput)
      </text>
      {/* legend of one SM block */}
      <g transform={`translate(${gx0}, 392)`}>
        <rect x="0" y="0" width="14" height="14" fill={bg} stroke={edge} strokeWidth="1.1" />
        <rect x="0" y="0" width="14" height="4" fill={tint} stroke={edge} strokeWidth="1" />
        <rect x="3" y="7" width="8" height="5" fill={muted} />
        <text x="22" y="11.5" fontSize="11.5" fill={quiet}>
          one SM: thin strip = its control, grey = its lanes
        </text>
      </g>

      {/* ---------- Lab 0.1 footer ---------- */}
      <rect x="20" y="414" width="720" height="58" rx="8" fill={bg} stroke={edge} strokeWidth="1.2" />
      {bars.map((b, i) => (
        <g key={b.label}>
          <text x="32" y={434 + i * 22} fontSize="11.5" fill={ink}>
            {b.label}
          </text>
          <rect x="196" y={424 + i * 22} width={(b.v / f.gpuGflops) * barMax} height="13" fill={b.tone} stroke={edge} strokeWidth="1" />
          <text x={196 + (b.v / f.gpuGflops) * barMax + 8} y={435 + i * 22} fontSize="11.5" fontWeight="600" fill={ink}>
            {grp(b.v)} GFLOP/s
          </text>
        </g>
      ))}
      <text x="728" y="435" textAnchor="end" fontSize="11.5" fill={quiet}>
        GPU is {ratio.toFixed(1)} × faster here
      </text>
      <text x="20" y="484" fontSize="11.5" fill={quiet}>
        Lab 0.1: 4096 × 4096 float32 matmul. Floorplans are schematic, not to scale.
      </text>
    </svg>
  );
}
