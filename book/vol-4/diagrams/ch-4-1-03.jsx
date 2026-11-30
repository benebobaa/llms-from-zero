// SM, warp, thread: the chip, one SM and one warp with the RTX 3060's counts (ch-4-1-03.props.json).
import { C, grp } from './kit.jsx';

export default function Ch4103SmWarpThread({ facts }) {
  const { edge, accent, ink, quiet, bg, surface, tint, muted } = C;
  const f = facts;

  // view 1: chip grid 7 x 4
  const gx = 24;
  const gy = 78;
  const cell = 22;
  const gap = 4;
  const hi = { r: 1, c: 3 };

  // view 2: one SM
  const smX = 250;
  const parts = Array.from({ length: f.subpartitions }, (_, i) => i);

  // view 3: warp of 32
  const wx = 30;
  const wsq = 18;
  const wgap = 4.2;
  const lastX = wx + (f.warp - 1) * (wsq + wgap) + wsq;

  const mini = (x0, y0, active, label) => (
    <g>
      <text x={x0} y={y0 - 8} fontSize="11.5" fill={ink}>
        {label}
      </text>
      {Array.from({ length: f.warp }, (_, i) => (
        <rect
          key={i}
          x={x0 + i * 11.5}
          y={y0}
          width="9.5"
          height="14"
          fill={active(i) ? accent : bg}
          stroke={active(i) ? accent : muted}
          strokeWidth="1"
          strokeDasharray={active(i) ? undefined : '2 1.5'}
        />
      ))}
    </g>
  );

  return (
    <svg
      viewBox="0 0 760 550"
      role="img"
      aria-label={`From the chip to one SM to one warp: the RTX 3060 has ${f.sms} SMs; each SM has ${f.subpartitions} sub-partitions of ${f.warp} FP32 lanes, ${grp(f.registersPerSm)} registers and ${f.l1SharedKB} KB of L1 and shared memory, and holds up to ${grp(f.threadsPerSm)} threads, ${f.warpsPerSm} warps; a warp is ${f.warp} threads running the same instruction on different data. ${f.sms} times ${grp(f.threadsPerSm)} is ${grp(f.chipThreads)} threads in flight for ${grp(f.lanes)} lanes`}
      fontSize="13"
    >
      <defs>
        <marker id="smw-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
      </defs>

      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        From the chip to one SM to one warp
      </text>

      {/* view 1 */}
      <text x="20" y="56" fontSize="11.5" fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        1 · THE CHIP
      </text>
      {Array.from({ length: 4 }, (_, r) =>
        Array.from({ length: 7 }, (_, c) => {
          const on = r === hi.r && c === hi.c;
          return (
            <rect
              key={`${r}-${c}`}
              x={gx + c * (cell + gap)}
              y={gy + r * (cell + gap)}
              width={cell}
              height={cell}
              rx="2"
              fill={on ? accent : surface}
              stroke={on ? accent : edge}
              strokeWidth={on ? 1.8 : 1.1}
            />
          );
        }),
      )}
      <text x={gx} y={gy + 4 * (cell + gap) + 16} fontSize="12.5" fontWeight="600" fill={ink}>
        {f.sms} SMs
      </text>
      <text x={gx} y={gy + 4 * (cell + gap) + 34} fontSize="11.5" fill={quiet}>
        one highlighted
      </text>
      <path
        d={`M${gx + hi.c * (cell + gap) + cell} ${gy + hi.r * (cell + gap) + 4}L${smX} 84`}
        stroke={edge}
        strokeWidth="1.2"
        strokeDasharray="4 3"
        fill="none"
      />
      <path
        d={`M${gx + hi.c * (cell + gap) + cell} ${gy + hi.r * (cell + gap) + cell}L${smX} 250`}
        stroke={edge}
        strokeWidth="1.2"
        strokeDasharray="4 3"
        fill="none"
      />

      {/* view 2: one SM */}
      <text x={smX} y="56" fontSize="11.5" fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        2 · ONE SM
      </text>
      <rect x={smX} y="66" width="490" height="196" rx="8" fill={surface} stroke={edge} strokeWidth="1.3" />
      <text x={smX + 12} y="86" fontSize="12.5" fontWeight="600" fill={ink}>
        {f.subpartitions} sub-partitions × {f.warp} lanes = {f.lanesPerSm} FP32 lanes
      </text>
      {parts.map((i) => (
        <g key={i}>
          <rect x={smX + 12 + i * 118} y="98" width="110" height="74" rx="4" fill={bg} stroke={edge} strokeWidth="1.25" />
          <rect x={smX + 12 + i * 118} y="98" width="110" height="20" rx="4" fill={tint} stroke={edge} strokeWidth="1.1" />
          <text x={smX + 67 + i * 118} y="112" textAnchor="middle" fontSize="11" fill={ink}>
            warp scheduler
          </text>
          <text x={smX + 67 + i * 118} y="148" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
            {f.warp} FP32 lanes
          </text>
        </g>
      ))}
      <rect x={smX + 12} y="182" width="466" height="20" rx="3" fill={bg} stroke={edge} strokeWidth="1.2" />
      <text x={smX + 245} y="196" textAnchor="middle" fontSize="11.5" fill={ink}>
        registers {grp(f.registersPerSm)} ({f.registersKB} KB)
      </text>
      <rect x={smX + 12} y="208" width="466" height="20" rx="3" fill={tint} stroke={edge} strokeWidth="1.2" />
      <text x={smX + 245} y="222" textAnchor="middle" fontSize="11.5" fill={ink}>
        L1 / shared memory {f.l1SharedKB} KB (up to {Math.round(f.sharedPerSmBytes / 1024)} KB as shared)
      </text>
      <text x={smX + 245} y="248" textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
        up to {grp(f.threadsPerSm)} threads = {f.warpsPerSm} warps resident
      </text>
      <path d={`M${smX + 245} 262V302`} stroke={edge} strokeWidth="1.2" strokeDasharray="4 3" fill="none" markerEnd="url(#smw-arrow)" />
      <text x={smX + 253} y="282" fontSize="11.5" fill={quiet}>
        a warp runs on one sub-partition
      </text>

      {/* view 3: one warp */}
      <text x="20" y="284" fontSize="11.5" fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        3 · ONE WARP = {f.warp} THREADS, ONE SUB-PARTITION
      </text>
      <path d={`M${wx} 312H${lastX}`} stroke={edge} strokeWidth="1.4" markerEnd="url(#smw-arrow)" fill="none" />
      <text x={(wx + lastX) / 2} y="307" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        same instruction
      </text>
      {Array.from({ length: f.warp }, (_, i) => (
        <g key={i}>
          <rect x={wx + i * (wsq + wgap)} y="320" width={wsq} height="22" rx="2" fill={i % 2 ? tint : bg} stroke={edge} strokeWidth="1.1" />
          {(i === 0 || i === f.warp - 1) && (
            <text x={wx + i * (wsq + wgap) + wsq / 2} y="335" textAnchor="middle" fontSize="11" fontWeight="600" fill={ink}>
              {i}
            </text>
          )}
        </g>
      ))}
      <path d={`M${wx} 354H${lastX}`} stroke={edge} strokeWidth="1.4" markerEnd="url(#smw-arrow)" fill="none" />
      <text x={(wx + lastX) / 2} y="372" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        different data
      </text>
      <text x={wx} y="372" fontSize="11.5" fontFamily="ui-monospace, Menlo, Consolas, monospace" fill={quiet}>
        thread 0 ... {f.warp - 1}
      </text>

      {/* callout */}
      <rect x="20" y="388" width="720" height="50" rx="8" fill={accent} />
      <text x="380" y="410" textAnchor="middle" fontSize="12.5" fontWeight="600" fill={bg}>
        {f.sms} × {grp(f.threadsPerSm)} = {grp(f.chipThreads)} threads in flight for {grp(f.lanes)} lanes:
      </text>
      <text x="380" y="428" textAnchor="middle" fontSize="12.5" fill={bg}>
        while one warp waits for memory, the SM runs another.
      </text>

      {/* divergence panel */}
      <rect x="20" y="452" width="720" height="86" rx="8" fill={bg} stroke={edge} strokeWidth="1.2" strokeDasharray="4 3" />
      <text x="32" y="476" fontSize="12" fontWeight="600" fill={ink}>
        divergence
      </text>
      <text x="32" y="492" fontSize="11.5" fill={quiet}>
        an if/else splits a warp
      </text>
      <text x="32" y="508" fontSize="11.5" fill={quiet}>
        into two passes
      </text>
      {mini(190, 478, (i) => i < f.warp / 2, 'pass 1: if-side runs, other lanes wait')}
      {mini(190, 516, (i) => i >= f.warp / 2, 'pass 2: else-side runs, first lanes wait')}
    </svg>
  );
}
