// Ch 4.1 at a glance. Numbers come from ch-4-1-01.props.json (data/make-props.py, from the Lab 4.1 CSVs).
import { C, mono, grp, Pill } from './kit.jsx';

export default function Ch4101AtAGlance({ facts }) {
  const { edge, accent, ink, quiet, bg, surface, tint } = C;
  const f = facts;

  const boxes = [
    {
      x: 20,
      title: 'Compute',
      unit: 'FLOP/s',
      lines: [`${grp(f.lanes)} lanes`, `${f.peakFp32TFlops} TFLOP/s spec`],
      parts: ['part 1', 'part 2'],
    },
    {
      x: 265,
      title: 'Memory',
      unit: 'bytes/s',
      lines: [`${grp(f.bandwidthSpecGBs)} GB/s spec`, `${Math.round(f.bestBandwidthGBs)} GB/s measured`],
      parts: ['part 3', 'part 6', 'part 7'],
    },
    {
      x: 510,
      title: 'Overhead',
      unit: 'time to start',
      lines: ['a few µs to start any kernel', `${f.launchBackToBackUs.toFixed(1)} µs measured`],
      parts: ['part 5'],
    },
  ];
  const bw = 230;

  // roofline sketch (shape only): axes at (448, 436) .. (730, 312)
  const ox = 452;
  const oy = 440;
  const ridgeX = 600;
  const topY = 356;

  return (
    <svg
      viewBox="0 0 760 506"
      role="img"
      aria-label="Ch 4.1 at a glance: how fast GPU code can run is set by one of three limits, compute (FLOP per second), memory (bytes per second) or overhead (a few microseconds to start a kernel). Arithmetic intensity, FLOP per byte, tells which: attainable speed is the smaller of the compute peak and intensity times bandwidth"
      fontSize="13"
    >
      <defs>
        <marker id="glance-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
      </defs>

      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        Ch 4.1 at a glance: one of three limits sets the speed
      </text>

      {/* centre question */}
      <rect x="230" y="50" width="300" height="52" rx="10" fill={accent} />
      <text x="380" y="82" textAnchor="middle" fontSize="14" fontWeight="600" fill={bg}>
        How fast can this GPU code run?
      </text>

      {/* connectors */}
      <g fill="none" stroke={edge} strokeWidth="1.4">
        <path d="M300 102V124H135V146" markerEnd="url(#glance-arrow)" />
        <path d="M380 102V146" markerEnd="url(#glance-arrow)" />
        <path d="M460 102V124H625V146" markerEnd="url(#glance-arrow)" />
      </g>

      {boxes.map((b) => (
        <g key={b.title}>
          <rect x={b.x} y="148" width={bw} height="124" rx="8" fill={surface} stroke={edge} strokeWidth="1.25" />
          <text x={b.x + 14} y="172" fontSize="14" fontWeight="600" fill={ink}>
            {b.title}
          </text>
          <text x={b.x + bw - 14} y="172" textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {b.unit}
          </text>
          {b.lines.map((t, i) => (
            <text key={t} x={b.x + 14} y={196 + i * 20} fontSize="12.5" fill={i === 0 ? ink : quiet}>
              {t}
            </text>
          ))}
          {b.parts.map((p, i) => (
            <Pill key={p} x={b.x + 14 + i * 62} y={236} w={54} h={20} text={p} style="outline" size={11} />
          ))}
        </g>
      ))}

      {/* formula strip */}
      <rect x="20" y="290" width="400" height="196" rx="10" fill={bg} stroke={edge} strokeWidth="1.25" />
      <text x="36" y="314" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        THE TWO FORMULAS
      </text>
      <text x="36" y="346" fontSize="14" fontFamily={mono} fontWeight="600" fill={ink}>
        intensity = FLOP / bytes
      </text>
      <text x="36" y="378" fontSize="14" fontFamily={mono} fontWeight="600" fill={ink}>
        attainable = min(P, I × B)
      </text>
      <text x="36" y="406" fontSize="11.5" fill={quiet}>
        P = peak FLOP/s, B = bytes/s, I = intensity
      </text>
      <text x="36" y="430" fontSize="12" fill={ink}>
        Left of the ridge, memory is the limit;
      </text>
      <text x="36" y="448" fontSize="12" fill={ink}>
        right of it, compute is. Overhead beats both
      </text>
      <text x="36" y="466" fontSize="12" fill={ink}>
        when the work is shorter than a few µs.
      </text>
      <Pill x={340} y={296} w={64} h={20} text="part 4" style="outline" size={11} />

      {/* roofline sketch: shape only */}
      <rect x="436" y="290" width="304" height="196" rx="10" fill={surface} stroke={edge} strokeWidth="1.25" />
      <text x="452" y="314" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        THE ROOFLINE (SHAPE ONLY)
      </text>
      <rect x={ox} y={topY - 10} width={ridgeX - ox} height={oy - topY + 10} fill={tint} />
      <path d={`M${ox} ${oy}H724`} stroke={edge} strokeWidth="1.3" markerEnd="url(#glance-arrow)" fill="none" />
      <path d={`M${ox} ${oy}V330`} stroke={edge} strokeWidth="1.3" markerEnd="url(#glance-arrow)" fill="none" />
      <path d={`M${ox} ${oy - 4}L${ridgeX} ${topY}H714`} stroke={accent} strokeWidth="2.4" fill="none" />
      <line x1={ridgeX} y1={topY} x2={ridgeX} y2={oy} stroke={edge} strokeWidth="1.2" strokeDasharray="4 3" />
      <text x={ridgeX} y={oy + 16} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
        ridge = P / B
      </text>
      <text x={ridgeX - 8} y={oy - 10} textAnchor="end" fontSize="11.5" fontWeight="600" fill={ink}>
        memory-bound
      </text>
      <text x={ridgeX + 12} y={oy - 10} fontSize="11.5" fontWeight="600" fill={ink}>
        compute-bound
      </text>
      <text x={ox + 30} y={oy - 42} fontSize="11.5" fontFamily={mono} fill={quiet} transform={`rotate(-29.6 ${ox + 30} ${oy - 42})`}>
        slope = B
      </text>
      <text x={ridgeX + 30} y={topY - 8} fontSize="11.5" fontFamily={mono} fill={quiet}>
        flat roof = P
      </text>
      <text x="724" y={oy + 16} textAnchor="end" fontSize="11.5" fill={quiet}>
        intensity I
      </text>
      <text x={ox + 8} y="342" fontSize="11.5" fill={quiet}>
        FLOP/s
      </text>

      <text x="20" y="500" fontSize="11.5" fill={quiet}>
        parts: 1 two designs · 2 SMs and warps · 3 memory · 4 intensity and roofline · 5 cost of starting · 6 fusion · 7 decode
      </text>
    </svg>
  );
}
