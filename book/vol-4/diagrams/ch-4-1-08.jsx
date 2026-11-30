// Fusion before and after. Times, bandwidths and byte counts come from ch-4-1-08.props.json
// (data/make-props.py, from data/lab-4-1-roofline/fusion.csv).
import { C, mono, grp } from './kit.jsx';

const ms = (v) => (v < 0.1 ? v.toFixed(5) : v.toFixed(3));

export default function Ch4108Fusion({ big, small, softmax = [] }) {
  const { edge, accent, ink, quiet, bg, surface, tint, muted, cat3 } = C;

  const un = big.unfused;
  const fu = big.fused;
  const speed = un.ms / fu.ms;
  const bytesRatio = un.idealBytes / fu.idealBytes;
  const smallRatio = small.unfused.ms / small.fused.ms;
  const [sm5, smC, smT] = softmax;
  const smRatio = sm5.ms / smC.ms;
  const log2n = Math.round(Math.log2(un.n));

  const kernels = ['multiply', 'add', 'GELU'];
  const kw = 134;
  const kx = (i) => 20 + i * 158;
  const half = un.idealBytes / 3 / 2; // read (and write) bytes per kernel and element: 4

  const arrow = (id) => (
    <marker id={id} viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M0 0L10 5L0 10z" fill={edge} />
    </marker>
  );

  // right panel x
  const rx = 504;
  const barMax = 226;

  return (
    <svg
      viewBox="0 0 760 566"
      role="img"
      aria-label={`Fusion before and after: y = gelu(x * 2 + 1) as three kernels moves ${un.idealBytes} bytes per element, one fused kernel moves ${fu.idealBytes}. Measured on 2^${log2n} floats: three kernels ${ms(un.ms)} ms, fused ${ms(fu.ms)} ms, a ${speed.toFixed(2)} times speed-up equal to ${un.idealBytes} over ${fu.idealBytes}, both at ${un.gbs} GB per second. At 65,536 floats fusion loses: ${ms(small.unfused.ms)} ms unfused against ${ms(small.fused.ms)} ms compiled, ${smallRatio.toFixed(2)} times, because of fixed per-call overhead. Softmax in five operations takes ${ms(sm5.ms)} ms against ${ms(smC.ms)} compiled and ${ms(smT.ms)} for torch.softmax, ${smRatio.toFixed(2)} times`}
      fontSize="13"
    >
      <defs>
        {arrow('fu-a1')}
      </defs>
      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        Fusion: move the data once
      </text>

      {/* ---------- top: three kernels ---------- */}
      <text x="20" y="56" fontSize="11.5" fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        BEFORE · THREE KERNELS: y = gelu(x × 2 + 1)
      </text>
      {kernels.map((k, i) => {
        const cx = kx(i) + kw / 2;
        return (
          <g key={k}>
            <rect x={kx(i)} y="68" width={kw} height="40" rx="6" fill={bg} stroke={edge} strokeWidth="1.3" />
            <text x={cx} y="86" textAnchor="middle" fontSize="11" fill={quiet}>
              kernel {i + 1}
            </text>
            <text x={cx} y="101" textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
              {k}
            </text>
            <path d={`M${cx - 22} 172V112`} stroke={edge} strokeWidth="1.4" fill="none" markerEnd="url(#fu-a1)" />
            <path d={`M${cx + 22} 112V172`} stroke={edge} strokeWidth="1.4" fill="none" markerEnd="url(#fu-a1)" />
            <text x={cx - 28} y="146" textAnchor="end" fontSize="11" fill={ink}>
              read {half} B
            </text>
            <text x={cx + 28} y="146" fontSize="11" fill={ink}>
              write {half} B
            </text>
          </g>
        );
      })}
      <rect x="20" y="174" width="448" height="24" rx="4" fill={tint} stroke={edge} strokeWidth="1.3" />
      <text x="244" y="191" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        GPU memory
      </text>
      <text x="244" y="220" textAnchor="middle" fontSize="13" fontWeight="600" fill={ink}>
        {un.idealBytes} B per element
      </text>

      {/* ---------- bottom: fused ---------- */}
      <text x="20" y="252" fontSize="11.5" fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        AFTER · ONE FUSED KERNEL
      </text>
      <rect x="88" y="264" width="312" height="40" rx="6" fill={accent} />
      <text x="244" y="289" textAnchor="middle" fontSize="12.5" fontWeight="600" fill={bg}>
        fused: multiply, add, GELU
      </text>
      <path d="M222 360V308" stroke={edge} strokeWidth="1.4" fill="none" markerEnd="url(#fu-a1)" />
      <path d="M266 308V360" stroke={edge} strokeWidth="1.4" fill="none" markerEnd="url(#fu-a1)" />
      <text x="216" y="338" textAnchor="end" fontSize="11" fill={ink}>
        read {fu.idealBytes / 2} B
      </text>
      <text x="272" y="338" fontSize="11" fill={ink}>
        write {fu.idealBytes / 2} B
      </text>
      <rect x="20" y="362" width="448" height="24" rx="4" fill={tint} stroke={edge} strokeWidth="1.3" />
      <text x="244" y="379" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        GPU memory
      </text>
      <text x="244" y="408" textAnchor="middle" fontSize="13" fontWeight="600" fill={ink}>
        {fu.idealBytes} B per element
      </text>

      {/* ---------- right panel A: measured ---------- */}
      <rect x={rx - 12} y="46" width="248" height="192" rx="8" fill={surface} stroke={edge} strokeWidth="1.2" />
      <text x={rx} y="66" fontSize="11.5" fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        MEASURED, 2^{log2n} FLOATS
      </text>
      <text x={rx} y="88" fontSize="12" fill={ink}>
        three kernels {ms(un.ms)} ms
      </text>
      <rect x={rx} y="94" width={barMax} height="16" fill={muted} stroke={edge} strokeWidth="1.1" />
      <text x={rx} y="126" fontSize="11" fontFamily={mono} fill={quiet}>
        {un.gbs} GB/s (ideal bytes)
      </text>
      <text x={rx} y="148" fontSize="12" fill={ink}>
        fused {ms(fu.ms)} ms
      </text>
      <rect x={rx} y="154" width={barMax * (fu.ms / un.ms)} height="16" fill={accent} stroke={accent} strokeWidth="1.1" />
      <text x={rx} y="186" fontSize="11" fontFamily={mono} fill={quiet}>
        {fu.gbs} GB/s (ideal bytes)
      </text>
      <text x={rx} y="214" fontSize="15" fontWeight="600" fill={ink}>
        {speed.toFixed(2)} × = {un.idealBytes} / {fu.idealBytes}
      </text>
      <text x={rx} y="230" fontSize="11" fill={quiet}>
        same GB/s: fewer bytes, not faster memory
      </text>

      {/* ---------- right panel B: when fusion loses ---------- */}
      <rect x={rx - 12} y="252" width="248" height="156" rx="8" fill={bg} stroke={edge} strokeWidth="1.2" strokeDasharray="5 3" />
      <text x={rx} y="272" fontSize="11.5" fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        FUSION LOSES: {grp(small.unfused.n)} FLOATS
      </text>
      <text x={rx} y="294" fontSize="12" fill={ink}>
        unfused {ms(small.unfused.ms)} ms
      </text>
      <rect x={rx} y="300" width={barMax * (small.unfused.ms / small.fused.ms)} height="14" fill={muted} stroke={edge} strokeWidth="1.1" />
      <text x={rx} y="336" fontSize="12" fill={ink}>
        compiled {ms(small.fused.ms)} ms
      </text>
      <rect x={rx} y="342" width={barMax} height="14" fill={accent} stroke={accent} strokeWidth="1.1" />
      <text x={rx} y="380" fontSize="15" fontWeight="600" fill={ink}>
        {smallRatio.toFixed(2)} ×
      </text>
      <text x={rx} y="398" fontSize="11" fill={quiet}>
        fixed per-call overhead
      </text>

      {/* ---------- softmax strip ---------- */}
      <rect x="20" y="424" width="720" height="112" rx="8" fill={bg} stroke={edge} strokeWidth="1.2" />
      <text x="34" y="446" fontSize="11.5" fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        SOFTMAX, 4096 × 4096 FLOATS
      </text>
      {[
        { r: sm5, name: '5 ops', tone: muted },
        { r: smC, name: '5 ops, compiled', tone: accent },
        { r: smT, name: 'torch.softmax', tone: cat3 },
      ].map((e, i) => (
        <g key={e.name}>
          <text x="34" y={472 + i * 24} fontSize="12" fill={ink}>
            {e.name}
          </text>
          <rect x="176" y={461 + i * 24} width={(e.r.ms / sm5.ms) * 330} height="14" fill={e.tone} stroke={edge} strokeWidth="1.1" />
          <text x={176 + (e.r.ms / sm5.ms) * 330 + 8} y={472 + i * 24} fontSize="11.5" fontFamily={mono} fill={ink}>
            {ms(e.r.ms)} ms · {e.r.idealBytes} B
          </text>
        </g>
      ))}
      <text x="726" y="478" textAnchor="end" fontSize="15" fontWeight="600" fill={ink}>
        {smRatio.toFixed(2)} ×
      </text>
      <text x="726" y="496" textAnchor="end" fontSize="11.5" fill={ink}>
        = {sm5.idealBytes} / {smC.idealBytes}
      </text>
      <text x="726" y="514" textAnchor="end" fontSize="11" fill={quiet}>
        compiled vs 5 ops
      </text>

      <text x="20" y="556" fontSize="11.5" fill={quiet}>
        RTX 3060, Lab 4.1. B = bytes per element moved; bandwidth counts the ideal bytes. Fused versions via torch.compile.
      </text>
    </svg>
  );
}
