// Memory hierarchy of the RTX 3060: sizes from the driver, bandwidths measured or computed (ch-4-1-04.props.json).
import { C, mono, grp, Pill } from './kit.jsx';

export default function Ch4104MemoryHierarchy({ facts }) {
  const { edge, accent, ink, quiet, bg, surface, tint, cat2, cat3, cat4, border } = C;
  const f = facts;
  const cx = 132;
  const textX = 262;
  const pillX = 590;

  const rows = [
    {
      name: 'Registers',
      w: 90,
      fill: accent,
      textFill: bg,
      size: `${f.registersKB} KB per SM`,
      lines: ['as fast as the lanes'],
      tags: ['driver'],
    },
    {
      name: 'Shared / L1',
      w: 130,
      fill: cat2,
      textFill: bg,
      size: `${f.l1SharedKB} KB per SM (up to ${Math.round(f.sharedPerSmBytes / 1024)} KB as shared)`,
      lines: [
        `≈ ${f.sharedTheoreticalTBs} TB/s theoretical`,
        `(128 B/clock/SM × ${f.sms} SMs × ${f.boostClockGHz} GHz, computed)`,
      ],
      tags: ['driver', 'computed'],
    },
    {
      name: 'L2 cache',
      w: 172,
      fill: cat3,
      textFill: bg,
      size: `${f.l2MiB} MiB (${grp(f.l2Bytes)} B)`,
      lines: [`≥ ${f.l2CopyGBs.toFixed(1)} GB/s measured (copy of 2 MiB, Lab 4.1)`],
      tags: ['driver', 'measured'],
    },
    {
      name: 'Global memory (GDDR6)',
      w: 220,
      fill: cat4,
      textFill: ink,
      size: `${f.vramGB} GB, ${f.busBits}-bit bus`,
      lines: [`${grp(f.bandwidthSpecGBs)} GB/s spec · ${f.bestBandwidthGBs.toFixed(1)} GB/s measured`],
      tags: ['driver', 'measured'],
    },
  ];
  const y0 = 82;
  const rh = 66;
  const step = 76;

  const tagStyle = { driver: 'outline', measured: 'solid', computed: 'dashed' };

  return (
    <svg
      viewBox="0 0 760 506"
      role="img"
      aria-label={`The memory hierarchy of the RTX 3060, from small and fast to big and slow: registers ${f.registersKB} KB per SM; shared memory and L1 ${f.l1SharedKB} KB per SM with about ${f.sharedTheoreticalTBs} TB per second theoretical; L2 cache ${f.l2MiB} MiB with at least ${f.l2CopyGBs.toFixed(1)} GB per second measured; global GDDR6 memory ${f.vramGB} GB at ${f.bandwidthSpecGBs} GB per second spec and ${f.bestBandwidthGBs.toFixed(1)} measured. Sizes come from the driver; bandwidths are measured or computed. Data-centre HBM and CPU memory over PCIe were not run here`}
      fontSize="13"
    >
      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        Memory gets bigger and slower away from the cores
      </text>
      <text x="20" y="52" fontSize="11.5" fill={quiet}>
        RTX 3060. Every row is tagged by where its numbers come from.
      </text>
      <text x="20" y="72" fontSize="11.5" fontWeight="600" fill={ink}>
        faster, smaller ↑
      </text>

      {rows.map((r, i) => {
        const y = y0 + i * step;
        const midY = y + rh / 2;
        const nTags = r.tags.length;
        return (
          <g key={r.name}>
            <rect x={cx - r.w / 2} y={y} width={r.w} height={rh} rx="6" fill={r.fill} stroke={edge} strokeWidth="1.25" />
            <text x={cx} y={midY + 4.5} textAnchor="middle" fontSize="12" fontWeight="600" fill={r.textFill}>
              {r.name === 'Global memory (GDDR6)' ? 'Global memory' : r.name}
            </text>
            {r.name === 'Global memory (GDDR6)' && (
              <text x={cx} y={midY + 20} textAnchor="middle" fontSize="11" fill={r.textFill}>
                GDDR6
              </text>
            )}
            <line x1={cx + r.w / 2 + 4} y1={midY} x2={textX - 8} y2={midY} stroke={border} strokeWidth="1.25" strokeDasharray="3 3" />
            <text x={textX} y={y + 20} fontSize="13" fontWeight="600" fill={ink}>
              {r.size}
            </text>
            {r.lines.map((t, k) => (
              <text key={t} x={textX} y={y + 40 + k * 16} fontSize="11.5" fill={quiet}>
                {t}
              </text>
            ))}
            {r.tags.map((t, k) => (
              <Pill key={t} x={pillX + k * 76} y={y + 22} w={70} text={t} style={tagStyle[t]} size={11} />
            ))}
          </g>
        );
      })}
      <text x="20" y={y0 + 3 * step + rh + 14} fontSize="11.5" fontWeight="600" fill={ink}>
        bigger, slower ↓
      </text>

      {/* beyond the GPU */}
      <rect x="20" y="396" width="720" height="34" rx="6" fill={bg} stroke={edge} strokeWidth="1.25" strokeDasharray="5 3" />
      <text x="34" y="417" fontSize="12" fill={ink}>
        HBM (data-centre GPUs), not run here: Ch 0.1 quotes an H100 with 80 GB at 3.35 TB/s
      </text>
      <rect x="20" y="438" width="720" height="30" rx="6" fill={bg} stroke={edge} strokeWidth="1.25" strokeDasharray="5 3" />
      <text x="34" y="457" fontSize="12" fill={ink}>
        CPU memory over PCIe: not measured here
      </text>

      {/* tag legend */}
      <text x="20" y="494" fontSize="11.5" fontWeight="600" fill={ink}>
        tags
      </text>
      <Pill x={60} y={480} w={70} text="driver" style="outline" size={11} />
      <text x="138" y="494" fontSize="11.5" fill={quiet}>
        read from the driver
      </text>
      <Pill x={282} y={480} w={78} text="measured" style="solid" size={11} />
      <text x="368" y="494" fontSize="11.5" fill={quiet}>
        Lab 4.1 run
      </text>
      <Pill x={470} y={480} w={78} text="computed" style="dashed" size={11} />
      <text x="556" y="494" fontSize="11.5" fill={quiet}>
        arithmetic on other numbers
      </text>
    </svg>
  );
}
