// Static memory bill per parameter (2 B vs 16 B) and measured RTX 3060 breakdown.
// Right-panel numbers come from ch-5-1-02.props.json (data/make-props.py from components.csv).
export default function Ch5102StaticMemoryBill({
  paramsLabel = '',
  components = [],
}) {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const cat1 = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const cat3 = 'var(--cds-chart-categorical-3)';
  const cat4 = 'var(--cds-chart-categorical-4)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const tint = 'var(--cds-chart-reference-tint)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // Left panel: stacked horizontal bars from 0 to 18 B/param
  const lx0 = 24;
  const lMaxW = 342; // 18 B/param => 19 px per byte
  const pxPerByte = lMaxW / 18;
  const lTicks = [0, 4, 8, 12, 16, 18];

  const rows = [
    {
      label: '16-bit inference',
      total: '2 B/param',
      segs: [{ kind: 'w', bytes: 2, text: 'W 2' }],
    },
    {
      label: 'fp32 + plain SGD',
      total: '8 B/param',
      segs: [
        { kind: 'w', bytes: 4, text: 'W 4 B' },
        { kind: 'g', bytes: 4, text: 'G 4 B' },
      ],
    },
    {
      label: 'fp32 + SGD momentum',
      total: '12 B/param',
      segs: [
        { kind: 'w', bytes: 4, text: 'W 4 B' },
        { kind: 'g', bytes: 4, text: 'G 4 B' },
        { kind: 'm', bytes: 4, text: 'Mom 4 B' },
      ],
    },
    {
      label: 'fp32 / PyTorch autocast + AdamW',
      total: '16 B/param',
      segs: [
        { kind: 'w', bytes: 4, text: 'W 4 B' },
        { kind: 'g', bytes: 4, text: 'G 4 B' },
        { kind: 'm', bytes: 4, text: 'm 4 B' },
        { kind: 'v', bytes: 4, text: 'v 4 B' },
      ],
    },
    {
      label: 'ZeRO mixed precision + AdamW',
      total: '16 B/param',
      segs: [
        { kind: 'w', bytes: 2, text: 'W 2' },
        { kind: 'g', bytes: 2, text: 'G 2' },
        { kind: 'master', bytes: 4, text: 'fp32 4 B' },
        { kind: 'm', bytes: 4, text: 'm 4 B' },
        { kind: 'v', bytes: 4, text: 'v 4 B' },
      ],
    },
  ];

  const segStyle = {
    w: { fill: cat1, textFill: bg, stroke: cat1 },
    g: { fill: cat2, textFill: bg, stroke: cat1 },
    master: { fill: 'url(#c512-hatch-master)', textFill: ink, stroke: cat1 },
    m: { fill: cat3, textFill: bg, stroke: cat1 },
    v: { fill: 'url(#c512-hatch-v)', textFill: ink, stroke: cat1 },
  };

  const rowY0 = 86;
  const rowPitch = 52;
  const barH = 22;

  // Right panel: paired formula vs measured bars (0 to 520 MB)
  const rx0 = 468;
  const rMaxW = 158;
  const rMaxMB = 520;
  const rToW = (mb) => (mb / rMaxMB) * rMaxW;
  const rTicks = [0, 250, 500];

  const title =
    'AdamW training stores 16 bytes per parameter in both pure fp32 and mixed precision, eight times the 2 bytes of 16-bit inference, verified on the RTX 3060.';

  return (
    <svg
      viewBox="0 0 760 474"
      role="img"
      aria-label={`Static memory bill per parameter: ${title} 16-bit inference uses 2 B/param; fp32 plus plain SGD uses 8; SGD momentum uses 12; fp32 or PyTorch autocast plus AdamW uses 16 (4 weights, 4 grads, 4 m, 4 v); ZeRO mixed precision plus AdamW uses 16 (2 weights, 2 grads, plus K = 12 optimizer bundle of 4 master, 4 m, 4 v). Verified on RTX 3060 for SmallGPT (${paramsLabel} parameters): total static 474.82 MB formula vs 483.21 MB measured (16.283 B/param).`}
      fontSize="13"
    >
      <title>{title}</title>
      <defs>
        <pattern id="c512-hatch-master" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="7" height="7" fill={tint} />
          <line x1="0" y1="0" x2="0" y2="7" stroke={cat1} strokeWidth="1.5" />
        </pattern>
        <pattern id="c512-hatch-v" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
          <rect width="6" height="6" fill={bg} />
          <line x1="0" y1="0" x2="0" y2="6" stroke={cat2} strokeWidth="1.4" />
        </pattern>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        The static memory bill per parameter: 2 B vs 16 B
      </text>

      {/* Panel A heading */}
      <text x="20" y="54" fontSize="11.5" fontFamily={mono} fontWeight="700" letterSpacing="0.04em" fill={quiet}>
        A · BYTES PER PARAMETER (0–18 B/PARAM)
      </text>

      {/* Left vertical grid lines */}
      {lTicks.map((t) => {
        const gx = lx0 + t * pxPerByte;
        return (
          <g key={`lt-${t}`}>
            <line x1={gx} y1="68" x2={gx} y2="334" stroke={grid} strokeWidth="1" />
            <text x={gx} y="376" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
              {t}
            </text>
          </g>
        );
      })}
      <line x1={lx0} y1="360" x2={lx0 + lMaxW} y2="360" stroke={edge} strokeWidth="1.1" />
      <text x={lx0 + lMaxW / 2} y="394" textAnchor="middle" fontSize="11.5" fill={quiet}>
        bytes per parameter
      </text>

      {/* Left stacked bars */}
      {rows.map((row, idx) => {
        const yLabel = rowY0 + idx * rowPitch;
        const yBar = yLabel + 6;
        let cur = 0;
        const totalBytes = row.segs.reduce((s, x) => s + x.bytes, 0);
        return (
          <g key={row.label}>
            <text x={lx0} y={yLabel} fontSize="12" fontWeight={idx >= 3 ? '700' : '500'} fill={ink}>
              {row.label}
            </text>
            {row.segs.map((seg, si) => {
              const sx = lx0 + cur * pxPerByte;
              const sw = seg.bytes * pxPerByte;
              cur += seg.bytes;
              const st = segStyle[seg.kind];
              return (
                <g key={`${idx}-${si}`}>
                  <rect
                    x={sx}
                    y={yBar}
                    width={sw}
                    height={barH}
                    fill={st.fill}
                    stroke={st.stroke}
                    strokeWidth="1.1"
                  />
                  <text
                    x={sx + sw / 2}
                    y={yBar + 15}
                    textAnchor="middle"
                    fontSize="11.5"
                    fontFamily={mono}
                    fontWeight="600"
                    fill={st.textFill}
                    stroke={st.textFill === ink ? bg : 'none'}
                    strokeWidth={st.textFill === ink ? 2.8 : 0}
                    paintOrder="stroke"
                  >
                    {seg.text}
                  </text>
                </g>
              );
            })}
            <text
              x={lx0 + totalBytes * pxPerByte + 8}
              y={yBar + 15}
              fontSize="11.5"
              fontFamily={mono}
              fontWeight={idx >= 3 ? '700' : '500'}
              fill={ink}
            >
              {row.total}
            </text>
          </g>
        );
      })}

      {/* Bracket under Row 5 for ZeRO K = 12 B optimizer bundle */}
      <g>
        <path
          d={`M${lx0 + 4 * pxPerByte} 324V331H${lx0 + 16 * pxPerByte}V324`}
          fill="none"
          stroke={cat1}
          strokeWidth="1.3"
        />
        <text
          x={lx0 + 10 * pxPerByte}
          y="347"
          textAnchor="middle"
          fontSize="11.5"
          fontWeight="600"
          fill={ink}
        >
          K = 12 B optimizer bundle (sharded in Ch 5.3)
        </text>
      </g>

      {/* Divider between panels */}
      <line x1="452" y1="48" x2="452" y2="398" stroke={grid} strokeWidth="1.2" />

      {/* Panel B heading */}
      <text x="468" y="54" fontSize="11.5" fontFamily={mono} fontWeight="700" letterSpacing="0.04em" fill={quiet}>
        {`B · RTX 3060 (N = ${paramsLabel})`}
      </text>

      {/* Panel B legend */}
      <g fontSize="11.5" fill={quiet}>
        <rect x="468" y="66" width="16" height="10" fill={bg} stroke={edge} strokeWidth="1.2" strokeDasharray="3 2" />
        <text x="490" y="75">formula</text>
        <rect x="556" y="66" width="16" height="10" fill={cat1} stroke={cat1} strokeWidth="1" />
        <text x="578" y="75">measured (RTX 3060)</text>
      </g>

      {/* Right vertical grid lines */}
      {rTicks.map((t) => {
        const gx = rx0 + rToW(t);
        return (
          <g key={`rt-${t}`}>
            <line x1={gx} y1="86" x2={gx} y2="360" stroke={grid} strokeWidth="1" />
            <text x={gx} y="376" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
              {t}
            </text>
          </g>
        );
      })}
      <line x1={rx0} y1="360" x2={rx0 + rMaxW} y2="360" stroke={edge} strokeWidth="1.1" />
      <text x={rx0 + rMaxW / 2} y="394" textAnchor="middle" fontSize="11.5" fill={quiet}>
        memory (MB)
      </text>

      {/* Right paired bars from components.csv */}
      {components.map((c, idx) => {
        const yTop = 104 + idx * 65;
        const isTotal = c.id === 'total_static';
        return (
          <g key={c.id}>
            <text x={rx0} y={yTop} fontSize="12" fontWeight={isTotal ? '700' : '600'} fill={ink}>
              {c.label}
            </text>
            <text x="740" y={yTop} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
              {c.bPerParamLabel}
            </text>
            {/* Formula bar (hollow dashed) */}
            <rect
              x={rx0}
              y={yTop + 7}
              width={Math.max(2, rToW(c.formulaMB))}
              height="13"
              fill={bg}
              stroke={edge}
              strokeWidth="1.25"
              strokeDasharray="4 2.5"
            />
            <text
              x={rx0 + rToW(c.formulaMB) + 6}
              y={yTop + 18}
              fontSize="11.5"
              fontFamily={mono}
              fill={quiet}
            >
              {c.formulaLabel}
            </text>
            {/* Measured bar (solid) */}
            <rect
              x={rx0}
              y={yTop + 23}
              width={Math.max(2, rToW(c.measuredMB))}
              height="14"
              fill={isTotal ? cat1 : cat2}
              stroke={cat1}
              strokeWidth="1"
            />
            <text
              x={rx0 + rToW(c.measuredMB) + 6}
              y={yTop + 34}
              fontSize="11.5"
              fontFamily={mono}
              fontWeight={isTotal ? '700' : '600'}
              fill={ink}
            >
              {c.measuredLabel}
            </text>
          </g>
        );
      })}

      {/* Footer scale strip */}
      <rect x="20" y="410" width="720" height="50" rx="8" fill={surface} stroke={edge} strokeWidth="1.15" />
      <text x="380" y="429" textAnchor="middle" fontSize="11.5" fill={quiet}>
        Scale check (1 GB = 10⁹ B, 16-bit inference vs 16 B/param AdamW training)
      </text>
      <text x="380" y="449" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
        GPT-2 124M: 0.25 vs 1.99 GB  ·  7B: 14 vs 112 GB  ·  70B: 140 vs 1,120 GB
      </text>
    </svg>
  );
}
