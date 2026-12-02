export default function Ch5301AtAGlance() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const weights = 'var(--cds-chart-categorical-1)';
  const grads = 'var(--cds-chart-categorical-2)';
  const opt = 'var(--cds-chart-categorical-4)';
  const comm = 'var(--cds-chart-categorical-5)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const border = 'var(--cds-border)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const strategies = [
    {
      y: 48,
      h: 66,
      tag: 'part 1–2',
      title: 'Cut the batch: data parallelism (DDP)',
      lines: ['all-reduce gradients, once per step'],
      wire: 'ib',
    },
    {
      y: 124,
      h: 82,
      tag: 'part 3',
      title: 'Cut the state: ZeRO / FSDP',
      lines: ['all-gather weights, reduce-scatter gradients'],
      note: '7 B on 8 GPUs: 112 → 38.5 → 26.25 → 14 GB',
      wire: 'ib',
    },
    {
      y: 216,
      h: 66,
      tag: 'part 4',
      title: 'Cut each layer: tensor parallelism',
      lines: ['all-reduce inside every layer'],
      wire: 'nvlink',
    },
    {
      y: 292,
      h: 76,
      tag: 'part 5',
      title: 'Cut the stack: pipeline parallelism',
      lines: ['activations between stages;'],
      note: 'bubble = (p − 1) / (m + p − 1)',
      wire: 'ib',
    },
  ];

  // Column x bounds
  const leftBox = { x: 20, y: 122, w: 196, h: 174 };
  const midX = 240;
  const midW = 328;
  const wireBand = { x: 604, y: 48, w: 136, h: 320 };

  // Wire row centers
  const nvlinkY = 128;
  const ibY = 266;

  const title =
    'Four things can be cut across GPUs — batch, model state, each layer’s matrices, or the stack of layers — and each cut needs its own communication over NVLink or InfiniBand.';

  return (
    <svg
      viewBox="0 0 760 448"
      role="img"
      aria-label={`Chapter 5.3 at a glance: ${title} One model does not fit or is too slow (memory 16 bytes per parameter times 7 B equals 112 GB; time 6 N D equals 4.2 times 10 to the 22 FLOP for 7 B params and 1 T tokens). Four strategies: data parallelism (part 1-2), ZeRO / FSDP (part 3), tensor parallelism (part 4), pipeline parallelism (part 5), mapped onto the wires (part 6, published, not run here): NVLink and PCIe inside a server, InfiniBand or Ethernet between servers. In production: 3D parallelism equals tensor times pipeline times data, with checkpoint and restart.`}
      fontSize="13"
    >
      <title>{title}</title>
      <defs>
        <marker
          id="c531-arrow"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
        <marker
          id="c531-comm"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="5.5"
          markerHeight="5.5"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={comm} />
        </marker>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        At a glance: four ways to cut the work, and the wires they need
      </text>

      {/* Left problem box */}
      <g>
        <rect
          x={leftBox.x}
          y={leftBox.y}
          width={leftBox.w}
          height={leftBox.h}
          rx="10"
          fill={weights}
          fillOpacity="0.06"
          stroke={weights}
          strokeWidth="1.8"
        />
        <text x={leftBox.x + 12} y={leftBox.y + 26} fontSize="13" fontWeight="700" fill={ink}>
          One model does not fit
        </text>
        <text x={leftBox.x + 12} y={leftBox.y + 44} fontSize="13" fontWeight="700" fill={ink}>
          / is too slow
        </text>
        <line
          x1={leftBox.x + 12}
          y1={leftBox.y + 56}
          x2={leftBox.x + leftBox.w - 12}
          y2={leftBox.y + 56}
          stroke={grid}
          strokeWidth="1"
        />
        <text x={leftBox.x + 12} y={leftBox.y + 76} fontSize="11.5" fontWeight="600" fill={ink}>
          memory:
        </text>
        <text x={leftBox.x + 12} y={leftBox.y + 93} fontSize="11.5" fontFamily={mono} fill={quiet}>
          16 B/param × 7 B = 112 GB
        </text>
        <line
          x1={leftBox.x + 12}
          y1={leftBox.y + 106}
          x2={leftBox.x + leftBox.w - 12}
          y2={leftBox.y + 106}
          stroke={grid}
          strokeWidth="1"
        />
        <text x={leftBox.x + 12} y={leftBox.y + 126} fontSize="11.5" fontWeight="600" fill={ink}>
          time:
        </text>
        <text x={leftBox.x + 12} y={leftBox.y + 143} fontSize="11.5" fontFamily={mono} fill={quiet}>
          6 N D = 4.2 × 10²² FLOP
        </text>
        <text x={leftBox.x + 12} y={leftBox.y + 160} fontSize="11.5" fill={quiet}>
          for 7 B params, 1 T tokens
        </text>
      </g>

      {/* Arrows from left box to the 4 strategies */}
      <g fill="none" stroke={edge} strokeWidth="1.35">
        {strategies.map((s) => {
          const cy = s.y + s.h / 2;
          return (
            <path
              key={`in-${s.tag}`}
              d={`M${leftBox.x + leftBox.w} ${leftBox.y + leftBox.h / 2}H228V${cy}H${midX - 2}`}
              markerEnd="url(#c531-arrow)"
            />
          );
        })}
      </g>

      {/* Middle column: 4 strategy cards */}
      {strategies.map((s) => (
        <g key={s.tag}>
          <rect
            x={midX}
            y={s.y}
            width={midW}
            height={s.h}
            rx="8"
            fill={bg}
            stroke={edge}
            strokeWidth="1.25"
          />
          {/* Tag pill */}
          <rect
            x={midX + midW - 64}
            y={s.y + 8}
            width="56"
            height="19"
            rx="4"
            fill={surface}
            stroke={border}
            strokeWidth="1"
          />
          <text
            x={midX + midW - 36}
            y={s.y + 21}
            textAnchor="middle"
            fontSize="11.5"
            fontFamily={mono}
            fill={quiet}
          >
            {s.tag}
          </text>
          <text x={midX + 12} y={s.y + 23} fontSize="12" fontWeight="700" fill={ink}>
            {s.title}
          </text>
          {s.lines.map((ln, idx) => (
            <text
              key={ln}
              x={midX + 12}
              y={s.y + 44 + idx * 17}
              fontSize="11.5"
              fill={quiet}
            >
              {ln}
            </text>
          ))}
          {s.note && (
            <text
              x={midX + 12}
              y={s.y + s.h - 11}
              fontSize="11.5"
              fontFamily={mono}
              fill={ink}
            >
              {s.note}
            </text>
          )}
        </g>
      ))}

      {/* Right vertical band: the wires */}
      <g>
        <rect
          x={wireBand.x}
          y={wireBand.y}
          width={wireBand.w}
          height={wireBand.h}
          rx="8"
          fill={surface}
          stroke={edge}
          strokeWidth="1.25"
        />
        <text x={wireBand.x + 10} y={wireBand.y + 21} fontSize="12.5" fontWeight="700" fill={ink}>
          The wires
        </text>
        <text
          x={wireBand.x + wireBand.w - 10}
          y={wireBand.y + 21}
          textAnchor="end"
          fontSize="11.5"
          fontFamily={mono}
          fill={quiet}
        >
          part 6
        </text>
        <text x={wireBand.x + 10} y={wireBand.y + 39} fontSize="11.5" fill={quiet}>
          closest → farthest
        </text>

        {/* Row 1: NVLink */}
        <rect
          x={wireBand.x + 8}
          y="98"
          width={wireBand.w - 16}
          height="60"
          rx="6"
          fill={bg}
          stroke={weights}
          strokeWidth="1.6"
        />
        <text x={wireBand.x + wireBand.w / 2} y="122" textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
          NVLink
        </text>
        <text x={wireBand.x + wireBand.w / 2} y="142" textAnchor="middle" fontSize="11.5" fill={quiet}>
          (inside a server)
        </text>

        {/* Row 2: PCIe */}
        <rect
          x={wireBand.x + 8}
          y="170"
          width={wireBand.w - 16}
          height="42"
          rx="6"
          fill={bg}
          stroke={grads}
          strokeWidth="1.2"
        />
        <text x={wireBand.x + wireBand.w / 2} y="195" textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
          PCIe
        </text>

        {/* Row 3: InfiniBand / Ethernet */}
        <rect
          x={wireBand.x + 8}
          y="224"
          width={wireBand.w - 16}
          height="84"
          rx="6"
          fill={bg}
          stroke={opt}
          strokeWidth="1.4"
        />
        <text x={wireBand.x + wireBand.w / 2} y="248" textAnchor="middle" fontSize="12" fontWeight="700" fill={ink}>
          InfiniBand /
        </text>
        <text x={wireBand.x + wireBand.w / 2} y="266" textAnchor="middle" fontSize="12" fontWeight="700" fill={ink}>
          Ethernet
        </text>
        <text x={wireBand.x + wireBand.w / 2} y="290" textAnchor="middle" fontSize="11.5" fill={quiet}>
          (between servers)
        </text>

        {/* Honesty note */}
        <text x={wireBand.x + wireBand.w / 2} y="334" textAnchor="middle" fontSize="11.5" fontStyle="italic" fill={quiet}>
          published,
        </text>
        <text x={wireBand.x + wireBand.w / 2} y="352" textAnchor="middle" fontSize="11.5" fontStyle="italic" fill={quiet}>
          not run here
        </text>
      </g>

      {/* Thin communication arrows from strategies to wires */}
      <g fill="none" stroke={comm} strokeWidth="1.2">
        {/* Tensor -> NVLink (dashed collective, distinct gutter lane x=590) */}
        <path
          d={`M${midX + midW} ${strategies[2].y + strategies[2].h / 2}H590V${nvlinkY}H${wireBand.x + 6}`}
          strokeDasharray="4 3"
          markerEnd="url(#c531-comm)"
        />
        {/* Data (DDP) & ZeRO -> InfiniBand (gutter lane x=578) */}
        <path
          d={`M${midX + midW} ${strategies[0].y + strategies[0].h / 2}H578V${ibY - 8}H${wireBand.x + 6}`}
          strokeDasharray="4 3"
          markerEnd="url(#c531-comm)"
        />
        <path
          d={`M${midX + midW} ${strategies[1].y + strategies[1].h / 2}H578`}
          strokeDasharray="4 3"
        />
        {/* Pipeline -> InfiniBand (solid point-to-point, gutter lane x=590) */}
        <path
          d={`M${midX + midW} ${strategies[3].y + strategies[3].h / 2}H590V${ibY + 8}H${wireBand.x + 6}`}
          markerEnd="url(#c531-comm)"
        />
      </g>

      {/* Bottom strip */}
      <g>
        <rect
          x="20"
          y="386"
          width="720"
          height="44"
          rx="8"
          fill={surface}
          stroke={weights}
          strokeWidth="1.4"
        />
        <text x="380" y="413" textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
          In production: 3D parallelism = tensor × pipeline × data; checkpoint and restart
        </text>
      </g>
    </svg>
  );
}
