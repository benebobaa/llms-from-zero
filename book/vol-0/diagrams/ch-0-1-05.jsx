export default function Ch0105MatmulSpeed({ sizes = [], series = [] }) {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const cat3 = 'var(--cds-chart-categorical-3)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const pad = { top: 52, right: 178, bottom: 76, left: 74 };
  const plotW = 760 - pad.left - pad.right;
  const plotH = 420 - pad.top - pad.bottom;

  const xMin = Math.log2(128);
  const xMax = Math.log2(4096);
  const yMin = Math.log10(10);
  const yMax = Math.log10(40000);

  const toX = (n) => pad.left + ((Math.log2(n) - xMin) / (xMax - xMin)) * plotW;
  const toY = (g) => pad.top + ((yMax - Math.log10(g)) / (yMax - yMin)) * plotH;

  const yTicks = [
    { v: 10, label: '10' },
    { v: 100, label: '100' },
    { v: 1000, label: '1,000' },
    { v: 10000, label: '10,000' },
    { v: 40000, label: '40,000' },
  ];

  // Visual style per series: distinct tone + dash pattern + marker shape (black & white)
  const styles = {
    'rtx3060-cuda-fp16': { stroke: accent, width: 2.3, dash: undefined, shape: 'circle', filled: true, bold: true },
    'rtx3060-cuda-fp32': { stroke: accent, width: 1.9, dash: '7 3.5', shape: 'circle', filled: false, bold: false },
    'm1-mps-fp16':       { stroke: cat2,   width: 2.0, dash: undefined, shape: 'square', filled: true, bold: false },
    'm1-mps-fp32':       { stroke: cat2,   width: 1.8, dash: '5 3', shape: 'square', filled: false, bold: false },
    'm1-cpu-fp32':       { stroke: cat3,   width: 1.8, dash: undefined, shape: 'triangle', filled: true, bold: false },
    'rtx3060-cpu-fp32':  { stroke: cat3,   width: 1.8, dash: '2.5 3', shape: 'diamond', filled: false, bold: false },
  };

  // Place direct right-end labels without vertical overlap
  const rawLabels = series
    .filter((s) => s.points && s.points.length > 0)
    .map((s) => {
      const last = s.points[s.points.length - 1];
      return {
        id: s.id,
        label: s.label,
        yActual: toY(last.gflops),
        yLabel: toY(last.gflops),
      };
    })
    .sort((a, b) => a.yActual - b.yActual);

  const minGap = 17;
  for (let pass = 0; pass < 6; pass += 1) {
    for (let i = 1; i < rawLabels.length; i += 1) {
      const prev = rawLabels[i - 1];
      const cur = rawLabels[i];
      const diff = cur.yLabel - prev.yLabel;
      if (diff < minGap) {
        const shift = (minGap - diff) / 2;
        prev.yLabel -= shift;
        cur.yLabel += shift;
      }
    }
  }
  const labelPos = new Map(rawLabels.map((l) => [l.id, l]));

  const renderMarker = (shape, filled, stroke, cx, cy, key) => {
    const fill = filled ? stroke : bg;
    if (shape === 'circle') {
      return <circle key={key} cx={cx} cy={cy} r="3.6" fill={fill} stroke={stroke} strokeWidth="1.5" />;
    }
    if (shape === 'square') {
      return (
        <rect
          key={key}
          x={cx - 3.2}
          y={cy - 3.2}
          width="6.4"
          height="6.4"
          fill={fill}
          stroke={stroke}
          strokeWidth="1.5"
        />
      );
    }
    if (shape === 'triangle') {
      const pts = `${cx},${cy - 4.2} ${cx - 3.8},${cy + 3.2} ${cx + 3.8},${cy + 3.2}`;
      return <polygon key={key} points={pts} fill={fill} stroke={stroke} strokeWidth="1.4" />;
    }
    const pts = `${cx},${cy - 4.2} ${cx + 4.2},${cy} ${cx},${cy + 4.2} ${cx - 4.2},${cy}`;
    return <polygon key={key} points={pts} fill={fill} stroke={stroke} strokeWidth="1.4" />;
  };

  const xTicks = sizes.length ? sizes : [128, 256, 512, 1024, 2048, 4096];

  return (
    <svg
      viewBox="0 0 760 420"
      role="img"
      aria-label="Measured matrix multiply speed in GFLOP per second versus matrix size n on Apple M1 CPU, Apple M1 GPU, VM CPU, and RTX 3060 GPU"
      fontSize="13"
    >
      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        Matrix multiply speed, measured
      </text>

      {/* Grid lines */}
      {yTicks.map((t) => (
        <line
          key={`yg-${t.v}`}
          x1={pad.left}
          y1={toY(t.v)}
          x2={pad.left + plotW}
          y2={toY(t.v)}
          stroke={grid}
          strokeWidth="1"
        />
      ))}
      {xTicks.map((n) => (
        <line
          key={`xg-${n}`}
          x1={toX(n)}
          y1={pad.top}
          x2={toX(n)}
          y2={pad.top + plotH}
          stroke={grid}
          strokeWidth="1"
        />
      ))}

      {/* Plot axes frame */}
      <rect
        x={pad.left}
        y={pad.top}
        width={plotW}
        height={plotH}
        fill="none"
        stroke={edge}
        strokeWidth="1.15"
      />

      {/* Y tick labels */}
      {yTicks.map((t) => (
        <text
          key={`yt-${t.v}`}
          x={pad.left - 10}
          y={toY(t.v) + 4}
          textAnchor="end"
          fontSize="11.5"
          fontFamily={mono}
          fill={quiet}
        >
          {t.label}
        </text>
      ))}

      {/* X tick labels */}
      {xTicks.map((n) => (
        <text
          key={`xt-${n}`}
          x={toX(n)}
          y={pad.top + plotH + 18}
          textAnchor="middle"
          fontSize="11.5"
          fontFamily={mono}
          fill={quiet}
        >
          {n}
        </text>
      ))}

      {/* Axis titles */}
      <text
        x={pad.left + plotW / 2}
        y={pad.top + plotH + 42}
        textAnchor="middle"
        fontSize="12.5"
        fontWeight="600"
        fill={ink}
      >
        matrix size n (n × n multiply)
      </text>
      <text
        x="18"
        y={pad.top + plotH / 2}
        textAnchor="middle"
        fontSize="12.5"
        fontWeight="600"
        fill={ink}
        transform={`rotate(-90 18 ${pad.top + plotH / 2})`}
      >
        GFLOP/s (log scale)
      </text>

      {/* Series lines, markers, and direct end labels */}
      {series.map((s) => {
        const st = styles[s.id] || {
          stroke: accent,
          width: 1.8,
          dash: undefined,
          shape: 'circle',
          filled: true,
          bold: false,
        };
        const d = s.points
          .map((p, i) => `${i === 0 ? 'M' : 'L'}${toX(p.n).toFixed(1)} ${toY(p.gflops).toFixed(1)}`)
          .join(' ');
        const lbl = labelPos.get(s.id);
        const endX = pad.left + plotW;

        return (
          <g key={s.id}>
            <path
              d={d}
              fill="none"
              stroke={st.stroke}
              strokeWidth={st.width}
              strokeDasharray={st.dash}
            />
            {s.points.map((p) =>
              renderMarker(st.shape, st.filled, st.stroke, toX(p.n), toY(p.gflops), `${s.id}-${p.n}`),
            )}
            {lbl && (
              <g>
                <line
                  x1={endX + 4}
                  y1={lbl.yActual}
                  x2={endX + 12}
                  y2={lbl.yLabel}
                  stroke={edge}
                  strokeWidth="1"
                />
                <text
                  x={endX + 16}
                  y={lbl.yLabel + 4}
                  fontSize="11.5"
                  fontWeight={st.bold ? '600' : '500'}
                  fill={st.bold ? ink : quiet}
                >
                  {lbl.label}
                </text>
              </g>
            )}
          </g>
        );
      })}

      {/* Note underneath */}
      <text x="20" y="408" fontSize="11.5" fill={quiet}>
        median of 5 runs after a warm-up; Lab 0.1
      </text>
    </svg>
  );
}
