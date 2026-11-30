// Shared drawing helpers for the Ch 4.1 / Lab 4.1 diagrams: colour tokens (var(--cds-*) only), number
// formatting and the four marker shapes. No measured number lives here; they come from *.props.json.
export const C = {
  edge: 'var(--cds-chart-axis)',
  grid: 'var(--cds-chart-grid)',
  accent: 'var(--cds-chart-categorical-1)',
  cat2: 'var(--cds-chart-categorical-2)',
  cat3: 'var(--cds-chart-categorical-3)',
  cat4: 'var(--cds-chart-categorical-4)',
  muted: 'var(--cds-chart-muted)',
  ink: 'var(--cds-text-primary)',
  quiet: 'var(--cds-text-secondary)',
  faint: 'var(--cds-text-tertiary)',
  bg: 'var(--cds-bg-primary)',
  surface: 'var(--cds-bg-secondary)',
  tint: 'var(--cds-chart-reference-tint)',
  border: 'var(--cds-border)',
};

export const mono = 'ui-monospace, Menlo, Consolas, monospace';

// 12737.5 -> "12,737.5" with d decimals.
export function grp(x, d = 0) {
  const [i, f] = Number(x).toFixed(d).split('.');
  const g = i.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  return f ? `${g}.${f}` : g;
}

// log10 scale from [min, max] to [a, b] pixels.
export const logScale = (min, max, a, b) => (v) =>
  a + ((Math.log10(v) - Math.log10(min)) / (Math.log10(max) - Math.log10(min))) * (b - a);

export function Marker({ shape, filled = true, cx, cy, r = 4.2, stroke, sw = 1.5 }) {
  const fill = filled ? stroke : C.bg;
  if (shape === 'circle') return <circle cx={cx} cy={cy} r={r} fill={fill} stroke={stroke} strokeWidth={sw} />;
  if (shape === 'square') {
    return <rect x={cx - r * 0.9} y={cy - r * 0.9} width={r * 1.8} height={r * 1.8} fill={fill} stroke={stroke} strokeWidth={sw} />;
  }
  if (shape === 'triangle') {
    const pts = `${cx},${cy - r * 1.15} ${cx - r * 1.05},${cy + r * 0.85} ${cx + r * 1.05},${cy + r * 0.85}`;
    return <polygon points={pts} fill={fill} stroke={stroke} strokeWidth={sw} />;
  }
  const pts = `${cx},${cy - r * 1.2} ${cx + r * 1.2},${cy} ${cx},${cy + r * 1.2} ${cx - r * 1.2},${cy}`;
  return <polygon points={pts} fill={fill} stroke={stroke} strokeWidth={sw} />;
}

// A rounded label box (pill) with centred text; style 'solid' | 'outline' | 'dashed'.
export function Pill({ x, y, w, h = 20, text, style = 'outline', size = 11.5 }) {
  const dark = style === 'solid';
  return (
    <g>
      <rect
        x={x}
        y={y}
        width={w}
        height={h}
        rx={h / 2}
        fill={dark ? C.accent : C.bg}
        stroke={dark ? C.accent : C.edge}
        strokeWidth="1.2"
        strokeDasharray={style === 'dashed' ? '3 2.5' : undefined}
      />
      <text x={x + w / 2} y={y + h / 2 + 4} textAnchor="middle" fontSize={size} fontWeight="600" fill={dark ? C.bg : C.ink}>
        {text}
      </text>
    </g>
  );
}
