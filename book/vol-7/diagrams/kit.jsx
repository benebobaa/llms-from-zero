// Shared drawing helpers for the Vol 7 diagrams (same helpers as Vol 6's kit, plus pct1, signed4, Card): colour tokens (var(--cds-*) only), number
// formatting, scales, marker shapes and an arrow head. No measured number lives here; they come from
// *.props.json (data/make-props.py).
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

// log10 and linear scales from [min, max] to [a, b] pixels.
export const logScale = (min, max, a, b) => (v) =>
  a + ((Math.log10(v) - Math.log10(min)) / (Math.log10(max) - Math.log10(min))) * (b - a);
export const linScale = (min, max, a, b) => (v) => a + ((v - min) / (max - min)) * (b - a);

// A text with a white halo so it stays readable over lines.
export const halo = { stroke: 'var(--cds-bg-primary)', strokeWidth: 3.5, paintOrder: 'stroke' };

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

// <defs> with one arrow head per tone. Use markerEnd="url(#arrow)" or "url(#arrow-dark)".
export function ArrowDefs() {
  return (
    <defs>
      <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M0 0L10 5L0 10z" fill={C.edge} />
      </marker>
      <marker id="arrow-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M0 0L10 5L0 10z" fill={C.accent} />
      </marker>
    </defs>
  );
}

// 117440512 -> "112 MiB", 3087428608 -> "2.88 GiB".
export function binBytes(n) {
  if (n >= 1073741824) return `${(n / 1073741824).toFixed(2)} GiB`;
  return `${grp(n / 1048576, n % 1048576 === 0 ? 0 : 1)} MiB`;
}

// A diagonal hatch <pattern> (black lines on white) for "idle" or "does not fit" areas. The id must be unique on the page.
export function HatchDef({ id, size = 6, width = 1.5 }) {
  return (
    <pattern id={id} patternUnits="userSpaceOnUse" width={size} height={size} patternTransform="rotate(45)">
      <rect width={size} height={size} fill={C.bg} />
      <line x1="0" y1="0" x2="0" y2={size} stroke={C.edge} strokeWidth={width} />
    </pattern>
  );
}

// A small box with a bold title and lines of text (each line already short enough for the width).
export function TextBox({ x, y, w, h, title, lines = [], fill = C.bg, stroke = C.edge, sw = 1.3, dash, titleSize = 13.5, size = 12, rx = 8, align = 'start' }) {
  const ax = align === 'middle' ? x + w / 2 : x + 12;
  return (
    <g>
      <rect x={x} y={y} width={w} height={h} rx={rx} fill={fill} stroke={stroke} strokeWidth={sw} strokeDasharray={dash} />
      {title && (
        <text x={ax} y={y + 20} textAnchor={align} fontSize={titleSize} fontWeight="700" fill={C.ink}>
          {title}
        </text>
      )}
      {lines.map((t, i) => (
        <text key={i} x={ax} y={y + (title ? 40 : 20) + i * 15.5} textAnchor={align} fontSize={size} fill={C.ink}>
          {t}
        </text>
      ))}
    </g>
  );
}

// 0.9429 -> "94.3" (rounds half up, with a tiny epsilon so 0.0215 gives 2.2).
export const pct1 = (v) => (Math.round(v * 1000 + 1e-6) / 10).toFixed(1);
// 0.0212 -> "+0.0212", -0.01 -> "-0.0100" (ASCII hyphen, as the chapter).
export const signed4 = (v) => `${v >= 0 ? '+' : '-'}${Math.abs(v).toFixed(4)}`;

// A rectangle with centred lines of text (first line bold when title is true).
export function Card({ x: x0, y: y0_, w: w0, h: h0, lines = [], title = false, fill = C.bg, stroke = C.edge, sw = 1.3, dash, size = 12, rx = 8, color = C.ink }) {
  const [x, y, w, h] = [Number(x0), Number(y0_), Number(w0), Number(h0)];
  const lh = 15;
  const y0 = y + h / 2 - ((lines.length - 1) * lh) / 2 + 4;
  return (
    <g>
      <rect x={x} y={y} width={w} height={h} rx={rx} fill={fill} stroke={stroke} strokeWidth={sw} strokeDasharray={dash} />
      {lines.map((t, i) => (
        <text key={i} x={x + w / 2} y={y0 + i * lh} textAnchor="middle" fontSize={size} fontWeight={title && i === 0 ? 700 : 400} fill={color}>
          {t}
        </text>
      ))}
    </g>
  );
}
