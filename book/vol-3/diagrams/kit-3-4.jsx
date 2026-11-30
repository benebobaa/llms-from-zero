// Shared drawing helpers for the Ch 3.4 / Lab 3.4 diagrams: colour tokens (var(--cds-*) only), a greedy text
// wrapper, a halo style, marker shapes and arrow heads. No measured number lives here; they come from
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

// A text with a white halo so it stays readable over lines.
export const halo = { stroke: 'var(--cds-bg-primary)', strokeWidth: 3.5, paintOrder: 'stroke' };

// Greedy word wrap by character count (a sans-serif character is about 0.52 of the font size wide).
export function wrap(text, maxChars) {
  const words = String(text).split(' ');
  const lines = [];
  let cur = '';
  for (const w of words) {
    if (cur && (cur + ' ' + w).length > maxChars) {
      lines.push(cur);
      cur = w;
    } else {
      cur = cur ? cur + ' ' + w : w;
    }
  }
  if (cur) lines.push(cur);
  return lines;
}

// Lines of text, one <text> per line, starting at (x, y), line height lh.
export function Lines({ x, y, lines, lh = 15, size = 12, fill = C.ink, anchor = 'start', weight, style, family }) {
  return (
    <g>
      {lines.map((t, i) => (
        <text
          key={i}
          x={x}
          y={Number(y) + i * Number(lh)}
          textAnchor={anchor}
          fontSize={size}
          fill={fill}
          fontWeight={weight}
          fontStyle={style}
          fontFamily={family}
        >
          {t}
        </text>
      ))}
    </g>
  );
}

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

// <defs> with one arrow head per tone; ids carry a prefix so two diagrams on a page never clash.
export function ArrowDefs({ id }) {
  const mk = (suffix, fill) => (
    <marker
      id={`${id}-${suffix}`}
      viewBox="0 0 10 10"
      refX="8.5"
      refY="5"
      markerWidth="6.5"
      markerHeight="6.5"
      orient="auto-start-reverse"
    >
      <path d="M0 0L10 5L0 10z" fill={fill} />
    </marker>
  );
  return (
    <defs>
      {mk('grey', C.edge)}
      {mk('dark', C.accent)}
    </defs>
  );
}

// A rounded box with a bold title and wrapped lines.
export function Box({ x, y, w, h, fill = C.bg, stroke = C.edge, sw = 1.3, dash, rx = 8 }) {
  return <rect x={x} y={y} width={w} height={h} rx={rx} fill={fill} stroke={stroke} strokeWidth={sw} strokeDasharray={dash} />;
}
