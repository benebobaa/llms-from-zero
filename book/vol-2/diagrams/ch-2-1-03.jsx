export default function Ch2103BpeToyCorpus() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const faint = 'var(--cds-text-tertiary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const toneA = 'var(--cds-chart-reference-tint)';
  const toneB = 'var(--cds-chart-categorical-8)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const words = [
    { label: 'low', count: 5 },
    { label: 'lower', count: 2 },
    { label: 'newest', count: 6 },
    { label: 'widest', count: 3 },
  ];

  // Token lists per word and step: "|" separates tokens, a leading "*" marks the token the merge just made.
  const steps = [
    { head: ['bytes', 'start', ''], id: '', cells: ['l|o|w', 'l|o|w|e|r', 'n|e|w|e|s|t', 'w|i|d|e|s|t'] },
    { head: ['e + s', '→ es', 'count 9'], id: 'ID 256', cells: ['l|o|w', 'l|o|w|e|r', 'n|e|w|*es|t', 'w|i|d|*es|t'] },
    { head: ['es + t', '→ est', 'count 9'], id: 'ID 257', cells: ['l|o|w', 'l|o|w|e|r', 'n|e|w|*est', 'w|i|d|*est'] },
    { head: ['l + o', '→ lo', 'count 7'], id: 'ID 258', cells: ['*lo|w', '*lo|w|e|r', 'n|e|w|est', 'w|i|d|est'] },
    { head: ['lo + w', '→ low', 'count 7'], id: 'ID 259', cells: ['*low', '*low|e|r', 'n|e|w|est', 'w|i|d|est'] },
    { head: ['e + w', '→ ew', 'count 6'], id: 'ID 260', cells: ['low', 'low|e|r', 'n|*ew|est', 'w|i|d|est'] },
    { head: ['n + ew', '→ new', 'count 6'], id: 'ID 261', cells: ['low', 'low|e|r', '*new|est', 'w|i|d|est'] },
    { head: ['new + est', '→ newest', 'count 6'], id: 'ID 262', cells: ['low', 'low|e|r', '*newest', 'w|i|d|est'] },
    { head: ['d + est', '→ dest', 'count 3'], id: 'ID 263', cells: ['low', 'low|e|r', 'newest', 'w|i|*dest'] },
  ];

  const labelX = 20;
  const colX0 = 100;
  const colW = (740 - colX0) / steps.length;
  const headY = 46;
  const headH = 76;
  const rowH = 32;
  const rowsY = headY + headH;
  const tableBottom = rowsY + rowH * words.length;

  const cw = 6.9; // approx. width of one monospace character at 11.5 px
  const gap = 3;
  const tokenWidth = (t) => t.length * cw;

  // One cell: tokens side by side, the new token as a filled box.
  const Cell = ({ spec, cx, cy }) => {
    const toks = spec.split('|').map((s) => ({ hot: s.startsWith('*'), text: s.replace('*', '') }));
    const total = toks.reduce((n, t) => n + tokenWidth(t.text) + (t.hot ? 6 : 0), 0) + gap * (toks.length - 1);
    let x = cx - total / 2;
    return (
      <g fontFamily={mono} fontSize="11.5">
        {toks.map((t, i) => {
          const w = tokenWidth(t.text) + (t.hot ? 6 : 0);
          const el = (
            <g key={i}>
              {t.hot && <rect x={x} y={cy - 10} width={w} height="20" rx="3" fill={accent} />}
              {!t.hot && (
                <line x1={x} y1={cy + 9} x2={x + w} y2={cy + 9} stroke={edge} strokeWidth="1.4" />
              )}
              <text
                x={x + w / 2}
                y={cy + 4}
                textAnchor="middle"
                fontWeight={t.hot ? 700 : 400}
                fill={t.hot ? bg : ink}
              >
                {t.text}
              </text>
            </g>
          );
          x += w + gap;
          return el;
        })}
      </g>
    );
  };

  const examples = [
    { x: 20, word: 'lowest', toks: ['low', 'est'], ids: '259, 257', note: 'merges 1 to 4 apply' },
    { x: 264, word: 'newer', toks: ['new', 'e', 'r'], ids: '261, 101, 114', note: 'merges 5 and 6 apply' },
    { x: 508, word: 'wider', toks: ['w', 'i', 'd', 'e', 'r'], ids: '119, 105, 100, 101, 114', note: 'no merge applies' },
  ];
  const exY = tableBottom + 40;

  return (
    <svg
      viewBox="0 0 760 428"
      role="img"
      aria-label="Byte-pair encoding on the toy corpus low times 5, lower times 2, newest times 6, widest times 3. Eight merges in order: e plus s gives es (count 9), es plus t gives est (9), l plus o gives lo (7), lo plus w gives low (7), e plus w gives ew (6), n plus ew gives new (6), new plus est gives newest (6), d plus est gives dest (3). Encoding examples: lowest is low and est with IDs 259 and 257, newer is new, e, r with IDs 261, 101, 114, wider stays five bytes with IDs 119, 105, 100, 101, 114"
      fontSize="13"
    >
      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        Byte-pair encoding on a toy corpus: one merge per column
      </text>

      {/* Header band */}
      <rect x={labelX} y={headY} width={740 - labelX} height={headH} rx="6" fill={surface} />
      <text x={labelX + 6} y={headY + 28} fontSize="11.5" fill={quiet}>
        word
      </text>
      <text x={labelX + 6} y={headY + 44} fontSize="11.5" fill={quiet}>
        × count
      </text>
      {steps.map((s, i) => {
        const cx = colX0 + colW * i + colW / 2;
        return (
          <g key={i}>
            <text x={cx} y={headY + 18} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
              {s.head[0]}
            </text>
            <text x={cx} y={headY + 34} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
              {s.head[1]}
            </text>
            {s.head[2] && (
              <text x={cx} y={headY + 50} textAnchor="middle" fontSize="11.5" fill={quiet}>
                {s.head[2]}
              </text>
            )}
            {s.id && (
              <text x={cx} y={headY + 67} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={faint}>
                {s.id}
              </text>
            )}
          </g>
        );
      })}

      {/* Grid */}
      <g stroke={grid} strokeWidth="1">
        {words.map((w, r) => (
          <line key={w.label} x1={labelX} y1={rowsY + rowH * (r + 1)} x2="740" y2={rowsY + rowH * (r + 1)} />
        ))}
        {steps.map((s, i) => (
          <line key={i} x1={colX0 + colW * i} y1={headY} x2={colX0 + colW * i} y2={tableBottom} />
        ))}
      </g>

      {/* Row labels and cells */}
      {words.map((w, r) => {
        const cy = rowsY + rowH * r + rowH / 2;
        return (
          <g key={w.label}>
            <text x={labelX + 6} y={cy + 4} fontSize="12.5" fontFamily={mono} fill={ink}>
              {w.label} ×{w.count}
            </text>
            {steps.map((s, i) => (
              <Cell key={i} spec={s.cells[r]} cx={colX0 + colW * i + colW / 2} cy={cy} />
            ))}
          </g>
        );
      })}
      <rect x={labelX} y={headY} width={740 - labelX} height={tableBottom - headY} rx="6" fill="none" stroke={edge} strokeWidth="1.1" />

      {/* Encode examples */}
      <text x="20" y={exY - 12} fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={ink}>
        ENCODE NEW WORDS: APPLY THE MERGES IN ORDER
      </text>
      {examples.map((e) => {
        let x = e.x + 14;
        return (
          <g key={e.word}>
            <rect x={e.x} y={exY} width="232" height="100" rx="8" fill={bg} stroke={edge} strokeWidth="1.25" />
            <text x={e.x + 14} y={exY + 22} fontSize="13" fontFamily={mono} fontWeight="700" fill={ink}>
              {e.word}
            </text>
            <text x={e.x + 14 + (e.word.length + 1) * 7.8} y={exY + 22} fontSize="13" fill={quiet}>
              →
            </text>
            <g fontFamily={mono} fontSize="12.5">
              {e.toks.map((t, i) => {
                const w = t.length * 7.5 + 12;
                const left = x;
                x += w + 4;
                return (
                  <g key={i}>
                    <rect
                      x={left}
                      y={exY + 32}
                      width={w}
                      height="22"
                      rx="4"
                      fill={i % 2 === 0 ? toneA : toneB}
                      stroke={edge}
                      strokeWidth="1.1"
                    />
                    <text x={left + w / 2} y={exY + 47} textAnchor="middle" fill={ink}>
                      {t}
                    </text>
                  </g>
                );
              })}
            </g>
            <text x={e.x + 14} y={exY + 70} fontSize="11.5" fontFamily={mono} fill={ink}>
              IDs {e.ids}
            </text>
            <text x={e.x + 14} y={exY + 90} fontSize="11.5" fill={quiet}>
              {e.note}
            </text>
          </g>
        );
      })}

      <text x="20" y="416" fontSize="12" fill={quiet}>
        ties are broken by the smaller byte values: e (101) before s (115)
      </text>
    </svg>
  );
}
