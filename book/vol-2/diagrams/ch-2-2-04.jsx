export default function Ch2204TinyModelShapes() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const bx = 232;
  const bw = 290;
  const bh = 44;
  const y0 = 64;
  const pitch = 68;
  const steps = [
    { a: 'token ids', shape: '[B, k] = [512, 3]' },
    { a: 'embedding rows', shape: '[B, k, d] = [512, 3, 32]', note: 'E is [8343, 32]', hot: true },
    { a: 'flatten', shape: '[B, k·d] = [512, 96]' },
    { a: 'Linear + tanh', shape: '[B, H] = [512, 128]' },
    { a: 'Linear (logits)', shape: '[B, V] = [512, 8343]' },
    { a: 'cross-entropy against the true next token', shape: '[B]', loss: true },
  ];
  const yTop = (i) => y0 + i * pitch;
  const yMid = (i) => yTop(i) + bh / 2;

  // illustration column (left)
  const chips = [' Once', ' upon', ' a'];
  const chipW = 56;
  const chipGap = 8;
  const chipX = (j) => 20 + j * (chipW + chipGap);
  const chipY = 66;
  const segY = 140;
  const catY = 214;
  const rowCells = 6;

  return (
    <svg
      viewBox="0 0 760 522"
      role="img"
      aria-label="The tiny model with tensor shapes: token ids with shape B by k equal 512 by 3, embedding rows B by k by d equal 512 by 3 by 32 from the table E of shape 8343 by 32, flatten to B by k times d equal 512 by 96, Linear plus tanh to B by H equal 512 by 128, Linear logits to B by V equal 512 by 8343, cross-entropy against the true next token B. A small example shows three tokens, Once, upon, a, each reading a row of the table and the rows concatenated into one wide vector. A dashed arrow from the loss back to the embedding rows says the gradient reaches only the rows that were read. Parameter counts: table 266,976, first Linear 12,416, output Linear 1,076,247, total 1,355,639."
      fontSize="13"
    >
      <defs>
        <marker id="tiny-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
        <marker id="tiny-arrow-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        The tiny model, with the shape of the tensor at every step
      </text>

      {/* Forward arrows */}
      <g fill="none" stroke={edge} strokeWidth="1.35">
        {steps.slice(0, -1).map((s, i) => (
          <path key={`f-${i}`} d={`M${bx + bw / 2} ${yTop(i) + bh}V${yTop(i + 1) - 1}`} markerEnd="url(#tiny-arrow)" />
        ))}
      </g>

      {/* Step boxes */}
      {steps.map((s, i) => (
        <g key={s.a}>
          <rect
            x={bx}
            y={yTop(i)}
            width={bw}
            height={bh}
            rx="8"
            fill={s.hot ? accent : s.loss ? bg : surface}
            fillOpacity={s.hot ? 0.09 : 1}
            stroke={s.hot || s.loss ? accent : edge}
            strokeWidth={s.hot || s.loss ? 1.9 : 1.25}
          />
          <text x={bx + 14} y={s.note ? yMid(i) - 3 : yMid(i) + 5} fontSize="12.5" fontWeight="600" fill={ink}>
            {s.a}
          </text>
          {s.note && (
            <text x={bx + 14} y={yMid(i) + 14} fontSize="11.5" fontFamily={mono} fill={quiet}>
              {s.note}
            </text>
          )}
          <text x={bx + bw + 10} y={s.loss ? yMid(i) - 2 : yMid(i) - 2} fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
            {s.shape}
          </text>
        </g>
      ))}

      {/* Backward dashed arrow: loss to embedding rows */}
      <path
        d={`M${bx + bw} ${yTop(5) + 38}H722V${yTop(1) + 36}H${bx + bw + 1}`}
        fill="none"
        stroke={accent}
        strokeWidth="1.5"
        strokeDasharray="6 4"
        markerEnd="url(#tiny-arrow-dark)"
      />
      <text
        x="745"
        y={(yTop(5) + 38 + yTop(1) + 36) / 2}
        textAnchor="middle"
        fontSize="11.5"
        fill={ink}
        transform={`rotate(-90 745 ${(yTop(5) + 38 + yTop(1) + 36) / 2})`}
      >
        gradient reaches only the rows that were read
      </text>

      {/* Illustration column */}
      <text x="20" y="54" fontSize="11.5" fontStyle="italic" fill={quiet}>
        illustration: k = 3 tokens
      </text>
      {chips.map((t, j) => (
        <g key={`chip-${t}`}>
          <rect x={chipX(j)} y={chipY} width={chipW} height="26" rx="5" fill={bg} stroke={edge} strokeWidth="1.15" />
          <text x={chipX(j) + chipW / 2} y={chipY + 17} textAnchor="middle" fontSize="12" fontFamily={mono} fill={ink}>
            {`"${t}"`}
          </text>
          <path d={`M${chipX(j) + chipW / 2} ${chipY + 27}V${segY - 1}`} stroke={edge} strokeWidth="1.2" fill="none" markerEnd="url(#tiny-arrow)" />
          {/* the row read from the table */}
          <g>
            <rect x={chipX(j)} y={segY} width={chipW} height="22" fill={accent} fillOpacity="0.07" stroke={accent} strokeWidth="1.5" />
            {Array.from({ length: rowCells - 1 }, (_, c) => (
              <line key={`rc-${j}-${c}`} x1={chipX(j) + ((c + 1) * chipW) / rowCells} y1={segY} x2={chipX(j) + ((c + 1) * chipW) / rowCells} y2={segY + 22} stroke={grid} strokeWidth="1" />
            ))}
          </g>
          <path d={`M${chipX(j) + chipW / 2} ${segY + 23}V${catY - 1}`} stroke={edge} strokeWidth="1.2" fill="none" markerEnd="url(#tiny-arrow)" />
        </g>
      ))}
      <text x="20" y={segY + 44} fontSize="11.5" fill={quiet} stroke={bg} strokeWidth="5" paintOrder="stroke">
        one row of E each
      </text>
      <g>
        <rect x="20" y={catY} width={3 * chipW + 2 * chipGap} height="22" fill={accent} fillOpacity="0.07" stroke={accent} strokeWidth="1.5" />
        {[1, 2].map((j) => (
          <line key={`cat-${j}`} x1={20 + j * (chipW + chipGap) - chipGap / 2} y1={catY} x2={20 + j * (chipW + chipGap) - chipGap / 2} y2={catY + 22} stroke={accent} strokeWidth="1.5" />
        ))}
      </g>
      <text x="20" y={catY + 40} fontSize="11.5" fill={quiet}>
        one wide vector, 3 × 32 = 96
      </text>
      <path d={`M${3 * chipW + 2 * chipGap + 22} ${segY + 11}H${bx - 2}`} stroke={edge} strokeWidth="1" strokeDasharray="2 3" fill="none" />
      <path d={`M${3 * chipW + 2 * chipGap + 22} ${catY + 11}H${bx - 2}`} stroke={edge} strokeWidth="1" strokeDasharray="2 3" fill="none" />

      {/* Parameter strip */}
      <rect x="20" y="472" width="720" height="34" rx="6" fill={surface} stroke={edge} strokeWidth="1.15" />
      <text x="380" y="493" textAnchor="middle" fontSize="12" fontFamily={mono} fill={ink}>
        table 266,976 · first Linear 12,416 · output Linear 1,076,247 · total 1,355,639
      </text>
    </svg>
  );
}
