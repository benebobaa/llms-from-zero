export default function Ch3104CausalMask() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat3 = 'var(--cds-chart-categorical-3)';
  const critical = 'var(--cds-chart-status-critical)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const border = 'var(--cds-border)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const tokens = ['the', 'river', 'near', 'bank'];

  const correctWeights = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0558, 0.9442, 0.0, 0.0],
    [0.1169, 0.6845, 0.1986, 0.0],
    [0.0526, 0.6246, 0.1066, 0.2162],
  ];

  const brokenWeights = [
    [0.1362, 0, 0, 0],
    [0.0416, 0.7032, 0, 0],
    [0.0874, 0.5118, 0.1485, 0],
    [0.0526, 0.6246, 0.1066, 0.2162],
  ];
  const brokenSums = ['0.1362', '0.7447', '0.7477', '1.0000'];

  // Shared heatmap cell styling: dark fill + white text for high weights (>= 0.75),
  // light grey fill + dark text for mid/low weights, hatched grey for masked upper triangle.
  const cellFill = (w) => {
    if (w >= 0.75) return { fill: accent, opacity: 0.85, text: bg, bold: true };
    if (w >= 0.5) return { fill: accent, opacity: 0.26, text: ink, bold: true };
    if (w >= 0.15) return { fill: accent, opacity: 0.14, text: ink, bold: false };
    return { fill: accent, opacity: 0.06, text: ink, bold: false };
  };

  // Left panel: x = 20..372 (w = 352); Right panel: x = 388..740 (w = 352)
  const pW = 352;
  const leftX = 20;
  const rightX = 388;

  // Mask grid geometry inside left panel
  const mX = leftX + 22;
  const mY = 82;
  const mCW = 36;
  const mCH = 21;

  // Weight heatmap geometry (shared Y in both panels)
  const gY = 228;
  const cw = 52;
  const ch = 34;

  const renderGrid = (x0, weights, sums, isBroken) => {
    const gx = x0 + 48;
    const sumX = gx + 4 * cw + 6;
    return (
      <g>
        {/* Column headers */}
        {tokens.map((t, j) => (
          <text
            key={`ch-${x0}-${t}`}
            x={gx + j * cw + cw / 2}
            y={gY - 8}
            textAnchor="middle"
            fontSize="11.5"
            fontFamily={mono}
            fill={quiet}
          >
            {t}
          </text>
        ))}
        <text x={sumX + 34} y={gY - 8} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
          sum
        </text>

        {/* Rows */}
        {tokens.map((t, i) => {
          const y = gY + i * ch;
          const badSum = isBroken && i < 3;
          return (
            <g key={`row-${x0}-${t}`}>
              <text
                x={gx - 6}
                y={y + ch / 2 + 4}
                textAnchor="end"
                fontSize="11.5"
                fontFamily={mono}
                fill={quiet}
              >
                {t}
              </text>
              {weights[i].map((w, j) => {
                const masked = j > i;
                const cx = gx + j * cw;
                const st = cellFill(w);
                return (
                  <g key={`c-${i}-${j}`}>
                    <rect
                      x={cx}
                      y={y}
                      width={cw}
                      height={ch}
                      fill={masked ? 'url(#c3104-hatch)' : st.fill}
                      fillOpacity={masked ? 1 : st.opacity}
                      stroke={border}
                      strokeWidth="1"
                    />
                    <text
                      x={cx + cw / 2}
                      y={y + ch / 2 + 4}
                      textAnchor="middle"
                      fontSize="11.5"
                      fontFamily={mono}
                      fontWeight={!masked && st.bold ? '700' : '400'}
                      fill={masked ? quiet : st.text}
                    >
                      {masked ? (isBroken ? '0' : '0.0000') : w.toFixed(4)}
                    </text>
                  </g>
                );
              })}

              {/* Row sum badge */}
              <rect
                x={sumX}
                y={y + 5}
                width="68"
                height="24"
                rx="4"
                fill={badSum ? accent : surface}
                fillOpacity={badSum ? 0.12 : 1}
                stroke={badSum ? critical : edge}
                strokeWidth={badSum ? 1.6 : 1}
              />
              <text
                x={sumX + 34}
                y={y + 21}
                textAnchor="middle"
                fontSize="11.5"
                fontFamily={mono}
                fontWeight={badSum ? '700' : '600'}
                fill={ink}
              >
                {badSum ? `✕ ${sums[i]}` : sums[i]}
              </text>
            </g>
          );
        })}

        {/* Outer grid border */}
        <rect x={gx} y={gY} width={4 * cw} height={4 * ch} fill="none" stroke={edge} strokeWidth="1.2" />
      </g>
    );
  };

  return (
    <svg
      viewBox="0 0 760 472"
      role="img"
      aria-label="Causal mask as a lower triangle on the 4-token sentence the river near bank. Left panel (correct): adding a 4 by 4 mask M with 0 on and below the diagonal and negative infinity strictly above the diagonal before softmax gives causal weights whose 6 future entries are 0.0000 and every row sum is 1.0000. Right panel (broken, Lab 3.1 9c): zeroing after softmax via weights.tril() shrinks row sums to 0.1362, 0.7447, 0.7477, and 1.0000 because future tokens stole 86.4 percent of the denominator before being zeroed, causing max output error 0.8638."
      fontSize="13"
    >
      <title>Causal mask before softmax versus zeroing after softmax</title>
      <defs>
        <pattern id="c3104-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="6" height="6" fill={surface} />
          <line x1="0" y1="0" x2="0" y2="6" stroke={cat3} strokeWidth="1.2" strokeOpacity="0.55" />
        </pattern>
        <marker
          id="c3104-arrow"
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
          id="c3104-arrow-dark"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Causal mask: −∞ before softmax vs zeroing after softmax
      </text>

      {/* ==================== LEFT PANEL: CORRECT ==================== */}
      <rect x={leftX} y="44" width={pW} height="412" rx="10" fill={bg} stroke={accent} strokeWidth="1.4" />
      <text x={leftX + 14} y="66" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        CORRECT · ADD −∞ BEFORE SOFTMAX
      </text>

      {/* 4x4 mask matrix M */}
      <g>
        {[0, 1, 2, 3].map((i) =>
          [0, 1, 2, 3].map((j) => {
            const blocked = j > i;
            return (
              <g key={`m-${i}-${j}`}>
                <rect
                  x={mX + j * mCW}
                  y={mY + i * mCH}
                  width={mCW}
                  height={mCH}
                  fill={blocked ? 'url(#c3104-hatch)' : bg}
                  stroke={border}
                  strokeWidth="1"
                />
                <text
                  x={mX + j * mCW + mCW / 2}
                  y={mY + i * mCH + 14.5}
                  textAnchor="middle"
                  fontSize="11.5"
                  fontFamily={mono}
                  fontWeight={blocked ? '600' : '400'}
                  fill={blocked ? ink : quiet}
                >
                  {blocked ? '−∞' : '0'}
                </text>
              </g>
            );
          }),
        )}
        <rect x={mX} y={mY} width={4 * mCW} height={4 * mCH} fill="none" stroke={edge} strokeWidth="1.15" />
      </g>

      {/* Mask legend / badge */}
      <g>
        <text x={mX + 158} y={mY + 18} fontSize="12" fontWeight="600" fill={ink}>
          Mask M (4 × 4)
        </text>
        <rect x={mX + 158} y={mY + 28} width="142" height="22" rx="4" fill="url(#c3104-hatch)" stroke={edge} strokeWidth="1" />
        <text x={mX + 229} y={mY + 43} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
          future blocked
        </text>
        <text x={mX + 158} y={mY + 67} fontSize="11.5" fill={quiet}>
          10 allowed · 6 future
        </text>
        <text x={mX + 158} y={mY + 83} fontSize="11.5" fontFamily={mono} fill={quiet}>
          e^(−∞) = 0 exactly
        </text>
      </g>

      {/* Arrow down to causal weight grid */}
      <path d={`M${leftX + pW / 2} 170V200`} fill="none" stroke={accent} strokeWidth="1.45" markerEnd="url(#c3104-arrow-dark)" />
      <rect x={leftX + 82} y="176" width="188" height="19" fill={bg} />
      <text x={leftX + pW / 2} y="190" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
        scaled scores + M → softmax
      </text>

      {renderGrid(leftX, correctWeights, ['1.0000', '1.0000', '1.0000', '1.0000'], false)}

      {/* Left panel bottom note */}
      <rect x={leftX + 14} y="382" width={pW - 28} height="58" rx="6" fill={surface} stroke={edge} strokeWidth="1.1" />
      <text x={leftX + 26} y="405" fontSize="12" fontWeight="600" fill={ink}>
        ✓ Every row sums to 1.0000
      </text>
      <text x={leftX + 26} y="425" fontSize="11.5" fill={quiet}>
        Future scores never enter the softmax denominator.
      </text>

      {/* ==================== RIGHT PANEL: BROKEN (9c) ==================== */}
      <rect
        x={rightX}
        y="44"
        width={pW}
        height="412"
        rx="10"
        fill={surface}
        stroke={critical}
        strokeWidth="1.4"
        strokeDasharray="6 3"
      />
      <text x={rightX + 14} y="66" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        BROKEN (LAB 3.1, 9c) · ZERO AFTER
      </text>

      {/* Explanation box aligned with left panel's mask box */}
      <rect x={rightX + 14} y="82" width={pW - 28} height="84" rx="6" fill={bg} stroke={edge} strokeWidth="1.15" />
      <text x={rightX + 26} y="104" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
        weights = softmax(scaled).tril()
      </text>
      <text x={rightX + 26} y="126" fontSize="11.5" fill={quiet}>
        1. Softmax runs on ALL 4 keys (including future).
      </text>
      <text x={rightX + 26} y="146" fontSize="11.5" fill={quiet}>
        2. Upper triangle is zeroed out afterwards.
      </text>

      <path d={`M${rightX + pW / 2} 170V200`} fill="none" stroke={edge} strokeWidth="1.4" markerEnd="url(#c3104-arrow)" />
      <rect x={rightX + 70} y="176" width="212" height="19" fill={surface} />
      <text x={rightX + pW / 2} y="190" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        broken weights (rows shrink)
      </text>

      {renderGrid(rightX, brokenWeights, brokenSums, true)}

      {/* Callout pointing up to row 0 sum badge (✕ 0.1362) along clear right gutter */}
      <rect x={rightX + 14} y="382" width={pW - 28} height="58" rx="6" fill={bg} stroke={critical} strokeWidth="1.5" />
      <text x={rightX + 24} y="403" fontSize="11.5" fontWeight="600" fill={ink}>
        Row 0 ("the"): future tokens stole 86.4 % of the
      </text>
      <text x={rightX + 24} y="421" fontSize="11.5" fill={ink}>
        denominator before being zeroed → max err{' '}
        <tspan fontFamily={mono} fontWeight="700">0.8638</tspan>
      </text>
      <path
        d={`M${rightX + 340} 382V245H${rightX + 331}`}
        fill="none"
        stroke={critical}
        strokeWidth="1.35"
        strokeDasharray="3 2"
        markerEnd="url(#c3104-arrow-dark)"
      />
    </svg>
  );
}
