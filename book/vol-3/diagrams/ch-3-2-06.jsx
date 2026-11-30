export default function Ch3206PositionAndRope() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const border = 'var(--cds-border)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // Equal-width panels: A [20..252], B [264..496], C [508..740], each w = 232
  const aX = 20;
  const bX = 264;
  const cX = 508;
  const pw = 232;

  // Panel A token positions
  const chipW = 66;
  const chipGap = 8;
  const aChipX = (i) => aX + 9 + i * (chipW + chipGap); // 29, 103, 177 (ends 243)

  // Panel B token positions
  const bChipX = (i) => bX + 9 + i * (chipW + chipGap); // 273, 347, 421 (ends 487)

  // Panel C RoPE circles (unit circle on left of panel C, vector readout cleanly on right)
  const rCx = cX + 54; // 562 (circle spans 526..598)
  const rRad = 36;
  const rTextX = cX + 114; // 622..740 (118 px wide — zero overlap with circle)
  const deg = (a) => (a * Math.PI) / 180;
  const pt = (cx, cy, r, angleDeg) => ({
    x: cx + r * Math.cos(deg(angleDeg)),
    y: cy - r * Math.sin(deg(angleDeg)),
  });
  // Arc path between two CCW angles a1 < a2 at radius ar
  const arcPath = (cx, cy, ar, a1, a2) => {
    const p1 = pt(cx, cy, ar, a1);
    const p2 = pt(cx, cy, ar, a2);
    return `M${p1.x.toFixed(1)} ${p1.y.toFixed(1)} A${ar} ${ar} 0 0 0 ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
  };

  const renderRopeCircle = ({ cy, heading, qDeg, kDeg, qVec, kVec, midDeg }) => {
    const qTip = pt(rCx, cy, rRad - 2, qDeg);
    const kTip = pt(rCx, cy, rRad - 2, kDeg);
    const qTag = pt(rCx, cy, rRad + 11, qDeg);
    const kTag = pt(rCx, cy, rRad + 11, kDeg);
    const arcLabel = pt(rCx, cy, 22, midDeg);
    return (
      <g key={heading}>
        <text x={cX + pw / 2} y={cy - rRad - 20} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
          {heading}
        </text>
        {/* Circle and coordinate axes */}
        <circle cx={rCx} cy={cy} r={rRad} fill={surface} stroke={edge} strokeWidth="1.15" />
        <line x1={rCx - rRad - 5} y1={cy} x2={rCx + rRad + 5} y2={cy} stroke={grid} strokeWidth="1" />
        <line x1={rCx} y1={cy - rRad - 5} x2={rCx} y2={cy + rRad + 5} stroke={grid} strokeWidth="1" />

        {/* Angle arc (60 deg) */}
        <path d={arcPath(rCx, cy, 16, kDeg, qDeg)} fill="none" stroke={accent} strokeWidth="1.4" />
        <text
          x={arcLabel.x}
          y={arcLabel.y + 4}
          textAnchor="middle"
          fontSize="11.5"
          fontFamily={mono}
          fontWeight="700"
          fill={ink}
          stroke={surface}
          strokeWidth="3"
          paintOrder="stroke"
        >
          60°
        </text>

        {/* k_rot arrow (dashed/secondary) */}
        <line
          x1={rCx}
          y1={cy}
          x2={kTip.x}
          y2={kTip.y}
          stroke={cat2}
          strokeWidth="2"
          strokeDasharray="4 2"
          markerEnd="url(#c326-arrow-sec)"
        />
        {/* q_rot arrow (solid dark) */}
        <line
          x1={rCx}
          y1={cy}
          x2={qTip.x}
          y2={qTip.y}
          stroke={accent}
          strokeWidth="2.3"
          markerEnd="url(#c326-arrow-dark)"
        />
        <circle cx={rCx} cy={cy} r="2.6" fill={ink} />

        {/* Tip tags (q and k) */}
        <text x={qTag.x} y={qTag.y + 4} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
          q
        </text>
        <text x={kTag.x} y={kTag.y + 4} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={cat2}>
          k
        </text>

        {/* Clean stacked vector readout to the right of circle */}
        <text x={rTextX} y={cy - 18} fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
          q_rot ({qDeg}°)
        </text>
        <text x={rTextX} y={cy - 3} fontSize="11.5" fontFamily={mono} fill={quiet}>
          {qVec}
        </text>
        <text x={rTextX} y={cy + 16} fontSize="11.5" fontFamily={mono} fontWeight="600" fill={cat2}>
          k_rot ({kDeg}°)
        </text>
        <text x={rTextX} y={cy + 31} fontSize="11.5" fontFamily={mono} fill={quiet}>
          {kVec}
        </text>

        {/* Dot product badge */}
        <rect x={cX + 26} y={cy + rRad + 12} width="180" height="22" rx="5" fill={bg} stroke={accent} strokeWidth="1.25" />
        <text x={cX + pw / 2} y={cy + rRad + 27} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
          dot product = 0.5000
        </text>
      </g>
    );
  };

  const title =
    'Without position info, attention cannot distinguish "dog bites man" from "man bites dog"; GPT-2 adds a learned table wpe, while RoPE rotates (Q, K) pairs so dot products depend only on relative distance m - n.';

  return (
    <svg
      viewBox="0 0 760 510"
      role="img"
      aria-label={`Position information: order blindness, learned wpe, and 2-D RoPE. ${title} Panel A shows dog-bites-man and man-bites-dog through an unmasked TransformerBlock producing identical outputs up to swap (max diff = 1.19e-07; causal final period diff = 5.96e-08). Panel B shows GPT-2 adding wte token vectors to wpe rows from a 1024 by 768 table, breaking symmetry (diff = 2.0076 unmasked, 0.1442 causal period) with fixed max length T_max = 1,024. Panel C shows 2-D RoPE with theta = 30 degrees and q = k = [1, 0]: at (m=3, n=1) q_rot is 90 deg [0.000, 1.000] and k_rot is 30 deg [0.866, 0.500]; at (m=5, n=3) q_rot is 150 deg [-0.866, 0.500] and k_rot is 90 deg [0.000, 1.000]; both have 60 deg angle and dot product 0.5000. Applied to Q and K only, 0 extra parameters, depends only on m - n.`}
      fontSize="13"
    >
      <title>{title}</title>
      <defs>
        <marker
          id="c326-arrow"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="5.5"
          markerHeight="5.5"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
        <marker
          id="c326-arrow-dark"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
        <marker
          id="c326-arrow-sec"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={cat2} />
        </marker>
        <pattern id="c326-hatch" patternUnits="userSpaceOnUse" width="5" height="5" patternTransform="rotate(45)">
          <rect width="5" height="5" fill={bg} />
          <line x1="0" y1="0" x2="0" y2="5" stroke={cat2} strokeWidth="1.4" />
        </pattern>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Position information: order blindness, learned wpe, and 2-D RoPE
      </text>

      {/* Vertical dividers between the three equal panels */}
      <line x1="258" y1="44" x2="258" y2="496" stroke={grid} strokeWidth="1.2" />
      <line x1="502" y1="44" x2="502" y2="496" stroke={grid} strokeWidth="1.2" />

      {/* ==================== PANEL A: ORDER BLINDNESS ==================== */}
      <text x={aX} y="56" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        A · ORDER BLINDNESS
      </text>
      <text x={aX} y="72" fontSize="11.5" fill={quiet}>
        no position info
      </text>

      {/* Run 1: dog bites man */}
      {[
        { t: 'dog', out: 'v_dog', style: 'solid' },
        { t: 'bites', out: 'v_bites', style: 'plain' },
        { t: 'man', out: 'v_man', style: 'hatch' },
      ].map((tok, i) => {
        const x = aChipX(i);
        const cx = x + chipW / 2;
        const fill = tok.style === 'solid' ? accent : tok.style === 'hatch' ? 'url(#c326-hatch)' : surface;
        const fillOp = tok.style === 'solid' ? 0.12 : 1;
        const stroke = tok.style === 'plain' ? edge : accent;
        return (
          <g key={`a1-${tok.t}`}>
            <rect x={x} y="88" width={chipW} height="24" rx="5" fill={fill} fillOpacity={fillOp} stroke={stroke} strokeWidth="1.35" />
            <text x={cx} y="104" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
              {tok.t}
            </text>
            <path d={`M${cx} 112V127`} fill="none" stroke={edge} strokeWidth="1.2" markerEnd="url(#c326-arrow)" />
            <path d={`M${cx} 162V177`} fill="none" stroke={edge} strokeWidth="1.2" markerEnd="url(#c326-arrow)" />
            <rect x={x} y="179" width={chipW} height="24" rx="5" fill={fill} fillOpacity={fillOp} stroke={stroke} strokeWidth="1.35" />
            <text x={cx} y="195" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
              {tok.out}
            </text>
          </g>
        );
      })}
      <rect x={aX + 8} y="129" width={pw - 16} height="33" rx="6" fill={surface} stroke={edge} strokeWidth="1.25" />
      <text x={aX + pw / 2} y="149" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
        TransformerBlock (unmasked)
      </text>

      {/* Run 2: man bites dog (swapped) */}
      <text x={aX + pw / 2} y="222" textAnchor="middle" fontSize="11.5" fontStyle="italic" fill={quiet}>
        swap &quot;dog&quot; ↔ &quot;man&quot;
      </text>
      {[
        { t: 'man', out: 'v_man', style: 'hatch' },
        { t: 'bites', out: 'v_bites', style: 'plain' },
        { t: 'dog', out: 'v_dog', style: 'solid' },
      ].map((tok, i) => {
        const x = aChipX(i);
        const cx = x + chipW / 2;
        const fill = tok.style === 'solid' ? accent : tok.style === 'hatch' ? 'url(#c326-hatch)' : surface;
        const fillOp = tok.style === 'solid' ? 0.12 : 1;
        const stroke = tok.style === 'plain' ? edge : accent;
        return (
          <g key={`a2-${tok.t}`}>
            <rect x={x} y="232" width={chipW} height="24" rx="5" fill={fill} fillOpacity={fillOp} stroke={stroke} strokeWidth="1.35" />
            <text x={cx} y="248" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="600" fill={ink}>
              {tok.t}
            </text>
            <path d={`M${cx} 256V271`} fill="none" stroke={edge} strokeWidth="1.2" markerEnd="url(#c326-arrow)" />
            <path d={`M${cx} 306V321`} fill="none" stroke={edge} strokeWidth="1.2" markerEnd="url(#c326-arrow)" />
            <rect x={x} y="323" width={chipW} height="24" rx="5" fill={fill} fillOpacity={fillOp} stroke={stroke} strokeWidth="1.35" />
            <text x={cx} y="339" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
              {tok.out}
            </text>
          </g>
        );
      })}
      <rect x={aX + 8} y="273" width={pw - 16} height="33" rx="6" fill={surface} stroke={edge} strokeWidth="1.25" />
      <text x={aX + pw / 2} y="293" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
        same TransformerBlock
      </text>

      {/* Panel A callout badge */}
      <rect x={aX + 4} y="370" width={pw - 8} height="86" rx="6" fill={surface} stroke={accent} strokeWidth="1.35" strokeDasharray="4 2.5" />
      <text x={aX + pw / 2} y="390" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>
        identical outputs up to swap
      </text>
      <text x={aX + pw / 2} y="410" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
        max diff = 1.19e-07
      </text>
      <text x={aX + pw / 2} y="430" textAnchor="middle" fontSize="11.5" fill={quiet}>
        even with causal mask,
      </text>
      <text x={aX + pw / 2} y="446" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
        final &quot;.&quot; diff = 5.96e-08
      </text>

      {/* ==================== PANEL B: LEARNED wpe (GPT-2) ==================== */}
      <text x={bX} y="56" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        B · LEARNED ABSOLUTE (GPT-2)
      </text>
      <text x={bX} y="72" fontSize="11.5" fill={quiet}>
        add wpe[t] to token embedding
      </text>

      {/* Token embeddings row */}
      {['"dog"', '"bites"', '"man"'].map((tok, i) => {
        const x = bChipX(i);
        const cx = x + chipW / 2;
        return (
          <g key={`b-tok-${tok}`}>
            <rect x={x} y="88" width={chipW} height="38" rx="5" fill={surface} stroke={edge} strokeWidth="1.25" />
            <text x={cx} y="103" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
              wte
            </text>
            <text x={cx} y="119" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
              {tok}
            </text>

            {/* Arrow down to + */}
            <path d={`M${cx} 126V146`} fill="none" stroke={edge} strokeWidth="1.2" markerEnd="url(#c326-arrow)" />

            {/* Circled + */}
            <circle cx={cx} cy="158" r="11" fill={bg} stroke={accent} strokeWidth="1.7" />
            <text x={cx} y="163" textAnchor="middle" fontSize="14" fontWeight="700" fill={ink}>
              +
            </text>

            {/* Arrow up from wpe[i] to + */}
            <path d={`M${cx} 194V171`} fill="none" stroke={accent} strokeWidth="1.35" markerEnd="url(#c326-arrow-dark)" />

            {/* wpe[i] chip */}
            <rect x={x} y="196" width={chipW} height="26" rx="5" fill={accent} fillOpacity="0.09" stroke={accent} strokeWidth="1.4" />
            <text x={cx} y="213" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
              wpe[{i}]
            </text>

            {/* Dashed lookup line from table */}
            <path d={`M${cx} 252V224`} fill="none" stroke={edge} strokeWidth="1.15" strokeDasharray="3 2.5" markerEnd="url(#c326-arrow)" />
          </g>
        );
      })}

      {/* Small [1024 × 768] wpe lookup table */}
      <rect x={bX + 16} y="254" width={pw - 32} height="92" rx="6" fill={surface} stroke={edge} strokeWidth="1.25" />
      <text x={bX + pw / 2} y="272" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        wpe table  [1024 × 768]
      </text>
      <line x1={bX + 24} y1="280" x2={bX + pw - 24} y2="280" stroke={border} strokeWidth="1" />
      {[
        { row: 'row 0', y: 294, hi: true },
        { row: 'row 1', y: 310, hi: true },
        { row: 'row 2', y: 326, hi: true },
        { row: '… row 1023', y: 341, hi: false },
      ].map((r) => (
        <text
          key={r.row}
          x={bX + pw / 2}
          y={r.y}
          textAnchor="middle"
          fontSize="11.5"
          fontFamily={mono}
          fontWeight={r.hi ? '600' : '400'}
          fill={r.hi ? ink : quiet}
        >
          {r.row}
        </text>
      ))}

      {/* Panel B callout badge */}
      <rect x={bX + 4} y="370" width={pw - 8} height="86" rx="6" fill={bg} stroke={accent} strokeWidth="1.4" />
      <text x={bX + pw / 2} y="390" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>
        symmetry broken (Lab 3.2)
      </text>
      <text x={bX + pw / 2} y="412" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
        diff = 2.0076 (unmasked)
      </text>
      <text x={bX + pw / 2} y="432" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
        diff = 0.1442 (causal &quot;.&quot;)
      </text>
      <text x={bX + pw / 2} y="449" textAnchor="middle" fontSize="11.5" fill={quiet}>
        &quot;dog&quot; at 0 ≠ &quot;dog&quot; at 2
      </text>

      {/* Footnote */}
      <text x={bX + pw / 2} y="480" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        fixed max length T_max = 1,024
      </text>

      {/* ==================== PANEL C: 2-D RoPE ==================== */}
      <text x={cX} y="56" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        C · 2-D RoPE (θ = 30°)
      </text>
      <text x={cX} y="72" fontSize="11.5" fill={quiet}>
        rotate q = k = [1, 0]
      </text>

      {/* Circle 1: m = 3, n = 1 */}
      {renderRopeCircle({
        cy: 152,
        heading: 'm = 3, n = 1  (m − n = 2)',
        qDeg: 90,
        kDeg: 30,
        qVec: '[0.000, 1.000]',
        kVec: '[0.866, 0.500]',
        midDeg: 60,
      })}

      {/* Circle 2: m = 5, n = 3 */}
      {renderRopeCircle({
        cy: 332,
        heading: 'm = 5, n = 3  (m − n = 2)',
        qDeg: 150,
        kDeg: 90,
        qVec: '[-0.866, 0.500]',
        kVec: '[0.000, 1.000]',
        midDeg: 120,
      })}

      {/* Footnote Panel C */}
      <text x={cX + pw / 2} y="468" textAnchor="middle" fontSize="11.5" fill={quiet}>
        applied to Q and K only;
      </text>
      <text x={cX + pw / 2} y="484" textAnchor="middle" fontSize="11.5" fill={quiet}>
        0 extra params; depends on m − n
      </text>
    </svg>
  );
}
