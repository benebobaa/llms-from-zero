export default function Ch2306SamplingFilters() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const shortTok = ['time', 'day', 'sunny', 'little', 'ban.'];
  const logits = [4.0, 2.5, 2.0, 1.0, -1.0];
  const p1 = [0.7067, 0.1577, 0.0956, 0.0352, 0.0048];
  const topK2 = [0.8176, 0.1824, 0, 0, 0];
  const topP9 = [0.7361, 0.1643, 0.0996, 0, 0];
  const p05 = [0.9340, 0.0465, 0.0171, 0.0023, 0.00004];
  const p20 = [0.4661, 0.2202, 0.1715, 0.1040, 0.0383];

  // Compact horizontal bar chart helper
  const MiniBars = ({ x, y, w, title, subtitle, values, ghosts = null, isLogit = false, note = null }) => {
    const rowH = 17;
    const labelW = 42;
    const barMax = w - labelW - 56;
    const zeroX = isLogit ? x + labelW + 14 : x + labelW;
    return (
      <g>
        <rect x={x} y={y} width={w} height={note ? 136 : 120} rx="8" fill={bg} stroke={edge} strokeWidth="1.2" />
        <text x={x + 10} y={y + 17} fontSize="11.5" fontWeight="700" fill={ink}>
          {title}
        </text>
        {subtitle && (
          <text x={x + w - 10} y={y + 17} textAnchor="end" fontSize="10" fontFamily={mono} fill={quiet}>
            {subtitle}
          </text>
        )}
        <line x1={zeroX} y1={y + 24} x2={zeroX} y2={y + 111} stroke={edge} strokeWidth="1" />
        {values.map((v, i) => {
          const ry = y + 27 + i * rowH;
          const removed = ghosts && v === 0;
          const bw = isLogit
            ? (Math.abs(v) / 4.2) * (barMax - 14)
            : (removed ? ghosts[i] : v) * barMax;
          const bx = isLogit && v < 0 ? zeroX - bw : zeroX;
          const valStr = isLogit
            ? (v < 0 ? `−${(-v).toFixed(1)}` : v.toFixed(1))
            : removed
              ? '0'
              : v < 0.0001 && v > 0
                ? '0.00004'
                : v.toFixed(4);
          return (
            <g key={`mb-${i}`}>
              <text x={x + labelW - 4} y={ry + 10} textAnchor="end" fontSize="9.5" fontFamily={mono} fill={removed ? quiet : ink}>
                {shortTok[i]}
              </text>
              {removed ? (
                <rect
                  x={bx}
                  y={ry + 1}
                  width={Math.max(3, bw)}
                  height="11"
                  fill="none"
                  stroke={edge}
                  strokeWidth="1.1"
                  strokeDasharray="2.5 2"
                />
              ) : (
                <rect
                  x={bx}
                  y={ry + 1}
                  width={Math.max(1.5, bw)}
                  height="11"
                  fill={i === 0 ? accent : cat2}
                  fillOpacity={i === 0 ? 0.9 : 0.55}
                />
              )}
              <text
                x={Math.max(zeroX + bw + 4, zeroX + 4)}
                y={ry + 10}
                fontSize="9.5"
                fontFamily={mono}
                fontWeight={i === 0 && !removed ? 700 : 400}
                fill={removed ? quiet : ink}
              >
                {valStr}
              </text>
            </g>
          );
        })}
        {note && (
          <text x={x + 10} y={y + 128} fontSize="10" fontFamily={mono} fontWeight="600" fill={quiet}>
            {note}
          </text>
        )}
      </g>
    );
  };

  // Small die icon
  const DieIcon = ({ x, y }) => (
    <g>
      <rect x={x} y={y} width="26" height="26" rx="5" fill={bg} stroke={accent} strokeWidth="1.6" />
      <circle cx={x + 7} cy={y + 7} r="2" fill={accent} />
      <circle cx={x + 19} cy={y + 7} r="2" fill={accent} />
      <circle cx={x + 13} cy={y + 13} r="2" fill={accent} />
      <circle cx={x + 7} cy={y + 19} r="2" fill={accent} />
      <circle cx={x + 19} cy={y + 19} r="2" fill={accent} />
    </g>
  );

  return (
    <svg
      viewBox="0 0 760 476"
      role="img"
      aria-label="Sampling filters on the five-token example: logits [4.0, 2.5, 2.0, 1.0, minus 1.0] divided by T=1 then softmax give [0.7067, 0.1577, 0.0956, 0.0352, 0.0048]. Branch A (top-k, k=2) keeps time 0.8176 and day 0.1824 (kept 0.8644, renormalised). Branch B (top-p, p=0.9) crosses 0.9 at sunny (running totals 0.7067, 0.8644, 0.9601) and keeps time 0.7361, day 0.1643, sunny 0.0996 (kept 0.9601, renormalised). Both branches draw one token via CDF. A side panel shows temperature T=0.5 (sharper: 0.9340, 0.0465, 0.0171, 0.0023, 0.00004) and T=2.0 (flatter: 0.4661, 0.2202, 0.1715, 0.1040, 0.0383)."
      fontSize="13"
    >
      <defs>
        <marker
          id="c2306-arrow"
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
        Sampling pipeline: logits → ÷ T → softmax, then top-k or top-p, renormalised to draw
      </text>

      {/* ---------- Shared left trunk ---------- */}
      <MiniBars x={20} y={48} w={172} title="1. logits z" values={logits} isLogit />

      {/* ÷ T pill */}
      <line x1="106" y1="168" x2="106" y2="188" stroke={accent} strokeWidth="1.5" markerEnd="url(#c2306-arrow)" />
      <rect x="38" y="190" width="136" height="28" rx="14" fill={surface} stroke={edge} strokeWidth="1.2" />
      <text x="106" y="208" textAnchor="middle" fontSize="11" fontFamily={mono} fontWeight="700" fill={ink}>
        2. ÷ T (T = 1 here)
      </text>
      <line x1="106" y1="218" x2="106" y2="238" stroke={accent} strokeWidth="1.5" markerEnd="url(#c2306-arrow)" />

      <MiniBars x={20} y={240} w={172} title="3. softmax p" subtitle="T = 1" values={p1} />

      {/* Fork from softmax p into Branch A (top-k) and Branch B (top-p) */}
      <path d="M192 292 H214 V116 H238" fill="none" stroke={accent} strokeWidth="1.6" markerEnd="url(#c2306-arrow)" />
      <path d="M192 310 H214 V332 H238" fill="none" stroke={accent} strokeWidth="1.6" markerEnd="url(#c2306-arrow)" />

      {/* ---------- Branch A: top-k (k = 2) ---------- */}
      <text x="240" y="54" fontSize="11" fontFamily={mono} fontWeight="700" fill={ink}>
        BRANCH A · TOP-K (k = 2)
      </text>
      <MiniBars
        x={240}
        y={62}
        w={218}
        title="top-k, k = 2"
        subtitle="renormalised"
        values={topK2}
        ghosts={p1}
        note="kept 0.8644 → renormalised"
      />

      {/* ---------- Branch B: top-p (p = 0.9) ---------- */}
      <text x="240" y="226" fontSize="11" fontFamily={mono} fontWeight="700" fill={ink}>
        BRANCH B · TOP-P (p = 0.9)
      </text>

      {/* Running-total strip */}
      <rect x="240" y="233" width="218" height="54" rx="6" fill={surface} stroke={edge} strokeWidth="1.1" />
      <text x="248" y="248" fontSize="9.5" fontFamily={mono} fill={quiet}>
        running total: 0.7067 → 0.8644 → 0.9601
      </text>
      {/* visual bar for running total */}
      <rect x="248" y="255" width="200" height="12" rx="2" fill={bg} stroke={edge} strokeWidth="1" />
      <rect x="248" y="255" width={200 * 0.7067} height="12" fill={accent} fillOpacity="0.85" />
      <rect x={248 + 200 * 0.7067} y="255" width={200 * 0.1577} height="12" fill={cat2} fillOpacity="0.65" />
      <rect x={248 + 200 * 0.8644} y="255" width={200 * 0.0956} height="12" fill={cat2} fillOpacity="0.35" />
      {/* 0.9 threshold dashed line */}
      <line x1={248 + 200 * 0.9} y1="252" x2={248 + 200 * 0.9} y2="271" stroke={accent} strokeWidth="1.6" strokeDasharray="3 2" />
      <text x={248 + 200 * 0.9} y="282" textAnchor="end" fontSize="8.5" fontFamily={mono} fontWeight="700" fill={ink}>
        0.9 cut (crossed at sunny)
      </text>

      <MiniBars
        x={240}
        y={295}
        w={218}
        title="top-p, p = 0.9"
        subtitle="renormalised"
        values={topP9}
        ghosts={p1}
        note="kept 0.9601 → renormalised"
      />

      {/* Both branches terminate at Draw one token (CDF) */}
      <path d="M458 130 H484 V216" fill="none" stroke={accent} strokeWidth="1.5" markerEnd="url(#c2306-arrow)" />
      <path d="M458 360 H484 V276" fill="none" stroke={accent} strokeWidth="1.5" markerEnd="url(#c2306-arrow)" />
      <g>
        <rect x="462" y="218" width="84" height="56" rx="8" fill={surface} stroke={accent} strokeWidth="1.5" />
        <DieIcon x={491} y={224} />
        <text x="504" y="262" textAnchor="middle" fontSize="9.5" fontWeight="700" fill={ink}>
          draw 1 token
        </text>
        <text x="504" y="272" textAnchor="middle" fontSize="8.5" fontFamily={mono} fill={quiet}>
          (CDF)
        </text>
      </g>

      {/* ---------- Side panel: effect of temperature T ---------- */}
      <rect x="556" y="48" width="186" height="380" rx="10" fill={surface} stroke={edge} strokeWidth="1.2" />
      <text x="649" y="68" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        EFFECT OF TEMPERATURE T
      </text>
      <text x="649" y="83" textAnchor="middle" fontSize="10" fill={quiet}>
        same logits → ÷ T → softmax
      </text>

      <MiniBars x={566} y={96} w={166} title='T = 0.5' subtitle='"sharper"' values={p05} />
      <MiniBars x={566} y={232} w={166} title='T = 2.0' subtitle='"flatter"' values={p20} />

      <text x="649" y="376" textAnchor="middle" fontSize="10" fill={quiet}>
        T → 0 collapses to argmax;
      </text>
      <text x="649" y="391" textAnchor="middle" fontSize="10" fill={quiet}>
        T &gt; 1 lifts the long tail
      </text>
      <text x="649" y="410" textAnchor="middle" fontSize="9.5" fontFamily={mono} fill={ink}>
        (dashed bars = zeroed out)
      </text>

      {/* Footer note */}
      <text x="20" y="460" fontSize="11" fill={quiet}>
        Dashed outlines show each removed token&apos;s pre-filter probability before the survivors are renormalised to sum to 1.
      </text>
    </svg>
  );
}
