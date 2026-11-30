export default function Ch2302SoftmaxTwoSteps() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const muted = 'var(--cds-chart-muted)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const tokens = ['" time"', '" day"', '" sunny"', '" little"', '" banana"'];
  const logits = [4.0, 2.5, 2.0, 1.0, -1.0];
  const exps = [54.598, 12.182, 7.389, 2.718, 0.368];
  const probs = [0.7067, 0.1577, 0.0956, 0.0352, 0.0048];

  const panelW = 200;
  const plotTop = 76;
  const plotH = 190;
  const plotBot = plotTop + plotH; // 266
  const x0 = [32, 286, 540];
  const barW = 28;
  const slotW = panelW / 5;

  // Chart 1: domain [-1.5, 5.0]
  const y1Min = -1.5;
  const y1Max = 5.0;
  const toY1 = (v) => plotTop + ((y1Max - v) / (y1Max - y1Min)) * plotH;
  const zeroY1 = toY1(0);

  // Chart 2: domain [0, 62]
  const y2Max = 62;
  const toY2 = (v) => plotTop + (1 - v / y2Max) * plotH;

  // Chart 3: domain [0, 1.0]
  const toY3 = (v) => plotTop + (1 - v) * plotH;

  const barX = (px, i) => px + i * slotW + (slotW - barW) / 2;
  const barMid = (px, i) => px + i * slotW + slotW / 2;

  return (
    <svg
      viewBox="0 0 760 366"
      role="img"
      aria-label="Softmax in two steps on five tokens after 'Once upon a'. Chart 1 shows logits z: time 4.0, day 2.5 (gap 1.5), sunny 2.0, little 1.0, banana minus 1.0 below zero. An exp arrow leads to Chart 2 showing e to the z: 54.598, 12.182, 7.389, 2.718, 0.368, sum equals 77.256. A divide by 77.256 arrow leads to Chart 3 showing probabilities p: 0.7067, 0.1577 (ratio e to 1.5 equals 4.48), 0.0956, 0.0352, 0.0048, sum equals 1. Adding plus 10 to every logit leaves Chart 3 unchanged."
      fontSize="13"
    >
      <defs>
        <marker
          id="c2302-arrow"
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
        Softmax in two steps: logits → exponentials → divide by the sum
      </text>

      {/* ---------- Chart 1: logits z ---------- */}
      <g>
        <text x={x0[0] + panelW / 2} y="56" textAnchor="middle" fontSize="13" fontWeight="700" fill={ink}>
          1. logits z
        </text>
        {[-1, 0, 1, 2, 3, 4].map((t) => (
          <g key={`y1-${t}`}>
            <line
              x1={x0[0]}
              y1={toY1(t)}
              x2={x0[0] + panelW}
              y2={toY1(t)}
              stroke={t === 0 ? edge : grid}
              strokeWidth={t === 0 ? 1.4 : 1}
            />
            <text x={x0[0] - 6} y={toY1(t) + 3.5} textAnchor="end" fontSize="10" fontFamily={mono} fill={quiet}>
              {t < 0 ? `−${-t}` : t}
            </text>
          </g>
        ))}

        {logits.map((v, i) => {
          const yTop = v >= 0 ? toY1(v) : zeroY1;
          const h = Math.abs(toY1(v) - zeroY1);
          const hot = i === 0;
          return (
            <g key={`b1-${i}`}>
              <rect
                x={barX(x0[0], i)}
                y={yTop}
                width={barW}
                height={h}
                fill={hot ? accent : cat2}
                fillOpacity={hot ? 0.9 : 0.45}
                stroke={hot ? accent : cat2}
                strokeWidth="1.2"
              />
              <text
                x={barMid(x0[0], i)}
                y={v >= 0 ? yTop - 5 : yTop + h + 12}
                textAnchor="middle"
                fontSize="10.5"
                fontFamily={mono}
                fontWeight={hot ? 700 : 600}
                fill={ink}
              >
                {v < 0 ? `−${(-v).toFixed(1)}` : v.toFixed(1)}
              </text>
            </g>
          );
        })}

        {/* gap 1.5 annotation between time and day */}
        <line
          x1={barMid(x0[0], 0) + 15}
          y1={toY1(4.0)}
          x2={barMid(x0[0], 1)}
          y2={toY1(4.0)}
          stroke={edge}
          strokeWidth="1"
          strokeDasharray="2 2"
        />
        <line
          x1={barMid(x0[0], 1)}
          y1={toY1(4.0) + 1}
          x2={barMid(x0[0], 1)}
          y2={toY1(2.5) - 16}
          stroke={accent}
          strokeWidth="1.2"
        />
        <text x={barMid(x0[0], 1) + 5} y={(toY1(4.0) + toY1(2.5)) / 2} fontSize="10" fontFamily={mono} fontWeight="600" fill={ink}>
          gap 1.5
        </text>
      </g>

      {/* Arrow 1 -> 2 */}
      <line x1={x0[0] + panelW + 8} y1="168" x2={x0[1] - 24} y2="168" stroke={accent} strokeWidth="1.8" markerEnd="url(#c2302-arrow)" />
      <text x={(x0[0] + panelW + x0[1] - 16) / 2} y="158" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        exp
      </text>

      {/* ---------- Chart 2: e^z ---------- */}
      <g>
        <text x={x0[1] + panelW / 2} y="56" textAnchor="middle" fontSize="13" fontWeight="700" fill={ink}>
          2. exponentials e^z
        </text>
        {[0, 20, 40, 60].map((t) => (
          <g key={`y2-${t}`}>
            <line
              x1={x0[1]}
              y1={toY2(t)}
              x2={x0[1] + panelW}
              y2={toY2(t)}
              stroke={t === 0 ? edge : grid}
              strokeWidth={t === 0 ? 1.4 : 1}
            />
            <text x={x0[1] - 6} y={toY2(t) + 3.5} textAnchor="end" fontSize="10" fontFamily={mono} fill={quiet}>
              {t}
            </text>
          </g>
        ))}

        {exps.map((v, i) => {
          const yTop = toY2(v);
          const h = Math.max(2, plotBot - yTop);
          const hot = i === 0;
          return (
            <g key={`b2-${i}`}>
              <rect
                x={barX(x0[1], i)}
                y={plotBot - h}
                width={barW}
                height={h}
                fill={hot ? accent : cat2}
                fillOpacity={hot ? 0.9 : 0.45}
                stroke={hot ? accent : cat2}
                strokeWidth="1.2"
              />
              <text
                x={barMid(x0[1], i)}
                y={plotBot - h - 5}
                textAnchor="middle"
                fontSize="9.5"
                fontFamily={mono}
                fontWeight={hot ? 700 : 600}
                fill={ink}
              >
                {v.toFixed(3)}
              </text>
            </g>
          );
        })}

        {/* Sum bracket above right side of Chart 2 */}
        <path
          d={`M${x0[1] + 4} ${plotBot + 38} V${plotBot + 45} H${x0[1] + panelW - 4} V${plotBot + 38}`}
          fill="none"
          stroke={edge}
          strokeWidth="1.2"
        />
        <text x={x0[1] + panelW / 2} y={plotBot + 60} textAnchor="middle" fontSize="11" fontFamily={mono} fontWeight="700" fill={ink}>
          sum = 77.256
        </text>
      </g>

      {/* Arrow 2 -> 3 */}
      <line x1={x0[1] + panelW + 8} y1="168" x2={x0[2] - 24} y2="168" stroke={accent} strokeWidth="1.8" markerEnd="url(#c2302-arrow)" />
      <text x={(x0[1] + panelW + x0[2] - 16) / 2} y="158" textAnchor="middle" fontSize="11" fontFamily={mono} fontWeight="700" fill={ink}>
        ÷ 77.256
      </text>

      {/* ---------- Chart 3: p = e^z / 77.256 ---------- */}
      <g>
        <text x={x0[2] + panelW / 2} y="56" textAnchor="middle" fontSize="13" fontWeight="700" fill={ink}>
          3. p = e^z ÷ 77.256
        </text>
        {[0, 0.25, 0.5, 0.75, 1.0].map((t) => (
          <g key={`y3-${t}`}>
            <line
              x1={x0[2]}
              y1={toY3(t)}
              x2={x0[2] + panelW}
              y2={toY3(t)}
              stroke={t === 0 ? edge : grid}
              strokeWidth={t === 0 ? 1.4 : 1}
            />
            <text x={x0[2] - 5} y={toY3(t) + 3.5} textAnchor="end" fontSize="9.5" fontFamily={mono} fill={quiet}>
              {t === 0 || t === 1 ? t.toFixed(0) : t.toFixed(2)}
            </text>
          </g>
        ))}

        {probs.map((v, i) => {
          const yTop = toY3(v);
          const h = Math.max(2, plotBot - yTop);
          const hot = i === 0;
          return (
            <g key={`b3-${i}`}>
              <rect
                x={barX(x0[2], i)}
                y={plotBot - h}
                width={barW}
                height={h}
                fill={hot ? accent : cat2}
                fillOpacity={hot ? 0.9 : 0.45}
                stroke={hot ? accent : cat2}
                strokeWidth="1.2"
              />
              <text
                x={barMid(x0[2], i)}
                y={plotBot - h - 5}
                textAnchor="middle"
                fontSize="9.5"
                fontFamily={mono}
                fontWeight={hot ? 700 : 600}
                fill={ink}
              >
                {v.toFixed(4)}
              </text>
            </g>
          );
        })}

        {/* ratio annotation between time and day */}
        <path
          d={`M${barMid(x0[2], 0) + 14} ${toY3(0.7067)} H${barMid(x0[2], 1) + 4} V${toY3(0.1577) - 18}`}
          fill="none"
          stroke={accent}
          strokeWidth="1.1"
          strokeDasharray="2 2"
        />
        <text x={barMid(x0[2], 1) + 10} y={toY3(0.54)} fontSize="10" fontFamily={mono} fontWeight="600" fill={ink}>
          ratio e^1.5
        </text>
        <text x={barMid(x0[2], 1) + 10} y={toY3(0.47)} fontSize="10" fontFamily={mono} fontWeight="600" fill={ink}>
          = 4.48
        </text>

        <path
          d={`M${x0[2] + 4} ${plotBot + 38} V${plotBot + 45} H${x0[2] + panelW - 4} V${plotBot + 38}`}
          fill="none"
          stroke={edge}
          strokeWidth="1.2"
        />
        <text x={x0[2] + panelW / 2} y={plotBot + 60} textAnchor="middle" fontSize="11" fontFamily={mono} fontWeight="700" fill={ink}>
          sum = 1
        </text>
      </g>

      {/* Shared x-axis token labels under all three charts */}
      {x0.map((px, ci) =>
        tokens.map((tok, i) => (
          <text
            key={`lbl-${ci}-${i}`}
            x={barMid(px, i)}
            y={plotBot + 16 + (i % 2) * 12}
            textAnchor="middle"
            fontSize="9.5"
            fontFamily={mono}
            fill={i === 0 ? ink : quiet}
            fontWeight={i === 0 ? 700 : 400}
          >
            {tok}
          </text>
        )),
      )}

      {/* Footer note */}
      <rect x="20" y="336" width="720" height="24" rx="5" fill={bg} stroke={muted} strokeWidth="1" />
      <text x="380" y="352" textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>
        Add +10 to every logit → Chart 3 does not change (shift invariance)
      </text>
    </svg>
  );
}
