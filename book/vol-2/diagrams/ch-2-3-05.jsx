export default function Ch2305GradientPushes() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const tokens = ['" time"', '" day"', '" sunny"', '" little"', '" banana"'];
  const probs = [0.7067, 0.1577, 0.0956, 0.0352, 0.0048];
  const onehot = [0, 1, 0, 0, 0];
  const grads = [0.7067, -0.8423, 0.0956, 0.0352, 0.0048];
  const trueIdx = 1; // " day"

  const left = 138;
  const right = 720;
  const plotW = right - left;
  const slotW = plotW / 5;
  const barW = 54;
  const cx = (i) => left + i * slotW + slotW / 2;
  const bx = (i) => cx(i) - barW / 2;

  // Row 1: probabilities p (y 58..132, height 74)
  const r1Bot = 132;
  const r1H = 72;

  // Row 2: onehot(" day") (y 156..218, height 62)
  const r2Bot = 218;
  const r2H = 54;

  // Row 3: gradient p - onehot (zero at y=300, scale 58px per 1.0)
  const r3Zero = 300;
  const r3Scale = 58;

  // Row 4: update arrows z <- z - lr * grad (y 386..446)
  const r4Mid = 414;

  return (
    <svg
      viewBox="0 0 760 492"
      role="img"
      aria-label="The gradient of softmax plus cross-entropy as pushes on the five-token example when the true next token is ' day'. Top row: probabilities p = 0.7067, 0.1577, 0.0956, 0.0352, 0.0048. Middle row: onehot(' day') = 0, 1, 0, 0, 0. Bottom row: gradient p minus onehot = +0.7067, -0.8423, +0.0956, +0.0352, +0.0048, which sum to zero. Gradient descent subtracts lr times grad: ' day' is pulled up by 1 minus p = 0.8423, ' time' is pushed down by p = 0.7067, and ' sunny', ' little', ' banana' get small downward pushes."
      fontSize="13"
    >
      <defs>
        <marker
          id="c2305-up"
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
          id="c2305-down"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={cat2} />
        </marker>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        The gradient as pushes: p − onehot(&quot; day&quot;)
      </text>

      {/* Column highlight for true token " day" */}
      <rect
        x={cx(trueIdx) - slotW / 2 + 6}
        y="42"
        width={slotW - 12}
        height="406"
        rx="8"
        fill={accent}
        fillOpacity="0.05"
        stroke={accent}
        strokeWidth="1"
        strokeDasharray="4 3"
      />
      <text x={cx(trueIdx)} y="55" textAnchor="middle" fontSize="10.5" fontFamily={mono} fontWeight="700" fill={ink}>
        TRUE TOKEN
      </text>

      {/* Token column headers */}
      {tokens.map((tok, i) => (
        <text
          key={`hdr-${i}`}
          x={cx(i)}
          y="71"
          textAnchor="middle"
          fontSize="12"
          fontFamily={mono}
          fontWeight={i === trueIdx ? 700 : 600}
          fill={i === trueIdx ? ink : quiet}
        >
          {tok}
        </text>
      ))}

      {/* ---------- Row 1: probabilities p ---------- */}
      <text x="20" y={r1Bot - 32} fontSize="12" fontWeight="700" fill={ink}>
        probabilities p
      </text>
      <text x="20" y={r1Bot - 16} fontSize="10.5" fontFamily={mono} fill={quiet}>
        (model output)
      </text>
      <line x1={left} y1={r1Bot} x2={right} y2={r1Bot} stroke={edge} strokeWidth="1.2" />
      {probs.map((v, i) => {
        const h = Math.max(2, v * r1H);
        const hot = i === trueIdx;
        return (
          <g key={`p-${i}`}>
            <rect
              x={bx(i)}
              y={r1Bot - h}
              width={barW}
              height={h}
              fill={hot ? accent : cat2}
              fillOpacity={hot ? 0.9 : 0.4}
              stroke={hot ? accent : cat2}
              strokeWidth="1.2"
            />
            <text x={cx(i)} y={r1Bot - h - 5} textAnchor="middle" fontSize="10.5" fontFamily={mono} fontWeight={hot ? 700 : 600} fill={ink}>
              {v.toFixed(4)}
            </text>
          </g>
        );
      })}

      {/* ---------- Row 2: onehot(" day") ---------- */}
      <text x="20" y={r2Bot - 24} fontSize="12" fontWeight="700" fill={ink}>
        onehot(&quot; day&quot;)
      </text>
      <text x="20" y={r2Bot - 8} fontSize="10.5" fontFamily={mono} fill={quiet}>
        (target)
      </text>
      <line x1={left} y1={r2Bot} x2={right} y2={r2Bot} stroke={edge} strokeWidth="1.2" />
      {onehot.map((v, i) => {
        const h = v * r2H;
        const hot = i === trueIdx;
        return (
          <g key={`oh-${i}`}>
            {h > 0 && (
              <rect
                x={bx(i)}
                y={r2Bot - h}
                width={barW}
                height={h}
                fill={accent}
                fillOpacity="0.25"
                stroke={accent}
                strokeWidth="1.6"
              />
            )}
            <text x={cx(i)} y={r2Bot - h - 5} textAnchor="middle" fontSize="11" fontFamily={mono} fontWeight={hot ? 700 : 400} fill={hot ? ink : quiet}>
              {v}
            </text>
          </g>
        );
      })}

      {/* ---------- Row 3: gradient p - onehot ---------- */}
      <text x="20" y={r3Zero - 6} fontSize="12" fontWeight="700" fill={ink}>
        gradient
      </text>
      <text x="20" y={r3Zero + 10} fontSize="11" fontFamily={mono} fill={quiet}>
        p − onehot
      </text>
      <line x1={left} y1={r3Zero - r3Scale} x2={right} y2={r3Zero - r3Scale} stroke={grid} strokeWidth="1" />
      <line x1={left} y1={r3Zero + r3Scale} x2={right} y2={r3Zero + r3Scale} stroke={grid} strokeWidth="1" />
      <line x1={left} y1={r3Zero} x2={right} y2={r3Zero} stroke={edge} strokeWidth="1.5" />
      <text x={left - 8} y={r3Zero + 4} textAnchor="end" fontSize="10" fontFamily={mono} fill={quiet}>0</text>
      <text x={left - 8} y={r3Zero - r3Scale + 4} textAnchor="end" fontSize="10" fontFamily={mono} fill={quiet}>+1</text>
      <text x={left - 8} y={r3Zero + r3Scale + 4} textAnchor="end" fontSize="10" fontFamily={mono} fill={quiet}>−1</text>

      {grads.map((g, i) => {
        const h = Math.max(2, Math.abs(g) * r3Scale);
        const y = g >= 0 ? r3Zero - h : r3Zero;
        const hot = i === trueIdx;
        const label = g < 0 ? `−${(-g).toFixed(4)}` : `+${g.toFixed(4)}`;
        return (
          <g key={`g-${i}`}>
            <rect
              x={bx(i)}
              y={y}
              width={barW}
              height={h}
              fill={hot ? accent : cat2}
              fillOpacity={hot ? 0.9 : 0.45}
              stroke={hot ? accent : cat2}
              strokeWidth="1.3"
            />
            <text
              x={cx(i)}
              y={g >= 0 ? y - 5 : y + h + 13}
              textAnchor="middle"
              fontSize="10.5"
              fontFamily={mono}
              fontWeight={hot ? 700 : 600}
              fill={ink}
            >
              {label}
            </text>
          </g>
        );
      })}

      {/* ---------- Row 4: Update arrows (z <- z - lr * grad) ---------- */}
      <rect x="20" y="376" width="720" height="80" rx="8" fill={surface} stroke={edge} strokeWidth="1.1" />
      <text x="30" y="408" fontSize="11.5" fontWeight="700" fill={ink}>
        update push
      </text>
      <text x="30" y="424" fontSize="10.5" fontFamily={mono} fill={quiet}>
        z ← z − lr·grad
      </text>

      {/* " time": large downward arrow */}
      <line x1={cx(0)} y1={r4Mid - 28} x2={cx(0)} y2={r4Mid + 8} stroke={cat2} strokeWidth="2.8" markerEnd="url(#c2305-down)" />
      <text x={cx(0)} y={r4Mid + 23} textAnchor="middle" fontSize="9.5" fontFamily={mono} fontWeight="600" fill={ink}>
        pushed down
      </text>
      <text x={cx(0)} y={r4Mid + 35} textAnchor="middle" fontSize="9.5" fontFamily={mono} fill={quiet}>
        by p = 0.7067
      </text>

      {/* " day": large upward arrow */}
      <line x1={cx(1)} y1={r4Mid + 10} x2={cx(1)} y2={r4Mid - 26} stroke={accent} strokeWidth="3.2" markerEnd="url(#c2305-up)" />
      <text x={cx(1)} y={r4Mid + 23} textAnchor="middle" fontSize="9.5" fontFamily={mono} fontWeight="700" fill={ink}>
        pulled up by
      </text>
      <text x={cx(1)} y={r4Mid + 35} textAnchor="middle" fontSize="9.5" fontFamily={mono} fontWeight="700" fill={ink}>
        1 − p = 0.8423
      </text>

      {/* " sunny", " little", " banana": small downward arrows */}
      {[
        { i: 2, len: 18, lbl: '↓ 0.0956' },
        { i: 3, len: 13, lbl: '↓ 0.0352' },
        { i: 4, len: 9, lbl: '↓ 0.0048' },
      ].map(({ i, len, lbl }) => (
        <g key={`upd-${i}`}>
          <line
            x1={cx(i)}
            y1={r4Mid - 10 - len / 2}
            x2={cx(i)}
            y2={r4Mid - 10 + len / 2 + 4}
            stroke={cat2}
            strokeWidth="1.8"
            markerEnd="url(#c2305-down)"
          />
          <text x={cx(i)} y={r4Mid + 23} textAnchor="middle" fontSize="9.5" fontFamily={mono} fill={quiet}>
            {lbl}
          </text>
        </g>
      ))}

      {/* Footnotes inside figure */}
      <text x="20" y="474" fontSize="11" fontWeight="600" fill={ink}>
        the five gradient values sum to 0 (+0.7067 − 0.8423 + 0.0956 + 0.0352 + 0.0048 = 0)
      </text>
      <text x="20" y="489" fontSize="11" fill={quiet}>
        at step zero (V = 50,257): −0.99998 on the right token, +0.00002 on each wrong token
      </text>
    </svg>
  );
}
