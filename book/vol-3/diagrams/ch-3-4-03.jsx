// The induction circuit in two steps. A schematic on an example sentence; no measured numbers.
import { C, halo, wrap, Lines } from './kit-3-4.jsx';

export default function Ch3403InductionCircuit() {
  const { edge, accent, ink, quiet, faint, bg, surface, cat3 } = C;

  // Tokens of the example; the second "Tim" and the target "kicked" are the highlighted ones.
  const toks = ['Tim', 'kicked', 'the', 'ball', '.', 'Later', ',', 'Tim'];
  const before = ['…', 'Tim', 'kicked', 'the', 'ball', '.', 'Later', ','];
  const pitch = 63;
  const tw = 60;
  const x0 = 46;
  const tx = (i) => x0 + i * pitch;
  const cx = (i) => tx(i) + tw / 2;
  const tokY = 270;
  const tokH = 30;
  const KICK = 1;
  const TIM2 = 7;

  const bandX = 20;
  const bandW = 548;

  // layer 2 band
  const b2Y = 100;
  const b2H = 150;
  // layer 1 band
  const b1Y = 340;
  const b1H = 116;
  const arrowY = 382;
  const noteY = 396;

  const outX = cx(TIM2) - 66;
  const outW = 132;

  const legend = [
    '1. A previous-token head (early layer) writes at each position a note: the token before me.',
    '2. An induction head (later layer) at the second Tim searches for the note: before me was Tim.',
    '3. copy the token at that position',
  ];

  return (
    <svg
      viewBox="0 0 760 500"
      role="img"
      aria-label="The induction circuit on the text: Tim kicked the ball. Later, Tim. In an early layer a previous-token head writes at every position a note with the token before it; the note at kicked says before me: Tim. In a later layer an induction head at the second Tim forms the query find the position whose note says before me was Tim, attends back to kicked, and copies kicked into the output, so the model predicts kicked. In this model the effect is weak (Ch 3.4 part 2, measured)."
      fontSize="13"
    >
      <title>The induction circuit: a previous-token head, then an induction head that copies</title>
      <defs>
        <marker id="c3403-grey" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
        <marker id="c3403-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
      </defs>

      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        The induction circuit: two heads in two layers
      </text>

      {/* output */}
      <rect x={outX} y="40" width={outW} height="34" rx="8" fill={accent} stroke={accent} strokeWidth="1.5" />
      <text x={outX + outW / 2} y="62" textAnchor="middle" fontSize="14" fontWeight="700" fill={bg}>
        predict: kicked
      </text>

      {/* layer 2 band */}
      <rect x={bandX} y={b2Y} width={bandW} height={b2H} rx="10" fill={surface} stroke={cat3} strokeWidth="1.2" strokeDasharray="5 3.5" />
      <text x="32" y={b2Y + 20} fontSize="13" fontWeight="700" fill={ink}>
        layer 2
      </text>
      <text x="32" y={b2Y + 35} fontSize="12" fill={quiet}>
        (later layer)
      </text>

      {/* attention arc from the second Tim back to kicked, with the induction head sitting on it */}
      <path
        d={`M ${cx(TIM2) - 14} ${tokY - 2} Q ${(cx(TIM2) + cx(KICK)) / 2} 62 ${cx(KICK) + 16} ${tokY - 2}`}
        fill="none"
        stroke={accent}
        strokeWidth="2.4"
        markerEnd="url(#c3403-dark)"
      />
      <rect x={(cx(TIM2) + cx(KICK)) / 2 - 62} y="148" width="124" height="30" rx="7" fill={bg} stroke={accent} strokeWidth="1.8" />
      <text x={(cx(TIM2) + cx(KICK)) / 2} y="168" textAnchor="middle" fontSize="13" fontWeight="700" fill={ink}>
        induction head
      </text>
      <text x={(cx(TIM2) + cx(KICK)) / 2} y="202" textAnchor="middle" fontSize="12" fill={ink} style={halo}>
        attends back to kicked
      </text>

      {/* query arrow */}
      <path d={`M ${cx(TIM2) + 12} ${tokY - 2} V 163 H ${(cx(TIM2) + cx(KICK)) / 2 + 64}`} fill="none" stroke={ink} strokeWidth="1.6" markerEnd="url(#c3403-grey)" />
      <Lines x={cx(TIM2) + 6} y="112" anchor="end" lines={['query: find the position whose', 'note says: before me was Tim']} size="12" fill={ink} style="italic" />

      {/* copy arrow: kicked -> output */}
      <path d={`M ${cx(KICK) - 14} ${tokY - 2} V 57 H ${outX - 2}`} fill="none" stroke={accent} strokeWidth="2" strokeDasharray="7 4" markerEnd="url(#c3403-dark)" />
      <text x="190" y="50" fontSize="12" fill={ink} fontWeight="600">
        copy the token at that position
      </text>

      {/* tokens */}
      <text x="20" y={tokY + 20} fontSize="14" fill={quiet}>
        {'…'}
      </text>
      {toks.map((t, i) => {
        const hot = i === KICK || i === TIM2;
        return (
          <g key={i}>
            <rect x={tx(i)} y={tokY} width={tw} height={tokH} rx="6" fill={hot ? accent : bg} stroke={hot ? accent : edge} strokeWidth="1.4" />
            <text x={cx(i)} y={tokY + 20} textAnchor="middle" fontSize="14" fontWeight={hot ? 700 : 500} fill={hot ? bg : ink} fontFamily="ui-monospace, Menlo, Consolas, monospace">
              {t}
            </text>
            <text x={cx(i)} y={tokY + tokH + 16} textAnchor="middle" fontSize="11.5" fill={quiet}>
              {i + 1}
            </text>
          </g>
        );
      })}
      <text x={tx(8) + 6} y={tokY + 20} fontSize="14" fill={quiet}>
        {'…'}
      </text>

      {/* layer 1 band */}
      <rect x={bandX} y={b1Y} width={bandW} height={b1H} rx="10" fill={surface} stroke={cat3} strokeWidth="1.2" strokeDasharray="5 3.5" />
      <text x="32" y={b1Y + 18} fontSize="13" fontWeight="700" fill={ink}>
        layer 1
      </text>
      <text x="32" y={b1Y + 33} fontSize="12" fill={quiet}>
        (early layer)
      </text>
      <text x={bandX + bandW / 2 + 40} y={b1Y + 20} textAnchor="middle" fontSize="13" fontWeight="700" fill={ink}>
        previous-token head
      </text>
      {toks.map((t, i) =>
        i === 0 ? null : (
          <line key={i} x1={cx(i) - 6} y1={arrowY} x2={cx(i - 1) + 8} y2={arrowY} stroke={ink} strokeWidth="1.6" markerEnd="url(#c3403-grey)" />
        ),
      )}
      {toks.map((t, i) => {
        const hot = i === KICK;
        return (
          <g key={i}>
            <rect x={tx(i)} y={noteY} width={tw} height="44" rx="5" fill={bg} stroke={hot ? accent : edge} strokeWidth={hot ? 2.4 : 1.1} strokeDasharray={hot ? undefined : '3 2.5'} />
            <text x={cx(i)} y={noteY + 18} textAnchor="middle" fontSize="11.5" fontWeight={hot ? 700 : 400} fill={hot ? ink : quiet}>
              before
            </text>
            <text x={cx(i)} y={noteY + 34} textAnchor="middle" fontSize="11.5" fontWeight={hot ? 700 : 400} fill={hot ? ink : quiet}>
              {`me: ${before[i]}`}
            </text>
          </g>
        );
      })}

      {/* legend */}
      <g>
        {legend.map((t, i) => {
          const lines = wrap(t.slice(3), 23);
          const y = [112, 218, 336][i];
          return (
            <g key={i}>
              <circle cx="604" cy={y - 4} r="10" fill={i === 2 ? accent : bg} stroke={accent} strokeWidth="1.5" />
              <text x="604" y={y} textAnchor="middle" fontSize="12.5" fontWeight="700" fill={i === 2 ? bg : ink}>
                {i + 1}
              </text>
              <Lines x="622" y={y} lines={lines} size="12" fill={ink} lh="15" />
            </g>
          );
        })}
      </g>

      <text x="20" y="488" fontSize="12" fill={quiet}>
        in this model the effect is weak: Ch 3.4 part 2, measured
      </text>
    </svg>
  );
}
