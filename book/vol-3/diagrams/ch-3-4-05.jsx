// What each head does to the loss when removed, next to how striking its pattern is. Reads ch-3-4-05.props.json
// (data/make-props.py, from data/lab-3-4-inside/heads.csv and induction-ablation.csv). No measured number is typed here.
import { C, halo, mono, Lines, Marker } from './kit-3-4.jsx';

export default function Ch3405AblationVsPattern({ baseline = '', rows = [], rankCorrelations = {}, nHeads = 0 }) {
  const { edge, grid, accent, ink, quiet, bg, cat3, cat4 } = C;

  const rowH = 22;
  const top = 112;
  const bottom = top + rows.length * rowH;
  const rowY = (i) => top + i * rowH + rowH / 2;

  // left panel: loss rise
  const lx0 = 70;
  const lw = 300;
  const maxDelta = Math.max(...rows.map((r) => Math.max(r.deltaZero, r.deltaMean)), 0);
  const lMax = Math.ceil(maxDelta * 4) / 4 + 0.1;
  const LX = (v) => lx0 + (v / lMax) * lw;
  const lTicks = [0, 0.25, 0.5, 0.75, 1].filter((t) => t <= lMax);

  // right panel: sharpness
  const rx0 = 450;
  const rw = 200;
  const RX = (v) => rx0 + v * rw;
  const rTicks = [0, 0.25, 0.5, 0.75, 1];

  const row = (id) => rows.findIndex((r) => r.id === id);
  const iFlat = row('L0H2');
  const iName = row('L1H0');
  const iSharp = row('L1H2');

  const rc = rankCorrelations;

  return (
    <svg
      viewBox="0 0 760 566"
      role="img"
      aria-label={`Sixteen heads sorted by the rise in validation loss when the head is zeroed (baseline loss ${baseline}). Head L0H2 is far above the rest at ${rows[0] ? rows[0].deltaZeroLabel : ''}, yet it is the flattest head (sharpness ${rows[0] ? rows[0].sharpLabel : ''}). L1H0, the largest name score (${iName >= 0 ? rows[iName].nameLabel : ''} times uniform), costs ${iName >= 0 ? rows[iName].deltaZeroLabel : ''}. L1H2, the sharpest head and a previous-token head (sharpness ${iSharp >= 0 ? rows[iSharp].sharpLabel : ''}), costs ${iSharp >= 0 ? rows[iSharp].deltaZeroLabel : ''}. Open circles mark mean-ablation, which agrees with zeroing for 15 of the heads. Rank correlations of pattern score with damage over ${nHeads} heads: previous-token ${rc.prev}, name ${rc.name}, induction ${rc.induction}, sharpness ${rc.sharpness}. Where a head looks does not rank the heads.`}
      fontSize="13"
    >
      <title>Where a head looks does not rank the heads</title>
      <defs>
        <marker id="c3405-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M0 0L10 5L0 10z" fill={ink} />
        </marker>
      </defs>

      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Where a head looks does not rank the heads
      </text>

      {/* panel titles */}
      <text x={lx0} y="56" fontSize="13" fontWeight="700" fill={ink}>
        loss rise when the head is removed
      </text>
      <g>
        <rect x={lx0} y="66" width="22" height="9" fill={cat4} stroke={edge} strokeWidth="0.8" />
        <text x={lx0 + 28} y="75" fontSize="11.5" fill={quiet}>
          zeroed
        </text>
        <Marker shape="circle" filled={false} cx={lx0 + 88} cy="70.5" r="4" stroke={ink} sw="1.5" />
        <text x={lx0 + 98} y="75" fontSize="11.5" fill={quiet}>
          mean-ablated
        </text>
        <text x={lx0 + 190} y="75" fontSize="11.5" fill={quiet}>
          {`(baseline loss ${baseline})`}
        </text>
      </g>
      <text x={rx0} y="56" fontSize="13" fontWeight="700" fill={ink}>
        sharpness of its pattern
      </text>
      <text x={rx0} y="75" fontSize="11.5" fill={quiet}>
        {'1 − entropy ratio: 0 = flat, 1 = sharp'}
      </text>

      {/* gridlines */}
      {lTicks.map((t) => (
        <g key={`l${t}`}>
          <line x1={LX(t)} y1={top - 4} x2={LX(t)} y2={bottom} stroke={grid} strokeWidth="1" />
          <text x={LX(t)} y={bottom + 16} textAnchor="middle" fontSize="11.5" fill={quiet}>
            {t === 0 ? '0' : `+${t}`}
          </text>
        </g>
      ))}
      {rTicks.map((t) => (
        <g key={`r${t}`}>
          <line x1={RX(t)} y1={top - 4} x2={RX(t)} y2={bottom} stroke={grid} strokeWidth="1" />
          <text x={RX(t)} y={bottom + 16} textAnchor="middle" fontSize="11.5" fill={quiet}>
            {t}
          </text>
        </g>
      ))}
      <text x={lx0 + lw / 2} y={bottom + 34} textAnchor="middle" fontSize="12" fill={ink}>
        rise in validation loss (nats)
      </text>
      <text x={rx0 + rw / 2} y={bottom + 34} textAnchor="middle" fontSize="12" fill={ink}>
        sharpness
      </text>
      <line x1={lx0} y1={top - 4} x2={lx0} y2={bottom} stroke={edge} strokeWidth="1.2" />
      <line x1={rx0} y1={top - 4} x2={rx0} y2={bottom} stroke={edge} strokeWidth="1.2" />

      {rows.map((r, i) => {
        const y = rowY(i);
        const hot = r.id === 'L0H2';
        const bold = ['L0H2', 'L1H0', 'L1H2'].includes(r.id);
        return (
          <g key={r.id}>
            <text x="58" y={y + 4} textAnchor="end" fontSize="12" fontFamily={mono} fontWeight={bold ? 700 : 400} fill={ink}>
              {r.id}
            </text>
            {/* left: bar + open circle */}
            <rect x={lx0} y={y - 6} width={Math.max(1, LX(r.deltaZero) - lx0)} height="12" fill={hot ? accent : cat4} stroke={hot ? accent : edge} strokeWidth="0.8" />
            <Marker shape="circle" filled={false} cx={LX(r.deltaMean)} cy={y} r="3.8" stroke={ink} sw="1.5" />
            {/* right: dot */}
            <Marker shape="circle" filled cx={RX(r.sharp)} cy={y} r={hot ? 5 : 3.8} stroke={hot ? accent : cat3} sw="1.5" />
            {bold && (
              <text x={RX(r.sharp) + 10} y={y + 4} fontSize="12" fontWeight="700" fill={ink} fontFamily={mono}>
                {`${r.id} ${r.sharpLabel}`}
              </text>
            )}
          </g>
        );
      })}

      {/* value labels and annotations on the left panel */}
      {iFlat >= 0 && (
        <g>
          <text x={LX(rows[iFlat].deltaMean) + 9} y={rowY(iFlat) + 4} fontSize="12" fontWeight="700" fill={ink} fontFamily={mono}>
            {rows[iFlat].deltaZeroLabel}
          </text>
          <text x={lx0 + 96} y={rowY(iFlat + 1) + 5} fontSize="12" fill={ink}>
            flattest head, biggest effect
          </text>
          <path
            d={`M ${LX(rows[iFlat].deltaZero) - 10} ${rowY(iFlat + 1) + 1} V ${rowY(iFlat) + 9}`}
            fill="none"
            stroke={ink}
            strokeWidth="1.3"
            markerEnd="url(#c3405-arrow)"
          />
        </g>
      )}
      {iName >= 0 && (
        <g>
          <text x={LX(rows[iName].deltaMean) + 10} y={rowY(iName) + 4} fontSize="12" fill={ink}>
            <tspan fontWeight="700" fontFamily={mono}>
              {rows[iName].deltaZeroLabel}
            </tspan>
            <tspan dx="8">{`largest name score (${rows[iName].nameLabel}x)`}</tspan>
          </text>
        </g>
      )}
      {iSharp >= 0 && (
        <g>
          <text x={LX(rows[iSharp].deltaMean) + 10} y={rowY(iSharp) + 4} fontSize="12" fill={ink}>
            <tspan fontWeight="700" fontFamily={mono}>
              {rows[iSharp].deltaZeroLabel}
            </tspan>
            <tspan dx="8">sharpest, previous-token</tspan>
          </text>
        </g>
      )}

      {/* footer */}
      <Lines
        x="20"
        y={bottom + 62}
        lines={[
          'rank correlations of pattern score with damage:',
          `previous-token ${rc.prev}, name ${rc.name}, induction ${rc.induction}, sharpness ${rc.sharpness} (${nHeads} heads)`,
        ]}
        size="12"
        fill={quiet}
        lh="16"
      />
    </svg>
  );
}
