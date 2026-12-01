// Ch 7.3, part 3: accuracy of four models with 95 % bootstrap intervals. Every number comes from
// ch-7-3-05.props.json (data/make-props.py, from mc-accuracy.csv: format plain, per-byte rule, block all; block S
// for the Vol 3 GPT).
import { C, grp, pct1, linScale, Marker, halo } from './kit.jsx';

export default function Ch7305Accuracy({ rows = [], chance, draws }) {
  const { edge, grid, accent, cat2, cat3, ink, quiet } = C;
  const X = linScale(0, 1, 272, 642);
  const top = 82;
  const bot = 330;
  const rowY = (i) => 124 + i * 62;
  const style = {
    gpt: { shape: 'square', filled: true, stroke: cat3 },
    q05: { shape: 'triangle', filled: true, stroke: cat2 },
    q15: { shape: 'circle', filled: true, stroke: accent },
    q15n: { shape: 'circle', filled: false, stroke: accent },
  };
  const q15 = rows.find((r) => r.id === 'q15') || { correct: 0, items: 0 };
  const label = (r) => `${pct1(r.accuracy)} % [${pct1(r.lo)}, ${pct1(r.hi)}]`;

  return (
    <svg
      viewBox="0 0 760 408"
      role="img"
      aria-label={`Accuracy on the lab's multiple-choice questions with 95 percent bootstrap intervals: ${rows.map((r) => `${r.name} ${r.variant}, ${r.correct} of ${r.items} right, ${label(r)} percent`).join('; ')}. Chance on four options is ${pct1(chance)} percent. The 16-bit and 4-bit rows are identical, the same ${q15.correct} of ${q15.items}, and no item differs`}
      fontSize="13"
    >
      <text x="20" y="24" fontSize="15" fontWeight="600" fill={ink}>
        Accuracy of four models, with 95 % intervals
      </text>

      {[0, 0.2, 0.4, 0.6, 0.8, 1].map((t) => (
        <g key={t}>
          <line x1={X(t)} y1={top} x2={X(t)} y2={bot} stroke={grid} strokeWidth="1" />
          <text x={X(t)} y={bot + 17} textAnchor="middle" fontSize="11.5" fill={quiet}>{`${Math.round(t * 100)} %`}</text>
        </g>
      ))}
      <rect x={X(0)} y={top} width={X(1) - X(0)} height={bot - top} fill="none" stroke={edge} strokeWidth="1.15" />
      <text x={(X(0) + X(1)) / 2} y={bot + 38} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>accuracy (share of questions right)</text>

      {/* chance */}
      <line x1={X(chance)} y1={top - 6} x2={X(chance)} y2={bot} stroke={ink} strokeWidth="1.4" strokeDasharray="5 3.5" />
      <text x={X(chance)} y={top - 11} textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>{`chance (four options), ${pct1(chance)} %`}</text>

      <text x="668" y={top - 11} fontSize="11.5" fontWeight="600" fill={ink}>items</text>

      {rows.map((r, i) => {
        const y = rowY(i);
        const st = style[r.id];
        return (
          <g key={r.id}>
            <text x="20" y={y - 2} fontSize="12.5" fontWeight="700" fill={ink}>{r.name}</text>
            <text x="20" y={y + 14} fontSize="12" fill={quiet}>{r.variant}</text>
            <line x1={X(r.lo)} y1={y} x2={X(r.hi)} y2={y} stroke={ink} strokeWidth="2" />
            <line x1={X(r.lo)} y1={y - 6} x2={X(r.lo)} y2={y + 6} stroke={ink} strokeWidth="2" />
            <line x1={X(r.hi)} y1={y - 6} x2={X(r.hi)} y2={y + 6} stroke={ink} strokeWidth="2" />
            <Marker shape={st.shape} filled={st.filled} cx={X(r.accuracy)} cy={y} r={st.shape === 'circle' ? 6 : 5.5} stroke={st.stroke} sw={2} />
            <text x={Math.min(X(r.accuracy), 590)} y={y - 14} textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink} {...halo}>{label(r)}</text>
            <text x="668" y={y + 4} fontSize="12" fill={ink}>{`n = ${grp(r.items)}`}</text>
          </g>
        );
      })}

      {/* the identical pair */}
      <path d={`M541 ${rowY(2)}H534V${rowY(3)}H541`} fill="none" stroke={ink} strokeWidth="1.4" />
      <text x="527" y={(rowY(2) + rowY(3)) / 2 - 8} textAnchor="end" fontSize="11.5" fill={ink}>16-bit and 4-bit:</text>
      <text x="527" y={(rowY(2) + rowY(3)) / 2 + 6} textAnchor="end" fontSize="11.5" fill={ink}>{`the same ${q15.correct} of ${q15.items},`}</text>
      <text x="527" y={(rowY(2) + rowY(3)) / 2 + 20} textAnchor="end" fontSize="11.5" fill={ink}>no item differs</text>

      <text x="20" y="396" fontSize="11.5" fill={quiet}>{`${q15.items} questions written for the book; per-byte rule; bootstrap ${grp(draws)} resamples; RTX 3060; Lab 7.3`}</text>
    </svg>
  );
}
