// The logit lens on one sentence. Reads ch-3-4-07.props.json (data/make-props.py, from
// data/lab-3-4-inside/logit-lens-sentences.json and logit-lens-by-layer.csv). No measured number or token is typed here.
import { C, mono, Lines } from './kit-3-4.jsx';

export default function Ch3407LogitLens({ sentence = '', places = [], rows = [], lensLoss = [], top1True = [], embeddingIsInput = '' }) {
  const { edge, accent, ink, quiet, bg, tint, border } = C;

  const labelW = 150;
  const gx = 20 + labelW;
  const cw = 110;
  const gap = 4;
  const rh = 36;
  const hy = 112; // column headers (baseline)
  const gy = 122; // first row top
  const colX = (k) => gx + k * (cw + gap);
  const rowY = (i) => gy + i * (rh + gap);
  const gridBottom = rowY(rows.length - 1) + rh;

  const stripY = gridBottom + 66;
  const H = stripY + 2 * 30 + 52;

  // A token with its leading space shown as a faint middle dot.
  const Tok = ({ t, x, y, fill, weight, size = 13.5, anchor = 'middle' }) => {
    const lead = t.startsWith(' ');
    return (
      <text x={x} y={y} textAnchor={anchor} fontSize={size} fontFamily={mono} fontWeight={weight} fill={fill}>
        {lead && <tspan opacity="0.45">{'·'}</tspan>}
        {lead ? t.slice(1) : t}
      </text>
    );
  };

  const last = places.length - 1;
  const cell = (c, k) => {
    if (c.hit) return { fill: accent, stroke: accent, text: bg, weight: 700 };
    if (k === 0) return { fill: bg, stroke: border, text: quiet, weight: 400 };
    return { fill: tint, stroke: tint, text: ink, weight: 400 };
  };

  return (
    <svg
      viewBox={`0 0 760 ${H}`}
      role="img"
      aria-label={`The logit lens on the sentence ${sentence} at ${rows.length} positions (${rows[0] ? rows[0].position : ''} to ${rows.length ? rows[rows.length - 1].position : ''}), read from the embedding and after each of four blocks. ${rows
        .map((r) => `Input ${r.input.trim()}: ${r.cells.map((c) => c.tok.trim() || c.tok).join(', ')}`)
        .join('. ')}. Cells in black are the true next token. The embedding column just repeats the input token (${embeddingIsInput} of positions). The lens loss per place is ${lensLoss.join(', ')}, and the share of positions where the top-1 is the true next token is ${top1True.join(', ')}. After block 4 the lens is the model.`}
      fontSize="13"
    >
      <title>The logit lens on one sentence</title>

      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        What the model would predict if it stopped after each layer
      </text>
      <text x="20" y="50" fontSize="13" fill={ink} fontStyle="italic">
        {sentence}
      </text>

      {/* key */}
      <g fontSize="11.5">
        <rect x="20" y="62" width="16" height="12" rx="2" fill={accent} />
        <text x="42" y="72" fill={ink}>
          top-1 is the true next token
        </text>
        <rect x="226" y="62" width="16" height="12" rx="2" fill={tint} />
        <text x="248" y="72" fill={ink}>
          any other token
        </text>
        <rect x="372" y="62" width="16" height="12" rx="2" fill={bg} stroke={border} strokeWidth="1" />
        <text x="394" y="72" fill={ink}>
          the embedding column
        </text>
        <text x="540" y="72" fill={ink}>
          <tspan opacity="0.45" fontFamily={mono}>
            {'·'}
          </tspan>
          {' marks a leading space in the token'}
        </text>
      </g>

      {/* headers */}
      <text x="20" y={hy} fontSize="12" fontWeight="700" fill={ink}>
        position, input token
      </text>
      {places.map((p, k) => (
        <text key={p} x={colX(k) + cw / 2} y={hy} textAnchor="middle" fontSize="12.5" fontWeight="700" fill={k === 0 ? quiet : ink}>
          {p}
        </text>
      ))}

      {/* rows */}
      {rows.map((r, i) => (
        <g key={r.position}>
          <text x="20" y={rowY(i) + rh / 2 + 4} fontSize="11.5" fill={quiet}>
            {`pos ${r.position}`}
          </text>
          <Tok t={r.input} x={76} y={rowY(i) + rh / 2 + 5} fill={ink} weight={700} anchor="start" />
          {r.cells.map((c, k) => {
            const st = cell(c, k);
            return (
              <g key={k}>
                <rect x={colX(k)} y={rowY(i)} width={cw} height={rh} rx="5" fill={st.fill} stroke={st.stroke} strokeWidth="1" />
                <Tok t={c.tok} x={colX(k) + cw / 2} y={rowY(i) + rh / 2 + 5} fill={st.text} weight={st.weight} />
              </g>
            );
          })}
        </g>
      ))}

      {/* note under the embedding column */}
      <Lines x={colX(0) + cw / 2} y={gridBottom + 16} anchor="middle" lines={['top-1 = the input token', `in ${embeddingIsInput} of positions`]} size="11.5" fill={quiet} lh="14" />

      <text x={colX(last) + cw} y={gridBottom + 16} textAnchor="end" fontSize="11.5" fill={quiet}>
        {`pos ${rows[rows.length - 1].position}: the sentence ends here, so no cell is the true next token`}
      </text>

      {/* strip */}
      <line x1="20" y1={stripY - 14} x2="740" y2={stripY - 14} stroke={border} strokeWidth="1" />
      <text x="20" y={stripY + 14} fontSize="12" fontWeight="700" fill={ink}>
        lens loss
      </text>
      <text x="20" y={stripY + 44} fontSize="12" fontWeight="700" fill={ink}>
        top-1 = true next
      </text>
      {places.map((p, k) => (
        <g key={p}>
          <rect x={colX(k)} y={stripY} width={cw} height="26" rx="4" fill={k === last ? tint : bg} stroke={k === last ? edge : border} strokeWidth="1" />
          <text x={colX(k) + cw / 2} y={stripY + 18} textAnchor="middle" fontSize="12.5" fontFamily={mono} fill={k === 0 ? quiet : ink} fontWeight={k === last ? 700 : 400}>
            {lensLoss[k]}
          </text>
          <rect x={colX(k)} y={stripY + 30} width={cw} height="26" rx="4" fill={k === last ? tint : bg} stroke={border} strokeWidth="1" />
          <text x={colX(k) + cw / 2} y={stripY + 48} textAnchor="middle" fontSize="12.5" fontFamily={mono} fill={k === 0 ? quiet : ink} fontWeight={k === last ? 700 : 400}>
            {top1True[k]}
          </text>
        </g>
      ))}

      <text x="20" y={H - 16} fontSize="12.5" fontWeight="600" fill={ink}>
        after block 4 the lens IS the model
      </text>
      <text x="740" y={H - 16} textAnchor="end" fontSize="11.5" fill={quiet}>
        {`strip: mean over all validation positions, not this sentence`}
      </text>
    </svg>
  );
}
