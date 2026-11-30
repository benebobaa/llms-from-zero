// Ch 6.3, part 7: one round of speculative decoding. Schematic: the example tokens and the widths are illustrative; the
// formula values (alpha 0.7, k 4, c 0.3) are the chapter's worked example and are computed here.
import { C, ArrowDefs, mono, HatchDef } from './kit.jsx';

export default function Ch6309SpecRound() {
  const { edge, accent, cat3, cat4, ink, quiet, bg, tint, surface } = C;
  const W = 760;
  const H = 566;

  const alpha = 0.7;
  const k = 4;
  const c = 0.3;
  const E = (1 - alpha ** (k + 1)) / (1 - alpha);
  const S = E / (c * k + 1);

  const x0 = 150;
  const T = 120; // one target pass, in px
  const dw = c * T; // one draft step
  const drafts = ['cat', 'sat', 'on', 'the'];
  const target = ['cat', 'sat', 'in', 'a', 'mat'];
  const boxX = x0 + k * dw;
  const cell = 64;
  const pitch = 70;
  const cX = (i) => x0 + i * pitch;

  const Check = ({ x, y }) => <polyline points={`${x},${y} ${x + 4},${y + 5} ${x + 12},${y - 7}`} fill="none" stroke={ink} strokeWidth="2.4" />;
  const Cross = ({ x, y }) => (
    <g>
      <line x1={x} y1={y - 6} x2={x + 11} y2={y + 5} stroke={ink} strokeWidth="2.4" />
      <line x1={x + 11} y1={y - 6} x2={x} y2={y + 5} stroke={ink} strokeWidth="2.4" />
    </g>
  );

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`One round of speculative decoding, drawn with k = ${k} and a draft step ${c} of a target step. The draft model (0.5 B) takes ${k} cheap steps, d1 to d4. The target model (1.5 B) then runs one pass over the last token and d1 to d4 and returns its own choice at each of the five positions. Compared left to right: d1 and d2 match, d3 differs, so the round emits d1, d2 and the target's own token at the position of d3: three tokens from one pass, and d4 is dropped. Plain decoding needs three steps for the same three tokens, each as long as the pass. With alpha ${alpha} and k = ${k}, E = (1 - alpha^(k+1)) / (1 - alpha) = ${E.toFixed(2)} tokens per round; with c = ${c}, S = E t_target / (k t_draft + t_verify) = ${S.toFixed(2)}. Both models forget the rejected drafts. The example tokens are schematic`}
      fontSize="13"
    >
      <ArrowDefs />
      <defs>
        <HatchDef id="c63-09-hatch" size={6} width={1} />
      </defs>
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        k cheap draft steps, one verification pass, keep the longest agreeing prefix
      </text>

      {/* lanes */}
      <text x="20" y="50" fontSize="12.5" fontWeight="600" fill={ink}>one round (schematic; example tokens, widths drawn to c = 0.3)</text>
      <text x="20" y="108" fontSize="12.5" fontWeight="700" fill={ink}>draft (0.5 B)</text>
      <text x="20" y="123" fontSize="11.5" fill={quiet}>one cheap step each</text>
      {drafts.map((t, i) => (
        <g key={i}>
          <text x={x0 + i * dw + dw / 2} y="82" textAnchor="middle" fontSize="11.5" fill={ink}>{t}</text>
          <rect x={x0 + i * dw} y="88" width={dw - 2} height="34" fill={cat4} stroke={ink} strokeWidth="1.3" />
          <text x={x0 + i * dw + (dw - 2) / 2} y="109" textAnchor="middle" fontSize="12" fontWeight="700" fill={ink}>{`d${i + 1}`}</text>
        </g>
      ))}
      <text x="20" y="172" fontSize="12.5" fontWeight="700" fill={ink}>target (1.5 B)</text>
      <text x="20" y="187" fontSize="11.5" fill={quiet}>one pass, five outputs</text>
      <rect x={boxX} y="134" width={T} height="74" rx="4" fill={surface} stroke={accent} strokeWidth="2" />
      <text x={boxX + T / 2} y="162" textAnchor="middle" fontSize="12" fontWeight="700" fill={ink}>one pass over</text>
      <text x={boxX + T / 2} y="178" textAnchor="middle" fontSize="11.5" fill={ink}>[last, d1, d2,</text>
      <text x={boxX + T / 2} y="193" textAnchor="middle" fontSize="11.5" fill={ink}>d3, d4]</text>
      {target.map((t, i) => {
        const tx = boxX + (i + 0.5) * (T / 5);
        return (
          <g key={i}>
            <line x1={tx} y1="208" x2={tx} y2="220" stroke={ink} strokeWidth="1.6" />
            <text x={tx} y="233" textAnchor="middle" fontSize="11.5" fill={ink}>{t}</text>
          </g>
        );
      })}
      <text x={x0 - 6} y="226" fontSize="11.5" fill={quiet}>ticks: the target's own</text>
      <text x={x0 - 6} y="240" fontSize="11.5" fill={quiet}>choice at each position</text>
      <line x1={x0} y1="256" x2="486" y2="256" stroke={edge} strokeWidth="1.3" markerEnd="url(#arrow)" />
      <text x="494" y="260" fontSize="11.5" fill={quiet}>time</text>

      {/* formula box */}
      <rect x="530" y="58" width="214" height="196" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
      <text x="542" y="78" fontSize="12.5" fontWeight="700" fill={ink}>what sets the gain</text>
      <text x="542" y="100" fontSize="11.5" fill={ink} fontFamily={mono}>E = (1 - α^(k+1)) / (1 - α)</text>
      <text x="542" y="120" fontSize="11.5" fill={ink} fontFamily={mono}>S = E t_target /</text>
      <text x="542" y="135" fontSize="11.5" fill={ink} fontFamily={mono}>{'    (k t_draft + t_verify)'}</text>
      <text x="542" y="155" fontSize="11.5" fill={quiet}>c = t_draft / t_target</text>
      <text x="542" y="181" fontSize="12" fontWeight="700" fill={ink}>{`worked: α = ${alpha}, k = ${k}`}</text>
      <text x="542" y="198" fontSize="12" fill={ink}>{`E = ${E.toFixed(2)} tokens per round`}</text>
      <text x="542" y="215" fontSize="12" fill={ink}>{`c = ${c}: S = ${S.toFixed(2)}`}</text>
      <text x="542" y="236" fontSize="11.5" fill={quiet}>{`(${E.toFixed(2)} / (${c} x ${k} + 1))`}</text>

      {/* comparison */}
      <text x="20" y="284" fontSize="12.5" fontWeight="600" fill={ink}>compare, left to right</text>
      <text x="20" y="312" fontSize="12" fontWeight="700" fill={ink}>draft</text>
      <text x="20" y="372" fontSize="12" fontWeight="700" fill={ink}>target's choice</text>
      {drafts.map((t, i) => {
        const dropped = i === 3;
        return (
          <g key={i}>
            <rect x={cX(i)} y="296" width={cell} height="24" fill={dropped ? 'url(#c63-09-hatch)' : tint} stroke={ink} strokeWidth="1.3" strokeDasharray={dropped ? '4 2.5' : undefined} />
            <text x={cX(i) + cell / 2} y="313" textAnchor="middle" fontSize="12" fontWeight="700" fill={ink} stroke={dropped ? bg : 'none'} strokeWidth={dropped ? 3.5 : 0} paintOrder="stroke">{`d${i + 1} ${t}`}</text>
          </g>
        );
      })}
      {target.map((t, i) => {
        const dropped = i >= 3;
        const differ = i === 2;
        return (
          <g key={i}>
            <rect x={cX(i)} y="356" width={cell} height="24" fill={dropped ? 'url(#c63-09-hatch)' : differ ? cat4 : tint} stroke={ink} strokeWidth="1.3" strokeDasharray={dropped ? '4 2.5' : undefined} />
            <text x={cX(i) + cell / 2} y="373" textAnchor="middle" fontSize="12" fontWeight="700" fill={ink} stroke={dropped ? bg : 'none'} strokeWidth={dropped ? 3.5 : 0} paintOrder="stroke">{t}</text>
          </g>
        );
      })}
      {[0, 1, 2].map((i) => (
        <g key={i}>
          <line x1={cX(i) + cell / 2} y1="320" x2={cX(i) + cell / 2} y2="356" stroke={edge} strokeWidth="1" strokeDasharray="2 3" />
          <rect x={cX(i) + 2} y="328" width={cell - 4} height="20" fill={bg} />
          {i < 2 ? <Check x={cX(i) + 6} y={338} /> : <Cross x={cX(i) + 6} y={338} />}
          <text x={cX(i) + 23} y="342" fontSize="11.5" fontWeight="700" fill={ink}>{i < 2 ? 'match' : 'differs'}</text>
        </g>
      ))}
      <text x={cX(3) + cell / 2} y="342" textAnchor="middle" fontSize="11.5" fill={quiet}>dropped</text>
      <rect x="20" y="392" width="486" height="46" rx="8" fill={tint} stroke={ink} strokeWidth="1.3" />
      <text x="32" y="411" fontSize="12.5" fontWeight="700" fill={ink}>emitted: d1, d2, and the target's token at d3</text>
      <text x="32" y="428" fontSize="12.5" fontWeight="700" fill={ink}>= 3 tokens from one pass; d4 is dropped</text>
      <rect x="530" y="322" width="22" height="14" fill="url(#c63-09-hatch)" stroke={ink} strokeWidth="1.2" strokeDasharray="4 2.5" />
      <text x="560" y="334" fontSize="11.5" fill={quiet}>hatched: not used</text>

      {/* note */}
      <text x="20" y="460" fontSize="11.5" fill={ink}>the caches forget the rejected drafts (both models)</text>
      <path d="M96 450 V440" fill="none" stroke={edge} strokeWidth="1.3" markerEnd="url(#arrow)" />

      {/* plain decoding */}
      <text x="20" y="494" fontSize="12.5" fontWeight="700" fill={ink}>plain decoding</text>
      <text x="20" y="509" fontSize="11.5" fill={quiet}>same 3 tokens</text>
      {[0, 1, 2].map((i) => (
        <g key={i}>
          <rect x={x0 + i * T} y="480" width={T - 2} height="34" fill={bg} stroke={ink} strokeWidth="1.3" />
          <text x={x0 + i * T + (T - 2) / 2} y="502" textAnchor="middle" fontSize="12" fill={ink}>one step</text>
        </g>
      ))}
      <line x1={boxX + T} y1="440" x2={boxX + T} y2="522" stroke={ink} strokeWidth="1.5" strokeDasharray="5 3" />
      <text x={boxX + T + 6} y="450" fontSize="11.5" fill={ink}>the round above ends here:</text>
      <text x={boxX + T + 6} y="465" fontSize="11.5" fill={ink}>{`${(c * k + 1).toFixed(1)} steps, not 3`}</text>
      <text x="20" y="544" fontSize="11.5" fill={quiet}>{`c = draft step / target step = ${c} (the worked example); a real draft is usually dearer, see part 8`}</text>
    </svg>
  );
}
