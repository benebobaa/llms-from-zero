// Ch 3.3 at a glance. Every number comes from ch-3-3-01.props.json (data/make-props.py, from
// data/lab-3-3-tinygpt/config.json and the loss CSV); none is typed here.
import { C, mono, grp, Box, Tag, ArrowDefs, halo } from './kit.jsx';

export default function Ch3301AtAGlance({
  V = 0, gpt2Vocab = 0, stories = 0, trainTokens = 0, valTokens = 0, mbSlice = 0,
  L = 0, clip = 0, logV = 0, valLossAll = 0, perplexity = 0, params = 0, elapsedS = 0,
}) {
  const title = 'Ch 3.3 at a glance: text becomes windows of token IDs, a GPT turns them into logits, the loss trains it, and the same model generates text';
  const top = 62;
  const h = 96;
  const bx = [
    { x: 15, w: 98, lines: ['TinyStories', 'text', `first ${mbSlice} MB`, grp(stories), 'stories'] },
    { x: 129, w: 106, lines: ['tokenise', 'GPT-2 BPE,', 'renumbered:', `V = ${grp(V)}`, `of ${grp(gpt2Vocab)}`] },
    { x: 251, w: 108, lines: ['uint16 array', grp(trainTokens), 'train tokens', grp(valTokens), 'val. tokens'] },
    { x: 375, w: 110, lines: ['random windows', '[B, T+1] →', 'input, target'] },
    { x: 501, w: 148, accent: true, lines: [{ t: 'GPT', bold: true, size: 14 }, 'embeddings →', `${L} blocks →`, 'LayerNorm →', 'tied output'] },
    { x: 665, w: 80, lines: ['logits', { t: '[B, T, V]', mono: true }] },
  ];
  const mid = top + h / 2;
  const row2 = 216;
  const row2h = 58;

  return (
    <svg viewBox="0 0 760 440" role="img" aria-label={title} fontSize="12">
      <title>{title}</title>
      <ArrowDefs />
      <defs>
        <marker id="arrow-dash" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={C.accent} />
        </marker>
      </defs>

      <text x="15" y="26" fontSize="15" fontWeight="600" fill={C.ink}>From text to a model that continues text</text>

      {/* top row */}
      {bx.map((b, i) => (
        <g key={i}>
          <Box
            x={b.x} y={top} w={b.w} h={h} lines={b.lines}
            fill={b.accent ? C.tint : C.bg} stroke={b.accent ? C.accent : C.edge} sw={b.accent ? 2.2 : 1.3} size={12}
          />
          {i < bx.length - 1 && (
            <line x1={b.x + b.w + 1} y1={mid} x2={bx[i + 1].x - 1} y2={mid} stroke={C.edge} strokeWidth="1.4" markerEnd="url(#arrow)" />
          )}
        </g>
      ))}
      <Tag x={235} y={top - 8} text="Ch 2.1" />
      <Tag x={649} y={top - 8} text="Ch 2.2 · 3.1 · 3.2" />

      {/* logits -> cross-entropy (elbow) */}
      <path d={`M685 ${top + h + 1}V188H617V${row2 - 1}`} fill="none" stroke={C.edge} strokeWidth="1.4" markerEnd="url(#arrow)" />

      {/* training loop, right to left */}
      <Box x={545} y={row2} w={145} h={row2h} lines={['cross-entropy at', 'every position']} size={12} />
      <Tag x={690} y={row2 - 8} text="Ch 2.3" />
      <Box x={325} y={row2} w={195} h={row2h} lines={['backward + clip', `(norm ≤ ${clip.toFixed(1)})`]} size={12} />
      <Box x={85} y={row2} w={215} h={row2h} lines={['AdamW, lr from', 'warm-up + cosine']} size={12} fill={C.surface} />
      <Tag x={300} y={row2 - 8} text="Ch 1.3" />
      <line x1={544} y1={row2 + row2h / 2} x2={521} y2={row2 + row2h / 2} stroke={C.edge} strokeWidth="1.4" markerEnd="url(#arrow)" />
      <line x1={324} y1={row2 + row2h / 2} x2={301} y2={row2 + row2h / 2} stroke={C.edge} strokeWidth="1.4" markerEnd="url(#arrow)" />

      {/* update the weights: dashed back up to the model box */}
      <path d={`M192 ${row2 - 1}V188H525V${top + h + 2}`} fill="none" stroke={C.accent} strokeWidth="1.8" strokeDasharray="6 4" markerEnd="url(#arrow-dash)" />
      <text x="358" y="181" textAnchor="middle" fontSize="12.5" fontWeight="600" fill={C.ink} {...halo}>“update the weights”</text>

      {/* generate branch */}
      <path d={`M728 ${top + h + 1}V336`} fill="none" stroke={C.edge} strokeWidth="1.4" strokeDasharray="2 3" markerEnd="url(#arrow)" />
      <Box x={430} y={336} w={315} h={78} lines={[
        'generate: last-position logits →',
        'temperature, top-k → append token',
        '→ repeat',
      ]} size={12} />
      <Tag x={700} y={328} text="Ch 2.3" />

      {/* three numbers hanging off the diagram */}
      {[
        `step 0: loss = log V = ${logV.toFixed(4)}`,
        `end: validation loss ${valLossAll.toFixed(2)} (perplexity ${perplexity.toFixed(1)})`,
        `${grp(params)} weights · ${elapsedS} s on an RTX 3060`,
      ].map((t, i) => (
        <g key={i}>
          <rect x="15" y={336 + i * 30} width="372" height="24" rx="12" fill={C.surface} stroke={C.border} strokeWidth="1" />
          <text x="29" y={336 + i * 30 + 16} fontSize="12" fontFamily={mono} fill={C.ink}>{t}</text>
        </g>
      ))}
      <text x="15" y="320" fontSize="11.5" fill={C.quiet}>measured on the reference run (Lab 3.3)</text>
    </svg>
  );
}
