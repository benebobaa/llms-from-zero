// The full GPT with tensor shapes. Every number comes from ch-3-3-02.props.json (data/make-props.py,
// from data/lab-3-3-tinygpt/config.json); none is typed here.
import { C, mono, grp, Box, ArrowDefs, halo } from './kit.jsx';

export default function Ch3302FullGpt({
  B = 0, T = 0, d = 0, L = 0, heads = 0, dHead = 0, V = 0, params = 0,
  wte = 0, wpe = 0, block = 0, blocks = 0, lnf = 0, pctWte = 0, pctWpe = 0, pctBlocks = 0,
  logitsNumbers = 0, logitsGB = 0,
}) {
  const title = `The full GPT with tensor shapes for B = ${B} windows of T = ${T} tokens: token and position embeddings, ${L} blocks on a residual stream, a final LayerNorm, a matmul with the transposed token embedding, logits and the loss.`;
  const cx = 250;
  const mid = d * 4;
  const shape = (x, y, t, bold) => (
    <text x={x} y={y} fontSize="12" fontFamily={mono} fontWeight={bold ? 700 : 400} fill={C.ink}>{t}</text>
  );
  const param = (y, t, bold) => (
    <text x="745" y={y} textAnchor="end" fontSize="12" fontFamily={mono} fontWeight={bold ? 700 : 400} fill={C.ink}>{t}</text>
  );
  const arrow = (d_) => <path d={d_} fill="none" stroke={C.edge} strokeWidth="1.3" markerEnd="url(#arrow)" />;
  const bd = `[${grp(B)}, ${grp(T)}, ${grp(d)}]`;
  const stream = 2.4;

  return (
    <svg viewBox="0 0 760 830" role="img" aria-label={title} fontSize="12">
      <title>{title}</title>
      <ArrowDefs />
      <defs>
        <marker id="arrow-dash" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={C.accent} />
        </marker>
      </defs>

      <text x="15" y="24" fontSize="15" fontWeight="600" fill={C.ink}>The full GPT, from token IDs to the loss</text>
      <text x="745" y="24" textAnchor="end" fontSize="12" fill={C.quiet}>weights</text>

      {/* token ids */}
      <Box x={130} y={40} w={240} h={34} lines={[{ t: `token ids [B, T] = [${B}, ${T}]`, mono: true, size: 12 }]} size={12} />
      {arrow(`M${cx} 75V86H210V99`)}
      {arrow(`M${cx} 75V86H390V99`)}

      {/* embeddings */}
      <Box x={55} y={100} w={180} h={50} lines={[{ t: 'wte: Embedding', bold: true }, { t: `[V, d] = [${grp(V)}, ${d}]`, mono: true, size: 11.5 }]} size={12.5} fill={C.tint} stroke={C.accent} sw={1.8} />
      <Box x={265} y={100} w={180} h={50} lines={[{ t: 'wpe: Embedding', bold: true }, { t: `[T, d] = [${T}, ${d}]`, mono: true, size: 11.5 }]} size={12.5} />
      {param(120, `wte ${grp(wte)} (${pctWte.toFixed(1)} %)`)}
      {param(140, `wpe ${grp(wpe)} (${pctWpe.toFixed(1)} %)`)}
      {arrow(`M145 151V176H238`)}
      {arrow(`M355 151V176H262`)}

      {/* + joining the two embeddings */}
      <circle cx={cx} cy={176} r="11" fill={C.bg} stroke={C.ink} strokeWidth="1.6" />
      <text x={cx} y={181} textAnchor="middle" fontSize="15" fontWeight="700" fill={C.ink}>+</text>
      {shape(470, 196, `[B, T, d] = ${bd}`)}

      {/* residual stream: one straight line, two + nodes on it */}
      <line x1={cx} y1={187} x2={cx} y2={529} stroke={C.ink} strokeWidth={stream} markerEnd="url(#arrow-dark)" />
      <text x="262" y="206" fontSize="11.5" fill={C.quiet}>residual stream</text>

      {/* expanded block */}
      <rect x="205" y="210" width="265" height="294" rx="10" fill="none" stroke={C.edge} strokeWidth="1.2" strokeDasharray="5 4" />
      <path d="M200 210H192V504H200" fill="none" stroke={C.ink} strokeWidth="1.6" />
      <text x="184" y="362" textAnchor="end" fontSize="13" fontWeight="700" fill={C.ink}>× {L} blocks</text>

      {/* attention sublayer */}
      <circle cx={cx} cy={244} r="3.2" fill={C.ink} />
      {arrow(`M${cx} 244H297`)}
      <Box x={298} y={230} w={160} h={28} lines={['LayerNorm']} size={12} />
      {arrow(`M378 259V275`)}
      <Box x={298} y={276} w={160} h={62} lines={['causal multi-head', 'attention', { t: `${heads} heads × ${dHead} = ${d}`, mono: true, size: 11.5 }]} size={12} />
      <path d={`M298 307H262`} fill="none" stroke={C.edge} strokeWidth="1.3" markerEnd="url(#arrow)" />
      <circle cx={cx} cy={307} r="11" fill={C.bg} stroke={C.ink} strokeWidth="1.6" />
      <text x={cx} y={312} textAnchor="middle" fontSize="15" fontWeight="700" fill={C.ink}>+</text>
      {shape(480, 296, bd)}

      {/* MLP sublayer */}
      <circle cx={cx} cy={374} r="3.2" fill={C.ink} />
      {arrow(`M${cx} 374H297`)}
      <Box x={298} y={360} w={160} h={28} lines={['LayerNorm']} size={12} />
      {arrow(`M378 389V405`)}
      <Box x={298} y={406} w={160} h={66} lines={['MLP', { t: `${d} → ${mid} → ${d}`, mono: true, size: 11.5 }, 'GELU']} size={12} />
      <path d={`M298 439H262`} fill="none" stroke={C.edge} strokeWidth="1.3" markerEnd="url(#arrow)" />
      <circle cx={cx} cy={439} r="11" fill={C.bg} stroke={C.ink} strokeWidth="1.6" />
      <text x={cx} y={444} textAnchor="middle" fontSize="15" fontWeight="700" fill={C.ink}>+</text>
      {shape(480, 422, `[${grp(B)}, ${grp(T)}, ${grp(mid)}] hidden`)}
      {shape(480, 444, `then ${bd}`)}
      {param(352, `${grp(block)} per block`)}
      {param(370, `${grp(blocks)} in ${L} (${pctBlocks.toFixed(1)} %)`)}

      {/* final LayerNorm */}
      <Box x={150} y={532} w={200} h={34} lines={[{ t: 'final LayerNorm ln_f', bold: true }]} size={12.5} />
      {shape(470, 553, bd)}
      {param(553, `ln_f ${grp(lnf)}`)}
      {arrow(`M${cx} 567V592`)}

      {/* output matmul */}
      <Box x={150} y={594} w={200} h={46} lines={[{ t: 'matmul with wteᵀ', bold: true }, { t: `[d, V] = [${d}, ${grp(V)}]`, mono: true, size: 11.5 }]} size={12.5} fill={C.tint} stroke={C.accent} sw={1.8} />
      {param(612, `total ${grp(params)}`, true)}
      {arrow(`M${cx} 641V664`)}

      {/* logits */}
      <Box x={150} y={666} w={200} h={34} lines={[{ t: 'logits', bold: true }]} size={12.5} />
      {shape(370, 688, `[B, T, V] = [${B}, ${T}, ${grp(V)}]`, true)}
      {arrow(`M${cx} 701V724`)}

      {/* loss */}
      <Box x={130} y={726} w={240} h={48} lines={['cross-entropy against ids', 'shifted left by one → scalar']} size={12} />

      {/* callout at the logits */}
      <rect x="470" y="710" width="275" height="82" rx="8" fill={C.bg} stroke={C.accent} strokeWidth="1.4" />
      <text x="482" y="729" fontSize="12" fill={C.ink}>{`${B} × ${T} × ${grp(V)}`}</text>
      <text x="482" y="745" fontSize="12" fill={C.ink}>{`= ${grp(logitsNumbers)} numbers`}</text>
      <text x="482" y="761" fontSize="12" fill={C.ink}>{`= ${logitsGB.toFixed(2)} GB in float32: the largest`}</text>
      <text x="482" y="777" fontSize="12" fill={C.ink}>tensor in the model</text>
      <path d="M470 722H356V705" fill="none" stroke={C.accent} strokeWidth="1.2" strokeDasharray="3 3" />

      {/* weight tying: dashed accent curve from wte to the output matmul */}
      <path d={`M55 125C-6 125 -6 617 149 617`} fill="none" stroke={C.accent} strokeWidth="2" strokeDasharray="6 4" markerEnd="url(#arrow-dash)" />
      <text x="42" y="470" fontSize="12.5" fontWeight="600" fill={C.ink} {...halo}>the same matrix:</text>
      <text x="42" y="486" fontSize="12.5" fontWeight="600" fill={C.ink} {...halo}>weight tying</text>

      <text x="15" y="815" fontSize="12" fill={C.quiet}>{`initialisation: std 0.02; residual-writing layers 0.02 / √(2 · ${L})`}</text>
    </svg>
  );
}
