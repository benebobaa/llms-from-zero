// Ch 7.3, part 1: the eval harness as a pipeline, each stage with its way to fail. Numbers come from
// ch-7-3-02.props.json (data/make-props.py, from perplexity.csv).
import { C, grp, Pill, ArrowDefs } from './kit.jsx';

export default function Ch7302Harness({ stories, bytes, resamples }) {
  const { edge, accent, ink, quiet, bg, surface, tint } = C;
  const bw = 108;
  const step = 122.4;
  const bx = (i) => 20 + i * step;
  const top = 76;
  const bh = 146;
  const ftop = 244;
  const fh = 104;

  const stages = [
    { t: ['1  Held-out', 'data'], s: ['validation stories,', 'never trained on;', `${grp(stories)} stories,`, `${grp(bytes)} bytes`] },
    { t: ['2  Prompt', 'format'], s: ['one format for', 'every variant'] },
    { t: ['3  Model', 'variant'], s: ['16-bit, 4-bit,', 'new version'] },
    { t: ['4  Scoring', 'rule'], s: ['NLL / bytes; or', 'log-likelihood of', 'each option'] },
    { t: ['5  Number +', 'interval'], s: ['bootstrap,', `${grp(resamples)}`, 'resamples'] },
  ];
  const fails = [
    ['trained on it:', 'inflated score', '(playground 10a)'],
    ['different format:', 'fake difference', '(playground 10b)'],
    ['different', 'tokenizer:', 'compare bits', 'per byte, not', 'per token'],
    ['length bias:', 'sum vs per byte'],
    ['too few items:', 'overlapping', 'intervals', '(playground 10c)'],
  ];
  const mid = top + bh / 2;
  const vx = bx(5);

  return (
    <svg
      viewBox="0 0 760 384"
      role="img"
      aria-label={`The eval harness is a fixed pipeline whose every stage can be wrong in a different way. Five stages: held-out data (validation stories never trained on, ${grp(stories)} stories, ${grp(bytes)} bytes); prompt format (one format for every variant); model variant (16-bit, 4-bit, new version); scoring rule (negative log-likelihood per byte, or the log-likelihood of each option); number plus interval (bootstrap, ${grp(resamples)} resamples); then a verdict of pass, inconclusive or regression with the margin chosen before the run. Under each stage, in a dashed box, how it fails: trained on the test data inflates the score; a different prompt format makes a fake difference; a different tokenizer, so compare bits per byte; length bias, sum against per byte; too few items, overlapping intervals. A feedback arrow from the verdict returns to the model variant for the next build`}
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="24" fontSize="15" fontWeight="600" fill={ink}>
        An evaluation is a fixed pipeline; each stage fails in its own way
      </text>

      {/* feedback arrow */}
      <path d={`M${vx + bw / 2} ${top}V47H${bx(2) + bw / 2}V${top - 3}`} fill="none" stroke={edge} strokeWidth="1.5" markerEnd="url(#arrow)" />
      <text x={(vx + bw / 2 + bx(2) + bw / 2) / 2} y="41" textAnchor="middle" fontSize="11.5" fontWeight="600" fill={ink}>next build</text>

      {stages.map((s, i) => (
        <g key={i}>
          <rect x={bx(i)} y={top} width={bw} height={bh} rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
          {s.t.map((l, k) => (
            <text key={k} x={bx(i) + 9} y={top + 20 + k * 15} fontSize="12.5" fontWeight="700" fill={ink}>{l}</text>
          ))}
          <line x1={bx(i) + 9} y1={top + 48} x2={bx(i) + bw - 9} y2={top + 48} stroke={edge} strokeWidth="1" strokeDasharray="2 3" />
          {s.s.map((l, k) => (
            <text key={k} x={bx(i) + 9} y={top + 66 + k * 15} fontSize="11.5" fill={quiet}>{l}</text>
          ))}
          <path d={`M${bx(i) + bw} ${mid}H${bx(i + 1) - 1}`} fill="none" stroke={edge} strokeWidth="1.5" markerEnd="url(#arrow)" />
        </g>
      ))}

      {/* verdict */}
      <rect x={vx} y={top} width={bw} height={bh} rx="8" fill={surface} stroke={accent} strokeWidth="1.9" />
      <text x={vx + 9} y={top + 20} fontSize="12.5" fontWeight="700" fill={ink}>6  Verdict</text>
      <Pill x={vx + 9} y={top + 32} w={90} h={20} text="pass" size={11.5} />
      <Pill x={vx + 9} y={top + 57} w={90} h={20} text="inconclusive" size={11.5} />
      <Pill x={vx + 9} y={top + 82} w={90} h={20} text="regression" size={11.5} style="solid" />
      <text x={vx + 9} y={top + 120} fontSize="11.5" fill={quiet}>margin chosen</text>
      <text x={vx + 9} y={top + 134} fontSize="11.5" fill={quiet}>before the run</text>

      {/* how it fails */}
      <text x={vx + 9} y={ftop + 20} fontSize="12.5" fontWeight="600" fill={ink}>how it fails</text>
      <text x={vx + 9} y={ftop + 36} fontSize="11.5" fill={quiet}>dashed boxes,</text>
      <text x={vx + 9} y={ftop + 50} fontSize="11.5" fill={quiet}>one per stage</text>
      {fails.map((f, i) => (
        <g key={i}>
          <line x1={bx(i) + bw / 2} y1={top + bh} x2={bx(i) + bw / 2} y2={ftop} stroke={edge} strokeWidth="1.2" strokeDasharray="2 3" />
          <rect x={bx(i)} y={ftop} width={bw} height={fh} rx="8" fill={tint} stroke={ink} strokeWidth="1.3" strokeDasharray="5 3" />
          {f.map((l, k) => (
            <text key={k} x={bx(i) + 9} y={ftop + 20 + k * 15} fontSize="11.5" fill={ink}>{l}</text>
          ))}
        </g>
      ))}

      <text x="20" y="372" fontSize="11.5" fill={quiet}>Lab 7.3 notebook: sections 2 to 5</text>
    </svg>
  );
}
