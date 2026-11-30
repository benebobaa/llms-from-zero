// Lab 3.3 "What you will build". Counts and times come from lab-3-3-01.props.json (data/make-props.py,
// from data/lab-3-3-tinygpt/config.json, the loss CSVs and the checkpoint file); none is typed here.
import { C, mono, grp, Box, ArrowDefs } from './kit.jsx';

// A small file icon (page with a folded corner) and a file name.
function File({ x, y, name, note }) {
  return (
    <g>
      <path d={`M${x} ${y}h7l4 4v9h-11z`} fill={C.bg} stroke={C.edge} strokeWidth="1.1" />
      <path d={`M${x + 7} ${y}v4h4`} fill="none" stroke={C.edge} strokeWidth="1.1" />
      <text x={x + 16} y={y + 11} fontSize="11.5" fontFamily={mono} fill={C.ink}>{name}</text>
      {note && <text x={x + 16} y={y + 24} fontSize="11.5" fill={C.quiet}>{note}</text>}
    </g>
  );
}

export default function Lab3301WhatYouBuild({
  trainTokensM = 0, quickSteps = 0, quickMinutes = 0, refSteps = 0, refMinutes = 0, checkpointMB = 0,
}) {
  const title = 'What you will build in Lab 3.3: a notebook pipeline from predicting, data, the GPT with five checks, batches and schedule, timing, training in a quick and a reference setting, reading the run and generating, with the files each stage writes and three deliberately broken loops.';
  const arrow = (d) => <path d={d} fill="none" stroke={C.edge} strokeWidth="1.4" markerEnd="url(#arrow)" />;
  const T = (t) => ({ t, bold: true, size: 13 });
  const row1 = [
    { w: 170, lines: [T('1  Predict'), 'write your estimates', 'before you run anything'] },
    { w: 170, lines: [T('2  Data'), 'download, tokenise,', `uint16 array (${trainTokensM.toFixed(1)} M tokens)`] },
    { w: 170, lines: [T('3  Build the GPT'), '(~200 lines)', '+ five checks'] },
    { w: 170, lines: [T('4  Batches,'), T('schedule, loop'), 'random windows,', 'warm-up + cosine'], files: [{ name: 'lr-schedule.csv' }] },
  ];
  const row2 = [
    { w: 166, lines: [T('5  Time it'), 'tokens/s on', 'cpu, mps, cuda'], files: [{ name: 'tokens-per-second.csv' }] },
    {
      w: 220, accent: true,
      lines: [T('6  Train'), `quick: ${grp(quickSteps)} steps`, `≈ ${quickMinutes} min on an M1 CPU`, `reference: ${grp(refSteps)} steps`, `≈ ${refMinutes} min on an RTX 3060`],
      files: [
        { name: 'loss-curves-<setting>.csv' },
        { name: 'final-eval-<setting>.csv' },
        { name: 'config.json' },
        { name: 'tinygpt-<setting>.pt', note: `${checkpointMB.toFixed(1)} MB, written to .work/` },
      ],
    },
    { w: 164, lines: [T('7  Read the run'), 'samples at 4 checkpoints,', 'loss curves,', 'gap ± standard error'], files: [{ name: 'samples.json' }] },
    { w: 126, lines: [T('8  Generate'), 'with your own', 'prompts'] },
  ];
  const place = (row, y0, gap) => {
    let x = (760 - (row.reduce((a, b) => a + b.w, 0) + gap * (row.length - 1))) / 2;
    return row.map((b) => { const r = { ...b, x, y: y0 }; x += b.w + gap; return r; });
  };
  const r1 = place(row1, 46, 16);
  const r2 = place(row2, 216, 16);
  const h1 = 96, h2 = 106;

  const drawRow = (row, h) => row.map((b, i) => (
    <g key={i}>
      <Box x={b.x} y={b.y} w={b.w} h={h} lines={b.lines} size={12}
        fill={b.accent ? C.tint : C.bg} stroke={b.accent ? C.accent : C.edge} sw={b.accent ? 2 : 1.3} rx={14} />
      {i < row.length - 1 && arrow(`M${b.x + b.w + 1} ${b.y + h / 2}H${row[i + 1].x - 2}`)}
      {(b.files || []).map((f, k) => (
        <File key={f.name} x={b.x + 4} y={b.y + h + 12 + (b.files.slice(0, k).reduce((a, g) => a + (g.note ? 38 : 18), 0))} name={f.name} note={f.note} />
      ))}
    </g>
  ));

  const fails = ['10a  learning rate ×10 and ×100', '10b  validating on the training data', '10c  no no_grad, no eval()'];
  const fw = 232;
  const fx0 = (760 - (3 * fw + 2 * 14)) / 2;

  return (
    <svg viewBox="0 0 760 556" role="img" aria-label={title} fontSize="12">
      <title>{title}</title>
      <ArrowDefs />
      <text x="15" y="24" fontSize="15" fontWeight="600" fill={C.ink}>A notebook of eight stages, and the files it leaves behind</text>

      {drawRow(r1, h1)}
      {/* wrap from stage 4 to stage 5 */}
      {(() => {
        const a = r1[3], b = r2[0];
        return arrow(`M${a.x + a.w - 14} ${a.y + h1 + 1}V196H${b.x + b.w / 2}V${b.y - 2}`);
      })()}
      {drawRow(r2, h2)}

      {/* failure playground */}
      <text x={fx0} y="446" fontSize="13" fontWeight="700" fill={C.ink}>Failure playground: three loops you break on purpose</text>
      {fails.map((t, i) => (
        <Box key={t} x={fx0 + i * (fw + 14)} y={456} w={fw} h={40} lines={[t]} size={12.5}
          stroke="var(--cds-chart-status-critical)" sw={2.2} dash="7 4" />
      ))}
      <File x={fx0 + 4} y={510} name="failure-*.csv" />
    </svg>
  );
}
