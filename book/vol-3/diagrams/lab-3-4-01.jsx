// What you will build (Lab 3.4). Shapes come from lab-3-4-01.props.json (data/make-props.py, from the Lab 3.3 config; the
// checkpoint size is read from the file).
import { C, wrap, Lines } from './kit-3-4.jsx';

export default function Lab3401WhatYouWillBuild({ nHead = 0, dModel = 0, dHead = 0, checkpointMB = 0, valStories = 0, runSeconds = 0 }) {
  const { edge, cat3, accent, ink, quiet, bg, surface } = C;
  const grp = (n) => String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ',');

  const outputs = [
    { title: 'attention weights', shape: `[B, ${nHead}, T, T] per layer` },
    { title: 'head outputs', shape: `[B, ${nHead}, T, ${dHead}]`, note: '(ablate here)' },
    { title: 'residual stream after each block', shape: `[B, T, ${dModel}]` },
  ];
  const outW = 218;
  const outX = (i) => 20 + i * (outW + 33);
  const outY = 150;
  const outH = 68;

  const inst = [
    { n: '3', title: 'attention patterns', files: ['attention-fixed-story.json,', 'heads.csv'], from: [0] },
    { n: '4', title: 'induction test + ablation', files: ['induction-*.csv'], from: [0, 1] },
    { n: '5', title: 'probes', files: ['probe-by-layer.csv'], from: [2] },
    { n: '6', title: 'logit lens', files: ['logit-lens-*.csv/json'], from: [2] },
  ];
  const iw = 172;
  const ix = (i) => 20 + i * (iw + 10.67);
  const iy = 270;
  const ih = 76;

  const fails = [
    { tag: '9b', text: 'one head, one story', under: 0 },
    { tag: '9c', text: 'attention is not explanation', under: 1 },
    { tag: '9a', text: 'probe on random labels', under: 2 },
  ];
  const fy = 392;

  const outCx = (i) => outX(i) + outW / 2;
  const instCx = (i) => ix(i) + iw / 2;

  return (
    <svg
      viewBox="0 0 760 476"
      role="img"
      aria-label={`What you will build in Lab 3.4. The Lab 3.3 checkpoint (${checkpointMB} MB) and ${grp(valStories)} validation stories go into run(), the forward pass written out block by block. It returns three things: attention weights [B, ${nHead}, T, T] per layer, head outputs [B, ${nHead}, T, ${dHead}] where you ablate, and the residual stream after each block [B, T, ${dModel}]. Four instruments read them: 3 attention patterns (attention-fixed-story.json, heads.csv), 4 induction test and ablation (induction csv files), 5 probes (probe-by-layer.csv), 6 logit lens (logit-lens csv and json). Three failure playgrounds, each tied to an instrument: 9a probe on random labels, 9b one head one story, 9c attention is not explanation. CPU only; about ${runSeconds} s on an M1.`}
      fontSize="13"
    >
      <title>What you will build: run() and four instruments</title>
      <defs>
        <marker id="l3401-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
        <marker id="l3401-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Lab 3.4: one forward pass, four instruments
      </text>

      {/* inputs -> run() */}
      <rect x="20" y="48" width="300" height="52" rx="9" fill={bg} stroke={edge} strokeWidth="1.4" />
      <text x="34" y="70" fontSize="13.5" fontWeight="700" fill={ink}>
        Lab 3.3 checkpoint ({checkpointMB} MB)
      </text>
      <text x="34" y="89" fontSize="13" fill={ink}>
        {`+ ${grp(valStories)} validation stories`}
      </text>
      <line x1="320" y1="74" x2="360" y2="74" stroke={edge} strokeWidth="1.6" markerEnd="url(#l3401-arrow)" />
      <rect x="360" y="48" width="380" height="52" rx="9" fill={accent} stroke={accent} strokeWidth="1.4" />
      <text x="550" y="70" textAnchor="middle" fontSize="14" fontWeight="700" fill={bg} fontFamily="ui-monospace, Menlo, Consolas, monospace">
        run()
      </text>
      <text x="550" y="89" textAnchor="middle" fontSize="12.5" fill={bg}>
        the forward pass written out block by block
      </text>

      {/* run() -> three outputs */}
      {outputs.map((o, i) => (
        <path key={i} d={`M ${[430, 550, 670][i]} 100 L ${outCx(i)} ${outY}`} stroke={edge} strokeWidth="1.5" fill="none" markerEnd="url(#l3401-arrow)" />
      ))}
      {outputs.map((o, i) => (
        <g key={o.title}>
          <rect x={outX(i)} y={outY} width={outW} height={outH} rx="8" fill={surface} stroke={edge} strokeWidth="1.3" />
          <text x={outX(i) + outW / 2} y={outY + 22} textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
            {o.title}
          </text>
          <text x={outX(i) + outW / 2} y={outY + 41} textAnchor="middle" fontSize="12.5" fill={ink} fontFamily="ui-monospace, Menlo, Consolas, monospace">
            {o.shape}
          </text>
          {o.note && (
            <text x={outX(i) + outW / 2} y={outY + 59} textAnchor="middle" fontSize="12" fontWeight="700" fill={ink}>
              {o.note}
            </text>
          )}
        </g>
      ))}

      {/* outputs -> instruments */}
      {inst.map((it, i) =>
        it.from.map((o) => (
          <line
            key={`${i}-${o}`}
            x1={outCx(o) + (it.from.length > 1 ? (o === 0 ? 14 : -14) : 0)}
            y1={outY + outH}
            x2={instCx(i) + (it.from.length > 1 ? (o === 0 ? -14 : 14) : 0)}
            y2={iy}
            stroke={edge}
            strokeWidth="1.4"
            markerEnd="url(#l3401-arrow)"
          />
        )),
      )}

      {/* instruments */}
      {inst.map((it, i) => (
        <g key={it.n}>
          <rect x={ix(i)} y={iy} width={iw} height={ih} rx="9" fill={bg} stroke={edge} strokeWidth="1.5" />
          <circle cx={ix(i) + 18} cy={iy + 20} r="10" fill={accent} />
          <text x={ix(i) + 18} y={iy + 24.5} textAnchor="middle" fontSize="12.5" fontWeight="700" fill={bg}>
            {it.n}
          </text>
          <Lines x={ix(i) + 34} y={iy + 24} lines={wrap(it.title, 19)} lh={15} size="13" weight="700" fill={ink} />
          <Lines x={ix(i) + 12} y={iy + 54 - (wrap(it.title, 19).length - 1) * 0} lines={it.files.map((f) => '→ ' + f)} lh={13} size="11.5" fill={quiet} />
        </g>
      ))}

      {/* failure playgrounds, dashed, each tied to its instrument */}
      {fails.map((f) => (
        <g key={f.tag}>
          <line x1={instCx(f.under)} y1={iy + ih} x2={instCx(f.under)} y2={fy} stroke={cat3} strokeWidth="1.4" strokeDasharray="4 3" />
          <rect x={ix(f.under)} y={fy} width={iw} height="44" rx="8" fill={bg} stroke={cat3} strokeWidth="1.4" strokeDasharray="5 3.5" />
          <text x={ix(f.under) + 10} y={fy + 18} fontSize="12.5" fontWeight="700" fill={ink}>
            {f.tag}
          </text>
          <Lines x={ix(f.under) + 36} y={fy + 18} lines={wrap(f.text, 19)} lh={14} size="12" fill={ink} />
        </g>
      ))}
      <Lines x={ix(3)} y={fy + 18} lines={['failure playgrounds:', 'break each instrument once']} lh={15} size="12" fill={quiet} />

      <text x="20" y="464" fontSize="12" fill={quiet}>
        {`CPU only; about ${runSeconds} s on an M1`}
      </text>
    </svg>
  );
}
