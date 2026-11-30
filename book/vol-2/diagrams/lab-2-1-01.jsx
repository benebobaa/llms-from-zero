export default function Lab2101WhatYouWillBuild() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const critical = 'var(--cds-chart-status-critical)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const laneY = 58;
  const laneH = 82;
  const lane = [
    { x: 20, w: 178, lines: ['TinyStories slice', '3 MB: 2,500 stories', 'to train, 1,000 held out'] },
    { x: 216, w: 128, lines: ['pre-split', 'with a regex'] },
    { x: 362, w: 150, lines: ['train_bpe:', '2,000 merges'] },
    { x: 530, w: 210, lines: ['BPE class:', 'encode / decode /', 'end-of-text'], hot: true },
  ];

  const outW = 171;
  const outGap = 12;
  const outY = 192;
  const outH = 70;
  const outs = [
    { lines: ['round trip:', '1,000 / 1,000 stories exact'] },
    { lines: ['compare with tiktoken:', 'gpt2, cl100k_base,', 'o200k_base'] },
    { lines: ['measure:', 'tokens-per-word.csv,', 'merges.csv'] },
    { lines: ['tokenizer-merges.json', '→ the explorer in Ch 2.1'], dashed: true },
  ].map((o, i) => ({ ...o, x: 20 + i * (outW + outGap) }));

  const busY = 166;
  const classMid = 530 + 105;
  const dropXs = outs.map((o) => o.x + outW / 2);

  const fails = [
    { x: 36, text: '13a estimate from English habits' },
    { x: 270, text: '13b decode one token at a time' },
    { x: 504, text: '13c wrong tokenizer' },
  ];

  const rowLines = (lines, cx, top, h, firstBold = true, monoFirst = false) => {
    const y0 = top + h / 2 - ((lines.length - 1) * 16) / 2 + 4.5;
    return lines.map((line, i) => (
      <text
        key={line}
        x={cx}
        y={y0 + i * 16}
        textAnchor="middle"
        fontSize={(firstBold && i === 0) || (monoFirst && i === 0) ? (monoFirst ? 11.5 : 13) : 11.5}
        fontWeight={(firstBold || monoFirst) && i === 0 ? 600 : 400}
        fontFamily={monoFirst && i === 0 ? mono : undefined}
        fill={(firstBold || monoFirst) && i === 0 ? ink : quiet}
      >
        {line}
      </text>
    ));
  };

  return (
    <svg
      viewBox="0 0 760 388"
      role="img"
      aria-label="What you will build in Lab 2.1: a TinyStories slice (2,500 stories to train, 1,000 held out) is pre-split with a regex, train_bpe learns 2,000 merges, and a BPE class does encode, decode and end-of-text. From the class: a round-trip check on 1,000 stories, a comparison with tiktoken (gpt2, cl100k_base, o200k_base), measurements written to tokens-per-word.csv and merges.csv, and an export, tokenizer-merges.json, that feeds the explorer in Chapter 2.1. Three failure playgrounds: 13a estimate from English habits, 13b decode one token at a time, 13c wrong tokenizer"
      fontSize="13"
    >
      <defs>
        <marker
          id="lab21-arrow"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
      </defs>

      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        What you will build in Lab 2.1
      </text>

      {/* Main lane connectors */}
      <g fill="none" stroke={edge} strokeWidth="1.4">
        <path d="M198 99H214" markerEnd="url(#lab21-arrow)" />
        <path d="M344 99H360" markerEnd="url(#lab21-arrow)" />
        <path d="M512 99H528" markerEnd="url(#lab21-arrow)" />
      </g>

      {/* Main lane */}
      {lane.map((b) => (
        <g key={b.x}>
          <rect
            x={b.x}
            y={laneY}
            width={b.w}
            height={laneH}
            rx="8"
            fill={b.hot ? accent : b.x === 20 ? surface : bg}
            fillOpacity={b.hot ? 0.1 : 1}
            stroke={b.hot ? accent : edge}
            strokeWidth={b.hot ? 1.8 : 1.25}
          />
          {rowLines(b.lines, b.x + b.w / 2, laneY, laneH)}
        </g>
      ))}

      {/* Outputs: a bus from the BPE class down to four boxes */}
      <g fill="none" stroke={edge} strokeWidth="1.4">
        <path d={`M${classMid} ${laneY + laneH}V${busY}M${dropXs[0]} ${busY}H${dropXs[3]}`} />
        {dropXs.map((x, i) => (
          <path
            key={x}
            d={`M${x} ${busY}V${outY - 2}`}
            markerEnd="url(#lab21-arrow)"
            strokeDasharray={outs[i].dashed ? '4 3' : undefined}
          />
        ))}
      </g>

      {outs.map((o) => (
        <g key={o.x}>
          <rect
            x={o.x}
            y={outY}
            width={outW}
            height={outH}
            rx="8"
            fill={bg}
            stroke={o.dashed ? edge : accent}
            strokeWidth={o.dashed ? 1.25 : 1.6}
            strokeDasharray={o.dashed ? '5 3' : undefined}
          />
          {rowLines(o.lines, o.x + outW / 2, outY, outH, !o.dashed, o.dashed)}
        </g>
      ))}
      {/* Bottom strip: failure playground */}
      <rect x="20" y="286" width="720" height="84" rx="10" fill={surface} stroke={critical} strokeWidth="1.25" strokeDasharray="4 3" />
      <text x="36" y="306" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={ink}>
        FAILURE PLAYGROUND (SYMPTOM → DIAGNOSE → FIX)
      </text>
      {fails.map((f) => (
        <g key={f.text}>
          <rect x={f.x} y="318" width="220" height="40" rx="8" fill={bg} stroke={critical} strokeWidth="1.6" />
          <text x={f.x + 110} y="342" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
            {f.text}
          </text>
        </g>
      ))}
    </svg>
  );
}
