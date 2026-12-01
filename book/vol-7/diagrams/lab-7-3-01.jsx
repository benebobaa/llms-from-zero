// Lab 7.3: what you will build. One harness, three models, five measurements. The counts come from
// lab-7-3-01.props.json (data/make-props.py, from perplexity.csv and items.csv).
import { C, grp, mono, Card, ArrowDefs } from './kit.jsx';

export default function Lab7301WhatYouWillBuild({ stories, questions }) {
  const { edge, accent, ink, quiet, bg, surface, tint } = C;
  const models = [
    ['Vol 3 GPT', '(3.3 M weights)'],
    ['Qwen2.5-0.5B-Instruct', '16-bit'],
    ['Qwen2.5-1.5B-Instruct', '16-bit and 4-bit NF4'],
  ];
  const my = (i) => 128 + i * 80;
  const parts = [
    [`bits per byte on ${grp(stories)}`, 'held-out stories'],
    [`${questions} questions by`, 'log-likelihood'],
    ['bootstrap intervals +', 'paired regression check'],
    ['n-gram contamination check'],
    ['alert thresholds from Lab 6.2'],
  ];
  const files = ['perplexity.csv', 'mc-accuracy.csv', 'mc-per-item.csv', 'compare-fp16-nf4.csv', 'contamination.csv', 'serving-alerts.csv', 'failure-*.csv', 'items.csv'];

  return (
    <svg
      viewBox="0 0 760 536"
      role="img"
      aria-label={`Lab 7.3, what you will build: one harness, three models, five measurements. Inputs: TinyStories with the Lab 3.3 split, the Vol 3 checkpoint, and the Lab 6.2 CSV files. Three models: the Vol 3 GPT with 3.3 million weights, Qwen2.5-0.5B-Instruct in 16 bits, Qwen2.5-1.5B-Instruct in 16 bits and 4-bit NF4. The harness, notebooks/src/lab-7-3-evals.py, has five parts: bits per byte on ${grp(stories)} held-out stories, ${questions} questions by log-likelihood, bootstrap intervals and a paired regression check, an n-gram contamination check, and alert thresholds from Lab 6.2. It writes ${files.join(', ')} in data/lab-7-3-evals/. Below, a dashed strip of failure playgrounds: 10a trained on the test, 10b different prompt format, 10c too few items`}
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="24" fontSize="15" fontWeight="600" fill={ink}>
        Lab 7.3: one harness, three models, five measurements
      </text>

      {/* inputs */}
      <text x="540" y="68" fontSize="11.5" fontWeight="600" fill={quiet}>inputs</text>
      <Card x={20} y={40} w={180} h={44} lines={['Vol 3 checkpoint']} size={12} fill={surface} />
      <Card x={240} y={40} w={135} h={44} lines={['TinyStories', '(Lab 3.3 split)']} size={12} fill={surface} />
      <Card x={395} y={40} w={135} h={44} lines={['Lab 6.2', 'CSV files']} size={12} fill={surface} />
      <path d="M110 84V122" stroke={edge} strokeWidth="1.5" fill="none" markerEnd="url(#arrow)" />
      <path d="M307 84V122" stroke={edge} strokeWidth="1.5" fill="none" markerEnd="url(#arrow)" />
      <path d="M462 84V122" stroke={edge} strokeWidth="1.5" fill="none" markerEnd="url(#arrow)" />

      {/* models */}
      {models.map((l, i) => (
        <g key={i}>
          <Card x={20} y={my(i)} w={180} h={64} lines={l} title size={12} />
          <line x1="200" y1={my(i) + 32} x2="218" y2={my(i) + 32} stroke={edge} strokeWidth="1.4" />
        </g>
      ))}
      <line x1="218" y1={my(0) + 32} x2="218" y2={my(2) + 32} stroke={edge} strokeWidth="1.4" />
      <path d={`M218 ${my(1) + 32}H238`} stroke={edge} strokeWidth="1.5" fill="none" markerEnd="url(#arrow)" />

      {/* harness */}
      <rect x="240" y="128" width="290" height="340" rx="8" fill={surface} stroke={accent} strokeWidth="1.9" />
      <text x="254" y="148" fontSize="13" fontWeight="700" fill={ink}>harness</text>
      <text x="254" y="164" fontSize="11.5" fontFamily={mono} fill={ink}>notebooks/src/lab-7-3-evals.py</text>
      {parts.map((l, i) => (
        <g key={i}>
          <rect x="254" y={178 + i * 57} width="262" height="50" rx="6" fill={bg} stroke={edge} strokeWidth="1.2" />
          <circle cx="272" cy={203 + i * 57} r="9" fill={accent} />
          <text x="272" y={207 + i * 57} textAnchor="middle" fontSize="11.5" fontWeight="700" fill={bg}>{i + 1}</text>
          {l.map((t, k) => (
            <text key={k} x="290" y={203 + i * 57 - (l.length - 1) * 7 + 4 + k * 14} fontSize="12" fill={ink}>{t}</text>
          ))}
        </g>
      ))}

      {/* files */}
      <path d="M530 290H556" stroke={edge} strokeWidth="1.5" fill="none" markerEnd="url(#arrow)" />
      <rect x="560" y="178" width="180" height="198" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
      <text x="572" y="198" fontSize="12" fontWeight="700" fill={ink}>writes, in</text>
      <text x="572" y="213" fontSize="11.5" fontFamily={mono} fill={ink}>data/lab-7-3-evals/</text>
      {files.map((f, i) => (
        <text key={f} x="572" y={238 + i * 17} fontSize="11.5" fontFamily={mono} fill={ink}>{f}</text>
      ))}

      {/* failure playgrounds */}
      <path d="M385 468V484" stroke={ink} strokeWidth="1.4" strokeDasharray="4 3" fill="none" />
      <rect x="20" y="484" width="720" height="40" rx="8" fill={tint} stroke={ink} strokeWidth="1.3" strokeDasharray="5 3" />
      <text x="32" y="508" fontSize="12" fill={ink}>
        <tspan fontWeight="700">failure playgrounds: </tspan>10a trained on the test, 10b different prompt format, 10c too few items
      </text>
    </svg>
  );
}
