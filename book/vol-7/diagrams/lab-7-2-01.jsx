// Lab 7.2: what you will build. The CSV names come from lab-7-2-01.props.json (data/make-props.py checks that each file exists in
// data/lab-7-2-cost/); the hourly prices are the quoted ones of assumptions-and-prices.csv. No measured number is drawn here.
import { C, mono, ArrowDefs } from './kit.jsx';

export default function Lab7201WhatYouWillBuild({ files = [], hourlyPrices = [] }) {
  const { edge, accent, ink, quiet, bg, surface } = C;
  const known = new Set(files);
  const f = (name) => (known.has(name) ? name : `${name} (missing)`);

  const bw = 220;
  const xs = [20, 270, 520];
  const r1 = 44;
  const h = 160;
  const r2 = 324;
  const prices = hourlyPrices.map((p) => p.toFixed(2)).join(', ');

  const stages = [
    { n: 1, x: xs[0], y: r1, title: 'Capacity and formula', lines: ['by hand: Lab 7.1 sweep', 'to a capacity table'], files: [f('capacity.csv')] },
    { n: 2, x: xs[1], y: r1, title: 'vllm serve + power meter', lines: ['127.0.0.1;', 'nvidia-smi -lms 200'], files: [f('idle-power.csv'), f('power-trace.csv')] },
    { n: 3, x: xs[2], y: r1, title: 'Measure under load', lines: ['open-loop sweep, closed', 'loops, seven request shapes'], files: [f('power-sweep.csv'), f('concurrency-power.csv'), f('shapes.csv')] },
    { n: 4, x: xs[0], y: r2, title: 'Fit the token costs', lines: ['GPU time and energy of an', 'input and an output token'], files: [f('token-cost-fit.csv'), f('token-cost-coefficients.csv')] },
    { n: 5, x: xs[1], y: r2, title: 'Cost calculator', lines: ['three hourly prices:', `${prices} dollars/h`, '(quoted, not this card)'], files: [f('cost-per-mtok.csv'), f('assumptions-and-prices.csv')] },
    {
      n: 6,
      x: xs[2],
      y: r2,
      title: 'Failure playground',
      lines: ['9a cost at peak', '9b prefill ignored', '9c per request vs per token'],
      files: [f('day-profile.csv'), f('day-summary.csv'), f('prefill-ignored.csv'), f('per-request-vs-per-token.csv')],
    },
  ];

  return (
    <svg
      viewBox="0 0 760 530"
      role="img"
      aria-label="What you will build in Lab 7.2: 1, the capacity table and the cost formula by hand from the Lab 7.1 sweep; 2, vllm serve on 127.0.0.1 with a power meter, nvidia-smi every 200 ms, with idle-power and power-trace files; 3, measurement under load: an open-loop sweep, closed loops and seven request shapes; 4, a fit of the token costs; 5, a cost calculator with three quoted hourly prices; 6, a failure playground with three wrong costs: 9a cost at peak, 9b prefill ignored, 9c per request against per token. Boxes 2 and 3 run as a notebook: the load generator and meter reader send HTTP to vllm serve, which drives the GPU, and the meter reads the GPU board power directly. Versions tested: vLLM 0.34.0, PyTorch 2.14.0, RTX 3060, driver 580.178.04, power limit 170 W. The notebook reads the CSV files without a GPU when LAB_REUSE_DIR is set."
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        What you will build in Lab 7.2
      </text>

      {/* connectors */}
      <g fill="none" stroke={edge} strokeWidth="1.4">
        <path d={`M${xs[0] + bw + 1} ${r1 + h / 2} H${xs[1] - 3}`} markerEnd="url(#arrow)" />
        <path d={`M${xs[1] + bw + 1} ${r1 + h / 2} H${xs[2] - 3}`} markerEnd="url(#arrow)" />
        <path d={`M720 ${r1 + h + 1} V312 H${xs[0] + bw / 2} V${r2 - 3}`} markerEnd="url(#arrow)" />
        <path d={`M${xs[0] + bw + 1} ${r2 + h / 2} H${xs[1] - 3}`} markerEnd="url(#arrow)" />
        <path d={`M${xs[1] + bw + 1} ${r2 + h / 2} H${xs[2] - 3}`} markerEnd="url(#arrow)" />
      </g>

      {stages.map((s) => {
        const hot = s.n === 3 || s.n === 6;
        return (
          <g key={s.n}>
            <rect x={s.x} y={s.y} width={bw} height={h} rx="8" fill={s.n === 3 ? surface : bg} stroke={hot ? accent : edge} strokeWidth={hot ? 1.8 : 1.3} />
            <circle cx={s.x + 20} cy={s.y + 22} r="11.5" fill={accent} />
            <text x={s.x + 20} y={s.y + 27} textAnchor="middle" fontSize="13" fontWeight="700" fill={bg}>
              {s.n}
            </text>
            <text x={s.x + 40} y={s.y + 27} fontSize="13.5" fontWeight="700" fill={ink}>
              {s.title}
            </text>
            {s.lines.map((t, i) => (
              <text key={t} x={s.x + 14} y={s.y + 50 + i * 15} fontSize="12" fill={quiet}>
                {t}
              </text>
            ))}
            {s.files.map((t, i) => (
              <text key={t} x={s.x + 14} y={s.y + 50 + (s.lines.length + 0.5) * 15 + i * 15} fontSize="11.5" fontFamily={mono} fill={ink}>
                {t}
              </text>
            ))}
          </g>
        );
      })}

      {/* under boxes 2 and 3: the run-time sketch */}
      <text x="270" y="216" fontSize="12.5" fontWeight="700" fill={ink}>
        boxes 2 and 3 at run time (one notebook, one GPU)
      </text>
      <rect x="270" y="226" width="124" height="44" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
      <text x="332" y="244" textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
        notebook
      </text>
      <text x="332" y="260" textAnchor="middle" fontSize="11.5" fill={ink}>
        load + meter reader
      </text>
      <rect x="450" y="226" width="110" height="44" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
      <text x="505" y="253" textAnchor="middle" fontSize="12.5" fontWeight="700" fontFamily={mono} fill={ink}>
        vllm serve
      </text>
      <rect x="610" y="226" width="90" height="44" rx="8" fill={bg} stroke={accent} strokeWidth="1.8" />
      <text x="655" y="253" textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
        GPU
      </text>
      <g fill="none" stroke={edge} strokeWidth="1.4">
        <path d="M396 248 H446" markerEnd="url(#arrow)" />
        <path d="M562 248 H606" markerEnd="url(#arrow)" />
        <path d="M655 272 V288 H332 V274" markerEnd="url(#arrow-dark)" />
      </g>
      <text x="421" y="240" textAnchor="middle" fontSize="11.5" fill={ink}>
        HTTP
      </text>
      <text x="494" y="285" textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink} stroke={bg} strokeWidth="3.5" paintOrder="stroke">
        board power
      </text>

      <rect x="20" y="226" width="224" height="44" rx="22" fill={bg} stroke={edge} strokeWidth="1.3" strokeDasharray="5 3" />
      <text x="132" y="245" textAnchor="middle" fontSize="11.5" fill={ink}>
        reads the CSV files without
      </text>
      <text x="132" y="259" textAnchor="middle" fontSize="11.5" fill={ink}>
        a GPU: LAB_REUSE_DIR
      </text>

      {/* versions */}
      <rect x="20" y="494" width="720" height="24" rx="12" fill={bg} stroke={edge} strokeWidth="1.2" />
      <text x="380" y="510" textAnchor="middle" fontSize="12" fill={ink}>
        Versions tested: vLLM 0.34.0, PyTorch 2.14.0, RTX 3060 (driver 580.178.04, limit 170 W)
      </text>
    </svg>
  );
}
