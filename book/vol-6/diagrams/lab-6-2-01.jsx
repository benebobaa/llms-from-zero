// Lab 6.2: what you will build. Numbers come from lab-6-2-01.props.json (data/make-props.py, from the Lab 6.2 CSVs;
// RTX 3060, float16, vLLM 0.34.0).
import { C, ArrowDefs } from './kit.jsx';

export default function Lab6201WhatYouWillBuild({ batchMin, batchMax, slotPct, concurrencyMax, mixRequests }) {
  const { edge, accent, ink, quiet, bg, surface } = C;
  const bw = 136;
  const gap = 10;
  const bx = (i) => 20 + i * (bw + gap);
  const top = 50;
  const bh = 206;

  const steps = [
    { title: ['Batched', 'decode loop'], lines: ['hand-written', `batch ${batchMin} to ${batchMax}`], file: ['hand-loop-', 'batch.csv'] },
    { title: ['Static', 'batches'], lines: [`${mixRequests} requests in`, 'batches of 8', `${slotPct} % useful slots`], file: ['static-vs-', 'continuous.csv'] },
    { title: ['PagedCache'], lines: ['free list,', 'page tables,', 'refcounts,', 'copy on write'], file: ['paging-waste.csv'] },
    { title: ['vLLM server +', 'load generator'], lines: [`closed loop of C`, `users, C = 1 to ${concurrencyMax}`, 'TTFT and TPOT'], file: ['concurrency.csv', 'requests-raw.csv', 'prefix-cache.csv', 'server-startup.csv'], strong: true },
    { title: ['Failure', 'playground'], lines: ['9a memory setting', '9b context too large', 'for the cache', '9c one long prompt'], file: ['failure-startup.csv', 'long-prompt-stall.csv'] },
  ];

  return (
    <svg
      viewBox="0 0 760 450"
      role="img"
      aria-label={`Lab 6.2, what you will build, left to right in five steps. 1: a batched decode loop written by hand, batch ${batchMin} to ${batchMax}. 2: static batches of 8 on a mixed workload of ${mixRequests} requests, where ${slotPct} percent of the slots do useful work. 3: a PagedCache with a free list, page tables, reference counts and copy on write. 4: a vLLM server on 127.0.0.1 and a load generator, a closed loop of up to ${concurrencyMax} users measuring time to first token and time per token; the notebook starts and stops the server process, which listens on the loopback address only and uses the GPU. 5: the failure playground, a memory setting, a context too large for the cache, and one long prompt. Versions tested: vLLM 0.34.0, PyTorch 2.14.0+cu130, RTX 3060`}
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Lab 6.2: first batch by hand, then build the paged cache, then measure a real engine and break it
      </text>
      {steps.map((s, i) => (
        <g key={i}>
          <rect x={bx(i)} y={top} width={bw} height={bh} rx="8" fill={s.strong ? surface : bg} stroke={s.strong ? accent : edge} strokeWidth={s.strong ? 1.9 : 1.3} />
          <circle cx={bx(i) + 18} cy={top + 20} r="11" fill={accent} />
          <text x={bx(i) + 18} y={top + 25} textAnchor="middle" fontSize="13" fontWeight="700" fill={bg}>
            {i + 1}
          </text>
          {s.title.map((t, k) => (
            <text key={t} x={bx(i) + 36} y={top + 18 + k * 16} fontSize="13" fontWeight="700" fill={ink}>
              {t}
            </text>
          ))}
          {s.lines.map((t, k) => (
            <text key={t} x={bx(i) + 12} y={top + 62 + k * 16} fontSize="12" fill={ink}>
              {t}
            </text>
          ))}
          <line x1={bx(i) + 10} y1={top + bh - 14 - s.file.length * 14} x2={bx(i) + bw - 10} y2={top + bh - 14 - s.file.length * 14} stroke={edge} strokeWidth="1" strokeDasharray="2 3" />
          {s.file.map((t, k) => (
            <text key={t} x={bx(i) + 12} y={top + bh - 10 - (s.file.length - 1 - k) * 14 - 0} fontSize="11.5" fill={quiet}>
              {t}
            </text>
          ))}
          {i < steps.length - 1 && <path d={`M${bx(i) + bw + 1} ${top + bh / 2}H${bx(i + 1) - 1}`} stroke={edge} strokeWidth="1.5" markerEnd="url(#arrow)" fill="none" />}
        </g>
      ))}

      {/* under box 4: the server sketch */}
      <path d={`M${bx(3) + bw / 2} ${top + bh}V296`} stroke={edge} strokeWidth="1.3" strokeDasharray="4 3" fill="none" />
      <text x="20" y="288" fontSize="12.5" fontWeight="600" fill={ink}>
        inside step 4
      </text>
      <rect x="206" y="296" width="124" height="72" rx="6" fill={bg} stroke={ink} strokeWidth="1.3" />
      <text x="268" y="326" textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
        notebook
      </text>
      <text x="268" y="343" textAnchor="middle" fontSize="12" fill={ink}>
        (the client)
      </text>
      <path d="M330 332H410" stroke={edge} strokeWidth="1.5" markerEnd="url(#arrow)" fill="none" />
      <text x="370" y="324" textAnchor="middle" fontSize="11.5" fill={ink}>
        HTTP stream
      </text>
      <rect x="412" y="296" width="214" height="72" rx="6" fill={surface} stroke={ink} strokeWidth="1.5" />
      <text x="519" y="318" textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>
        vllm serve process
      </text>
      <text x="519" y="336" textAnchor="middle" fontSize="12" fill={ink}>
        127.0.0.1 only (loopback)
      </text>
      <text x="519" y="355" textAnchor="middle" fontSize="11.5" fontStyle="italic" fill={ink}>
        started and stopped by the notebook
      </text>
      <path d="M626 332H662" stroke={edge} strokeWidth="1.5" markerEnd="url(#arrow)" fill="none" />
      <rect x="664" y="296" width="76" height="72" rx="6" fill={bg} stroke={ink} strokeWidth="1.5" />
      <text x="702" y="337" textAnchor="middle" fontSize="13" fontWeight="700" fill={ink}>
        GPU
      </text>

      <rect x="20" y="400" width="720" height="32" rx="6" fill={surface} stroke={edge} strokeWidth="1.1" />
      <text x="380" y="421" textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
        Versions tested: vLLM 0.34.0, PyTorch 2.14.0+cu130, RTX 3060
      </text>
    </svg>
  );
}
