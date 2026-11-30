export default function Lab1201WhatYouWillBuild() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const stages = [
    { x: 20, title: '1 · Value', l1: 'scalar autograd engine', l2: '+ * / ** exp log σ', l3: 'backward()', strong: true },
    { x: 206, title: '2 · Gradient check', l1: 'backprop vs nudging', l2: 'relative error < 1e-9', l3: '' },
    { x: 392, title: '3 · Retrain', l1: '20 students, lr 0.1', l2: 'same weights as Lab 1.1', l3: '' },
    { x: 578, title: '4 · Benchmark', l1: 'n = 2 … 512 inputs', l2: 'nudging vs backprop', l3: 'step-time.csv' },
  ];

  const playgrounds = [
    { x: 36, tag: '8a', title: 'forgotten reset', sub: 'gradients pile up each step' },
    { x: 270, tag: '8b', title: '= instead of +=', sub: 'x · x gives 3, not 6' },
    { x: 504, tag: '8c', title: 'wrong visit order', sub: 'x hears 9, not 18' },
  ];

  return (
    <svg
      viewBox="0 0 760 330"
      role="img"
      aria-label="What you will build in Lab 1.2: a Value class with backward(), a gradient check against numerical nudging, a retrain of the Lab 1.1 neuron with backprop, a step-time benchmark from 2 to 512 inputs, and three failure playgrounds 8a, 8b and 8c"
      fontSize="13"
    >
      <defs>
        <marker
          id="lab2-arrow"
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
        What you will build in Lab 1.2
      </text>

      {/* Pipeline connectors */}
      <g fill="none" stroke={edge} strokeWidth="1.35">
        <path d="M182 100H204" markerEnd="url(#lab2-arrow)" />
        <path d="M368 100H390" markerEnd="url(#lab2-arrow)" />
        <path d="M554 100H576" markerEnd="url(#lab2-arrow)" />
        <path d="M100 148V186" markerEnd="url(#lab2-arrow)" strokeDasharray="4 3" />
      </g>
      <text x="110" y="172" fontSize="11.5" fill={quiet}>
        break it three ways
      </text>

      {stages.map((s) => (
        <g key={s.title}>
          <rect
            x={s.x}
            y="54"
            width="162"
            height="94"
            rx="8"
            fill={s.strong ? accent : bg}
            fillOpacity={s.strong ? 0.1 : 1}
            stroke={s.strong ? accent : edge}
            strokeWidth={s.strong ? 1.75 : 1.25}
          />
          <text x={s.x + 81} y="80" textAnchor="middle" fontSize="13" fontWeight="600" fill={ink}>
            {s.title}
          </text>
          <text x={s.x + 81} y="102" textAnchor="middle" fontSize="11.5" fill={quiet}>
            {s.l1}
          </text>
          <text x={s.x + 81} y="120" textAnchor="middle" fontSize="11.5" fontFamily={s.strong ? mono : undefined} fill={quiet}>
            {s.l2}
          </text>
          {s.l3 && (
            <text x={s.x + 81} y="138" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
              {s.l3}
            </text>
          )}
        </g>
      ))}

      {/* Bottom band: three failure playgrounds */}
      <rect x="20" y="196" width="720" height="118" rx="10" fill={surface} stroke={accent} strokeWidth="1.25" strokeDasharray="4 3" />
      <text x="36" y="218" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={ink}>
        THREE FAILURE PLAYGROUNDS (SYMPTOM → DIAGNOSE → FIX)
      </text>

      {playgrounds.map((p) => (
        <g key={p.tag}>
          <rect x={p.x} y="232" width="220" height="66" rx="8" fill={bg} stroke={edge} strokeWidth="1.2" />
          <text x={p.x + 12} y="256" fontSize="12" fontWeight="600" fill={ink}>
            {p.tag} · {p.title}
          </text>
          <text x={p.x + 12} y="278" fontSize="11.5" fill={quiet}>
            {p.sub}
          </text>
        </g>
      ))}
    </svg>
  );
}
