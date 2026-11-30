export default function Lab0101WhatYouWillBuild() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const starts = [
    { y: 66, title: 'Laptop', sub: 'CPU / Apple GPU' },
    { y: 142, title: 'Kaggle', sub: 'NVIDIA GPU' },
    { y: 218, title: 'Colab', sub: 'NVIDIA GPU' },
  ];

  const outputs = [
    { y: 54, h: 46, title: 'Device report', sub: 'Python, PyTorch, CPU / GPU' },
    { y: 112, h: 46, title: 'Results CSV', sub: 'lab-0-1-results.csv' },
    { y: 170, h: 46, title: 'Speed chart', sub: 'GFLOP/s vs matrix size n' },
  ];

  return (
    <svg
      viewBox="0 0 760 318"
      role="img"
      aria-label="What you will build in Lab 0.1: start from laptop, Kaggle, or Colab, run one notebook, and produce a device report, results CSV, speed chart, and two failure playgrounds"
      fontSize="13"
    >
      <defs>
        <marker
          id="lab0-arrow"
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
        What you will build in Lab 0.1
      </text>

      {/* Column captions */}
      <text x="24" y="52" fontSize="11.5" fontFamily={mono} fill={quiet}>
        STARTING POINTS
      </text>
      <text x="476" y="46" fontSize="11.5" fontFamily={mono} fill={quiet}>
        FOUR OUTPUTS
      </text>

      {/* Converging connectors: starts -> notebook */}
      <g fill="none" stroke={edge} strokeWidth="1.3">
        <path d="M210 95H234V171H258" markerEnd="url(#lab0-arrow)" />
        <path d="M210 171H258" markerEnd="url(#lab0-arrow)" />
        <path d="M210 247H234V171" />
      </g>

      {/* Branching connectors: notebook -> outputs */}
      <g fill="none" stroke={edge} strokeWidth="1.3">
        <path d="M426 171H450V77H474" markerEnd="url(#lab0-arrow)" />
        <path d="M450 135H474" markerEnd="url(#lab0-arrow)" />
        <path d="M450 193H474" markerEnd="url(#lab0-arrow)" />
        <path d="M450 171V264H474" markerEnd="url(#lab0-arrow)" />
      </g>

      {/* Left: Three starting points */}
      {starts.map((s) => (
        <g key={s.title}>
          <rect
            x="24"
            y={s.y}
            width="186"
            height="58"
            rx="8"
            fill={surface}
            stroke={edge}
            strokeWidth="1.25"
          />
          <text x="40" y={s.y + 24} fontSize="13" fontWeight="600" fill={ink}>
            {s.title}
          </text>
          <text x="40" y={s.y + 44} fontSize="11.5" fill={quiet}>
            {s.sub}
          </text>
        </g>
      ))}

      {/* Middle: One notebook */}
      <g>
        <rect
          x="260"
          y="120"
          width="166"
          height="102"
          rx="10"
          fill={accent}
          fillOpacity="0.1"
          stroke={accent}
          strokeWidth="2"
        />
        <text
          x="343"
          y="152"
          textAnchor="middle"
          fontSize="13.5"
          fontWeight="600"
          fill={ink}
        >
          One notebook
        </text>
        <text
          x="343"
          y="174"
          textAnchor="middle"
          fontSize="11.5"
          fontFamily={mono}
          fill={quiet}
        >
          lab-0-1-setup.ipynb
        </text>
        <text x="343" y="198" textAnchor="middle" fontSize="11.5" fill={quiet}>
          time n × n matmul
        </text>
      </g>

      {/* Right: First three outputs */}
      {outputs.map((o) => (
        <g key={o.title}>
          <rect
            x="476"
            y={o.y}
            width="260"
            height={o.h}
            rx="8"
            fill={bg}
            stroke={edge}
            strokeWidth="1.25"
          />
          <text x="492" y={o.y + 20} fontSize="13" fontWeight="600" fill={ink}>
            {o.title}
          </text>
          <text x="492" y={o.y + 37} fontSize="11.5" fill={quiet}>
            {o.sub}
          </text>
        </g>
      ))}

      {/* Right: Fourth output — Two failure playgrounds */}
      <g>
        <rect
          x="476"
          y="228"
          width="260"
          height="72"
          rx="8"
          fill={surface}
          stroke={accent}
          strokeWidth="1.35"
          strokeDasharray="4 3"
        />
        <text x="492" y="250" fontSize="13" fontWeight="600" fill={ink}>
          Two failure playgrounds
        </text>
        <text x="492" y="270" fontSize="11.5" fontFamily={mono} fill={quiet}>
          8a · impossible speed-up
        </text>
        <text x="492" y="288" fontSize="11.5" fontFamily={mono} fill={quiet}>
          8b · out of memory
        </text>
      </g>
    </svg>
  );
}
