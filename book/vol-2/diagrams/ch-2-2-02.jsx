export default function Ch2202OneHotLookup() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const muted = 'var(--cds-chart-muted)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const words = ['cat', 'dog', 'car', 'sun'];
  const E = [
    ['0.5', '−1.0', '2.0'],
    ['0.6', '−0.8', '1.8'],
    ['−1.5', '2.0', '0.1'],
    ['1.2', '0.3', '−2.0'],
  ];
  const hot = 1; // dog

  const cw = 36; // one-hot cell width
  const oneX = 30;
  const tabX = 296;
  const tcw = 56; // table cell width
  const rowH = 30;
  const tabY = 116;
  const rowY = (i) => tabY + i * rowH;
  const hotMid = rowY(hot) + rowH / 2;
  const resX = 520;

  return (
    <svg
      viewBox="0 0 760 350"
      role="img"
      aria-label="Worked example: the one-hot row vector onehot(dog) equals 0, 1, 0, 0 with shape 4, times the table E with shape 4 by 3 whose rows are cat 0.5 minus 1.0 2.0, dog 0.6 minus 0.8 1.8, car minus 1.5 2.0 0.1, sun 1.2 0.3 minus 2.0, gives 0.6, minus 0.8, 1.8 with shape 3, which is exactly the dog row, so a lookup is a read, not a multiplication; the one-hot distance between any two words is square root of 2, cosine 0"
      fontSize="13"
    >
      <defs>
        <marker id="onehot-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        One-hot times the table equals a row lookup
      </text>

      {/* Side note */}
      <rect x="470" y="44" width="270" height="44" rx="6" fill={surface} stroke={edge} strokeWidth="1.1" />
      <text x="482" y="63" fontSize="11.5" fill={ink}>one-hot distance between any two words:</text>
      <text x="482" y="79" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>√2 = 1.4142; cosine 0</text>

      {/* One-hot vector */}
      <text x={oneX} y="102" fontSize="12.5" fontWeight="600" fill={ink}>onehot(dog)</text>
      <text x={oneX + cw * 4} y="102" textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>[4]</text>
      {words.map((w, i) => (
        <g key={`oh-${w}`}>
          <text x={oneX + i * cw + cw / 2} y={hotMid - 22} textAnchor="middle" fontSize="11.5" fill={i === hot ? ink : quiet} fontWeight={i === hot ? 600 : 400}>
            {w}
          </text>
          <rect
            x={oneX + i * cw}
            y={hotMid - 15}
            width={cw}
            height="30"
            fill={i === hot ? accent : surface}
            fillOpacity={i === hot ? 0.1 : 1}
            stroke={i === hot ? accent : edge}
            strokeWidth={i === hot ? 2 : 1.1}
          />
          <text
            x={oneX + i * cw + cw / 2}
            y={hotMid + 5}
            textAnchor="middle"
            fontSize="14"
            fontFamily={mono}
            fontWeight={i === hot ? 700 : 400}
            fill={i === hot ? ink : quiet}
          >
            {i === hot ? 1 : 0}
          </text>
        </g>
      ))}

      <text x="206" y={hotMid + 6} textAnchor="middle" fontSize="20" fontWeight="600" fill={ink}>×</text>

      {/* Table E */}
      <text x={tabX} y="102" fontSize="12.5" fontWeight="600" fill={ink}>table E</text>
      <text x={tabX + tcw * 3} y="102" textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>[4, 3]</text>
      {E.map((row, i) => (
        <g key={`row-${words[i]}`}>
          <text x={tabX - 8} y={rowY(i) + 19} textAnchor="end" fontSize="12.5" fontWeight={i === hot ? 700 : 400} fill={i === hot ? ink : quiet}>
            {words[i]}
          </text>
          {row.map((v, j) => (
            <g key={`c-${i}-${j}`}>
              <rect x={tabX + j * tcw} y={rowY(i)} width={tcw} height={rowH} fill={i === hot ? bg : surface} stroke={grid} strokeWidth="1" />
              <text
                x={tabX + j * tcw + tcw / 2}
                y={rowY(i) + 19}
                textAnchor="middle"
                fontSize="13"
                fontFamily={mono}
                fontWeight={i === hot ? 700 : 400}
                fill={i === hot ? ink : muted}
              >
                {v}
              </text>
            </g>
          ))}
          <text x={tabX + tcw * 3 + 8} y={rowY(i) + 19} fontSize="11.5" fontFamily={mono} fill={i === hot ? ink : quiet}>
            {i === hot ? '×1' : '×0'}
          </text>
        </g>
      ))}
      <rect
        x={tabX - 1}
        y={rowY(hot) - 1}
        width={tcw * 3 + 2}
        height={rowH + 2}
        fill={accent}
        fillOpacity="0.08"
        stroke={accent}
        strokeWidth="2.4"
      />
      <rect x={tabX} y={tabY} width={tcw * 3} height={rowH * 4} fill="none" stroke={edge} strokeWidth="1.2" />
      {/* redraw the dog row values on top of the tint */}
      {E[hot].map((v, j) => (
        <text key={`dog-${j}`} x={tabX + j * tcw + tcw / 2} y={rowY(hot) + 19} textAnchor="middle" fontSize="13" fontFamily={mono} fontWeight="700" fill={ink}>
          {v}
        </text>
      ))}

      <text x="500" y={hotMid + 6} textAnchor="middle" fontSize="20" fontWeight="600" fill={ink}>=</text>

      {/* Result */}
      <text x={resX + 6} y="102" fontSize="12.5" fontWeight="600" fill={ink}>result</text>
      <text x={resX + tcw * 3} y="102" textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>[3]</text>
      {E[hot].map((v, j) => (
        <g key={`res-${j}`}>
          <rect x={resX + j * tcw} y={hotMid - 15} width={tcw} height="30" fill={accent} fillOpacity="0.08" stroke={accent} strokeWidth="2" />
          <text x={resX + j * tcw + tcw / 2} y={hotMid + 5} textAnchor="middle" fontSize="13" fontFamily={mono} fontWeight="700" fill={ink}>
            {v}
          </text>
        </g>
      ))}
      <text x={resX + (tcw * 3) / 2} y={hotMid - 22} textAnchor="middle" fontSize="11.5" fill={quiet}>
        = the dog row
      </text>

      {/* Arrow under the product */}
      <path
        d={`M${tabX + tcw * 1.5} ${rowY(3) + rowH + 8}V274H${resX + tcw * 1.5}V${hotMid + 20}`}
        fill="none"
        stroke={accent}
        strokeWidth="1.5"
        markerEnd="url(#onehot-arrow)"
      />
      <text x={(tabX + tcw * 1.5 + resX + tcw * 1.5) / 2} y="294" textAnchor="middle" fontSize="12" fill={ink}>
        = row 2 of E: no multiplication needed, just a read
      </text>

      <text x="20" y="334" fontSize="12" fill={quiet}>
        nn.Embedding(V, d) does the read; the one-hot vector is never built
      </text>
    </svg>
  );
}
