// Prefill vs decode: the shape of the work. Numbers come from ch-6-1-02.props.json (data/make-props.py, from
// data/models.json, the Lab 4.1 bandwidth/matmul CSVs and the Lab 6.1 ttft.csv). Tiles are schematic: only the
// prefill tile's height is proportional to P (4,096 rows against 1,536 columns).
import { C, mono, grp, Pill } from './kit.jsx';

export default function Ch6102PrefillVsDecode({ facts }) {
  const { edge, grid, cat2, cat4, ink, quiet, bg, surface } = C;
  const f = facts;
  const d = f.dModel;
  const P = 4096;

  const side = 80;
  const gap = 24;
  const cy = 197;
  const tall = (P / d) * side; // 213 px
  const colX = [26, 446];
  const midX = 380;

  const tiles = (x0, rows) => {
    const h = rows === 'tall' ? tall : 6;
    const xs = [x0, x0 + side + gap, x0 + 2 * (side + gap)];
    return (
      <g>
        {/* x */}
        <rect x={xs[0]} y={cy - h / 2} width={side} height={h} fill={cat2} stroke={ink} strokeWidth="1.2" />
        {/* W */}
        <rect x={xs[1]} y={cy - side / 2} width={side} height={side} fill={cat4} stroke={ink} strokeWidth="1.2" />
        <text x={xs[1] + side / 2} y={cy - 2} textAnchor="middle" fontSize="15" fontWeight="600" fill={ink}>
          W
        </text>
        <text x={xs[1] + side / 2} y={cy + 15} textAnchor="middle" fontSize="11.5" fill={ink}>
          {`${grp(d)} × ${grp(d)}`}
        </text>
        {/* y */}
        <rect x={xs[2]} y={cy - h / 2} width={side} height={h} fill={cat2} stroke={ink} strokeWidth="1.2" />
        {rows === 'tall' && (
          <>
            <text x={xs[0] + side / 2} y={cy + 5} textAnchor="middle" fontSize="15" fontWeight="600" fill={bg}>
              x
            </text>
            <text x={xs[2] + side / 2} y={cy + 5} textAnchor="middle" fontSize="15" fontWeight="600" fill={bg}>
              y
            </text>
          </>
        )}
        {rows !== 'tall' && (
          <>
            <text x={xs[0] + side / 2} y={cy - 12} textAnchor="middle" fontSize="12" fill={ink}>
              x, one row
            </text>
            <text x={xs[2] + side / 2} y={cy - 12} textAnchor="middle" fontSize="12" fill={ink}>
              y, one row
            </text>
          </>
        )}
        {/* operators */}
        <text x={xs[0] + side + gap / 2} y={cy + 6} textAnchor="middle" fontSize="18" fill={ink}>
          ×
        </text>
        <text x={xs[1] + side + gap / 2} y={cy + 6} textAnchor="middle" fontSize="18" fill={ink}>
          =
        </text>
      </g>
    );
  };

  const tableTop = 334;
  const rows = [
    ['input x', '[1, P, 1536]', '[1, 1, 1536]'],
    ['weight W', '[1536, 1536]', '[1536, 1536]'],
    ['output y', '[1, P, 1536]', '[1, 1, 1536]'],
    ['uses of each weight', 'P', '1'],
  ];

  const blockY = 478;
  const prefillX = 20;
  const decodeX = 440;

  return (
    <svg
      viewBox="0 0 760 640"
      role="img"
      aria-label={`Prefill against decode with the same weight matrix W of ${grp(d)} by ${grp(d)}. Prefill multiplies W by a tall matrix x of P prompt tokens, here 4,096, so each weight is read once and used for P tokens: ${f.flopPerBytePerToken} times P FLOP per byte, above the float16 ridge of ${f.ridgeFp16} for P above about ${f.ridgePromptTokens}, so compute-bound; measured, 4,096 tokens take ${f.ttft4096Ms} ms, ${grp(f.prefillTokPerS4096)} tokens per second. Decode multiplies W by one row, so each weight is read once and used for one token: about 1 FLOP per byte, memory-bound; reading ${grp(f.weightsBytes)} bytes takes ${f.ceilingMs} ms at ${f.bandwidthGBs} GB per second, at most ${f.ceilingTokPerS} tokens per second`}
      fontSize="13"
    >
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Same weights, different shapes: prefill reuses each weight P times, decode once
      </text>

      {/* column headers */}
      <text x={colX[0] + 144} y="58" textAnchor="middle" fontSize="15" fontWeight="600" fill={ink}>
        Prefill
      </text>
      <text x={colX[0] + 144} y="74" textAnchor="middle" fontSize="12" fill={quiet}>
        all P prompt tokens at once
      </text>
      <text x={colX[1] + 144} y="58" textAnchor="middle" fontSize="15" fontWeight="600" fill={ink}>
        Decode
      </text>
      <text x={colX[1] + 144} y="74" textAnchor="middle" fontSize="12" fill={quiet}>
        one new token per step
      </text>
      <line x1="380" y1="48" x2="380" y2={tableTop - 10} stroke={grid} strokeWidth="1" strokeDasharray="3 3" />

      {tiles(colX[0], 'tall')}
      {tiles(colX[1], 'thin')}
      <text x="14" y={cy} textAnchor="middle" fontSize="12" fill={ink} transform={`rotate(-90 14 ${cy})`}>
        P = 4,096 tokens
      </text>
      <text x={colX[1] + side / 2} y={cy + 26} textAnchor="middle" fontSize="12" fill={ink}>
        1 token
      </text>

      {/* table of dimensions: labels in the gutter, values under each column */}
      <rect x="20" y={tableTop} width="720" height="110" rx="8" fill={surface} stroke={edge} strokeWidth="1.1" />
      <text x={midX} y={tableTop + 20} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" letterSpacing="0.06em" fill={quiet}>
        DIMENSIONS
      </text>
      {rows.map(([label, a, b], i) => {
        const y = tableTop + 42 + i * 21;
        const last = i === rows.length - 1;
        return (
          <g key={label}>
            <text x={midX} y={y} textAnchor="middle" fontSize="12" fontWeight={last ? '600' : '400'} fill={quiet}>
              {label}
            </text>
            <text x="170" y={y} textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight={last ? '600' : '400'} fill={ink}>
              {a}
            </text>
            <text x="590" y={y} textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight={last ? '600' : '400'} fill={ink}>
              {b}
            </text>
          </g>
        );
      })}

      {/* prefill text */}
      <g>
        <text x={prefillX} y={blockY} fontSize="12.5" fill={ink}>
          each weight read once, used for P tokens
        </text>
        <text x={prefillX} y={blockY + 20} fontSize="12.5" fontFamily={mono} fontWeight="600" fill={ink}>
          {`FLOP per byte = ${f.flopPerBytePerToken} × P`}
        </text>
        <Pill x={prefillX + 236} y={blockY + 6} w={64} h={20} text="formula" style="dashed" size={11} />
        <text x={prefillX} y={blockY + 42} fontSize="12.5" fill={ink}>
          {`above the float16 ridge (${f.ridgeFp16}) for P above`}
        </text>
        <text x={prefillX} y={blockY + 60} fontSize="12.5" fontWeight="600" fill={ink}>
          {`about ${f.ridgePromptTokens}: compute-bound`}
        </text>
        <Pill x={prefillX} y={blockY + 76} w={64} h={20} text="measured" style="solid" size={11} />
        <text x={prefillX + 74} y={blockY + 90} fontSize="12.5" fill={ink}>
          {`4,096 tokens: ${f.ttft4096Ms.toFixed(2)} ms,`}
        </text>
        <text x={prefillX + 74} y={blockY + 108} fontSize="12.5" fill={ink}>
          {`${grp(f.prefillTokPerS4096)} tokens/s`}
        </text>
      </g>

      {/* decode text */}
      <g>
        <text x={decodeX} y={blockY} fontSize="12.5" fill={ink}>
          each weight read once, used for 1 token
        </text>
        <text x={decodeX} y={blockY + 20} fontSize="12.5" fontFamily={mono} fontWeight="600" fill={ink}>
          about 1 FLOP per byte
        </text>
        <text x={decodeX} y={blockY + 42} fontSize="12.5" fontWeight="600" fill={ink}>
          far left of the ridge: memory-bound
        </text>
        <text x={decodeX} y={blockY + 60} fontSize="12.5" fill={ink}>
          {`reads ${grp(f.weightsBytes)} B`}
        </text>
        <text x={decodeX} y={blockY + 78} fontSize="12.5" fill={ink}>
          {`→ ${f.ceilingMs.toFixed(2)} ms at ${f.bandwidthGBs} GB/s`}
        </text>
        <Pill x={decodeX + 236} y={blockY + 64} w={64} h={20} text="formula" style="dashed" size={11} />
        <text x={decodeX} y={blockY + 96} fontSize="12.5" fontWeight="600" fill={ink}>
          {`→ at most ${f.ceilingTokPerS} tokens/s`}
        </text>
      </g>

      <text x="20" y="630" fontSize="11.5" fill={quiet}>
        Intensity and ridge: Ch 4.1. Tiles are schematic; only the prefill tile's height is to scale. RTX 3060, float16; Lab 6.1.
      </text>
    </svg>
  );
}
