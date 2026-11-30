// Ch 6.3, part 2: per-tensor, per-row and per-group scales. The grids are schematic; the bits-per-weight formula and the
// eight-number example (the chapter's worked numbers, not measured) are computed here.
import { C, halo } from './kit.jsx';

const WEIGHTS = [0.12, -0.31, 0.05, 0.27, -0.08, 0.19, -0.22, 1.6];

export default function Ch6303Scales() {
  const { edge, accent, cat3, cat4, ink, quiet, bg, tint } = C;
  const W = 760;
  const H = 520;
  const bits = (n) => 4 + 16 / n;
  const ROW = 1536; // the serving model's hidden size: weights in one row of a 1,536-wide matrix
  const TENSOR = 8960 * 1536; // the feed-forward matrix of Lab 6.3's microbenchmark

  // the eight-number example: one scale vs two groups of four
  const q = (w, s) => Math.round(w / s) * s;
  const sOne = Math.max(...WEIGHTS.map(Math.abs)) / 7;
  const groups = [WEIGHTS.slice(0, 4), WEIGHTS.slice(4)];
  const sG = groups.map((g) => Math.max(...g.map(Math.abs)) / 7);
  const errOne = WEIGHTS.map((w) => Math.abs(w - q(w, sOne)));
  const errG = groups.flatMap((g, k) => g.map((w) => Math.abs(w - q(w, sG[k]))));
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  const ints = groups.flatMap((g, k) => g.map((w) => Math.round(w / sG[k])));

  const pw = 232;
  const gx = (i) => 20 + i * (pw + 12);
  const cw = 24;
  const ch = 17;
  const panels = [
    { title: ['per tensor:', 'one scale for everything'], cost: [`${bits(TENSOR).toFixed(3)} bits per weight`, '(one scale for the whole matrix)'] },
    { title: ['per row:', 'one scale per row'], cost: [`${bits(ROW).toFixed(2)} bits per weight`, `(one scale per row of ${ROW.toLocaleString('en-US')})`] },
    { title: ['per group of g:', 'one scale per g consecutive weights'], cost: [`g = 128: ${bits(128).toFixed(3)}; g = 32: ${bits(32).toFixed(1)};`, `g = 16: ${bits(16).toFixed(1)} bits per weight`] },
  ];

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`Per-tensor, per-row and per-group scales. Three schematic 4 by 8 grids of weights, each with its scales drawn as bands: one scale for the whole tensor, with one outlier cell marked; one scale per row; one scale per group of g consecutive weights in a row (g = 128 in the real model, 4 cells drawn). More scales follow the data more closely, at the cost of a 16-bit scale each: bits per weight = 4 + 16 / (number of weights per scale), which is ${bits(TENSOR).toFixed(3)} with one scale, ${bits(ROW).toFixed(2)} per row of ${ROW}, ${bits(128).toFixed(3)} for g = 128, ${bits(32).toFixed(1)} for g = 32 and ${bits(16).toFixed(1)} for g = 16. The eight-number example in two groups of four has the scales ${sG[0].toFixed(4)} and ${sG[1].toFixed(4)}; the mean error falls from ${mean(errOne).toFixed(3)} with one scale to ${mean(errG).toFixed(3)} with two groups`}
      fontSize="13"
    >
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        More scales follow the data more closely, at 16 bits per scale
      </text>
      {panels.map((p, pi) => {
        const x0 = gx(pi) + (pi === 1 ? 30 : 20);
        const top = 108;
        return (
          <g key={pi}>
            <rect x={gx(pi)} y="40" width={pw} height="178" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" />
            <text x={gx(pi) + 12} y="60" fontSize="13" fontWeight="700" fill={ink}>{p.title[0]}</text>
            <text x={gx(pi) + 12} y="76" fontSize="11.5" fill={ink}>{p.title[1]}</text>
            {Array.from({ length: 4 }, (_, r) =>
              Array.from({ length: 8 }, (_, c) => {
                let fill = tint;
                if (pi === 0) fill = cat4;
                if (pi === 1) fill = r % 2 === 0 ? cat4 : tint;
                if (pi === 2) fill = Math.floor(c / 4) % 2 === 0 ? cat4 : tint;
                if (pi === 2 && r % 2 === 1) fill = Math.floor(c / 4) % 2 === 0 ? tint : cat4;
                return <rect key={`${r}-${c}`} x={x0 + c * cw} y={top + r * ch} width={cw} height={ch} fill={fill} stroke={edge} strokeWidth="0.8" />;
              })
            )}
            {/* the scales */}
            {pi === 0 && (
              <g>
                <rect x={x0} y={top - 14} width={8 * cw} height="8" fill={accent} />
                <text x={x0 + 8 * cw + 4} y={top - 6} fontSize="11.5" fontWeight="700" fill={ink} />
                <text x={x0 + 4 * cw} y={top - 18} textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>one scale s</text>
              </g>
            )}
            {pi === 1 &&
              Array.from({ length: 4 }, (_, r) => (
                <g key={r}>
                  <rect x={x0 - 11} y={top + r * ch + 2} width="7" height={ch - 4} fill={accent} />
                  <text x={x0 - 14} y={top + r * ch + ch - 4} textAnchor="end" fontSize="11.5" fontWeight="700" fill={ink}>{`s${r + 1}`}</text>
                </g>
              ))}
            {pi === 2 &&
              Array.from({ length: 4 }, (_, r) =>
                [0, 1].map((gi) => (
                  <g key={`${r}-${gi}`}>
                    <rect x={x0 + gi * 4 * cw + 2} y={top + r * ch + ch - 4} width={4 * cw - 4} height="3.5" fill={accent} />
                  </g>
                ))
              )}
            {pi === 2 && (
              <g>
                <text x={x0 + 2 * cw} y={top - 6} textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>one group</text>
                <text x={x0 + 6 * cw} y={top - 6} textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>one group</text>
              </g>
            )}
            {pi === 0 && (
              <g>
                <rect x={x0 + 5 * cw} y={top + 1 * ch} width={cw} height={ch} fill={bg} stroke={ink} strokeWidth="1.6" />
                <text x={x0 + 5 * cw + cw / 2} y={top + 1 * ch + 14} textAnchor="middle" fontSize="15" fontWeight="700" fill={ink}>*</text>
              </g>
            )}
            <text x={x0} y={top + 4 * ch + 15} fontSize="11.5" fill={quiet}>
              {pi === 0 ? '* an outlier cell' : pi === 1 ? 'schematic: 4 x 8 cells' : 'schematic: 4 cells drawn per group'}
            </text>
            {pi === 2 && (
              <text x={x0} y={top + 4 * ch + 29} fontSize="11.5" fill={quiet}>
                real groups: g = 128 weights
              </text>
            )}
            <text x={gx(pi) + 12} y="236" fontSize="12" fontWeight="700" fill={ink}>{p.cost[0]}</text>
            <text x={gx(pi) + 12} y="251" fontSize="11.5" fill={ink}>{p.cost[1]}</text>
          </g>
        );
      })}
      <text x="20" y="278" fontSize="12.5" fill={ink} fontFamily="ui-monospace, Menlo, Consolas, monospace">
        bits per weight = 4 + 16 / (number of weights per scale)
      </text>

      {/* the eight-number example */}
      <text x="20" y="312" fontSize="12.5" fontWeight="700" fill={ink}>the eight numbers again, int4: one scale, or two groups of four</text>
      {[0, 1].map((gi) => {
        const bx = 20 + gi * 360;
        return (
          <g key={gi}>
            <rect x={bx} y="324" width="344" height="92" rx="8" fill={bg} stroke={edge} strokeWidth="1.3" strokeDasharray={gi === 0 ? undefined : '5 3'} />
            <text x={bx + 12} y="344" fontSize="12.5" fontWeight="700" fill={ink}>{`group ${gi + 1}: scale ${sG[gi].toFixed(4)}`}</text>
            {groups[gi].map((w, k) => {
              const cx = bx + 12 + k * 82;
              const idx = gi * 4 + k;
              return (
                <g key={k}>
                  <rect x={cx} y="354" width="74" height="52" rx="4" fill={gi === 0 ? tint : cat4} stroke={ink} strokeWidth="1" />
                  <text x={cx + 37} y="371" textAnchor="middle" fontSize="12.5" fontWeight="700" fill={ink}>{w}</text>
                  <text x={cx + 37} y="386" textAnchor="middle" fontSize="11.5" fill={ink}>{`q = ${ints[idx]}`}</text>
                  <text x={cx + 37} y="400" textAnchor="middle" fontSize="11.5" fill={ink}>{`err ${errG[idx].toFixed(3)}`}</text>
                </g>
              );
            })}
          </g>
        );
      })}
      <rect x="20" y="428" width="724" height="62" rx="8" fill={tint} stroke={ink} strokeWidth="1.3" />
      <text x="32" y="448" fontSize="12.5" fontWeight="700" fill={ink}>{`mean error ${mean(errOne).toFixed(3)} (one scale ${sOne.toFixed(4)}) -> ${mean(errG).toFixed(3)} (two groups)`}</text>
      <text x="32" y="466" fontSize="12" fill={ink}>the small weights get their own scale, so they are rounded on a finer grid; the price is one more</text>
      <text x="32" y="482" fontSize="12" fill={ink}>16-bit number per group</text>
    </svg>
  );
}
