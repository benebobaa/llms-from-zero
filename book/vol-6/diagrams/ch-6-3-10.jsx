// Ch 6.3, part 8: the cost of one forward pass of the target against the number of tokens in it (CUDA graph replay,
// context 200 tokens). Numbers come from ch-6-3-10.props.json (data/make-props.py, from verify-cost.csv).
import { C, logScale, linScale, Marker, halo } from './kit.jsx';

export default function Ch6310VerifyCost({ bit16 = [], nf4 = [], ratio16At9, ratio4At5, k }) {
  const { edge, grid, accent, cat2, ink, quiet, bg, tint } = C;
  const W = 760;
  const H = 404;
  const x0 = 70;
  const x1 = 470;
  const top = 90;
  const bot = 330;
  const X = logScale(1, 129, x0, x1);
  const Y = linScale(0, 50, bot, top);
  const f2 = (v) => Number(v).toFixed(2);
  const pts = (s) => s.map((p) => `${X(p.tokens)},${Y(p.ms)}`).join(' ');
  const at = (s, n) => s.find((p) => p.tokens === n);
  const last16 = bit16[bit16.length - 1];
  const last4 = nf4[nf4.length - 1];

  const Badge = ({ x, y, n }) => (
    <g>
      <circle cx={x} cy={y} r="8.5" fill={bg} stroke={ink} strokeWidth="1.6" />
      <text x={x} y={y + 4} textAnchor="middle" fontSize="11.5" fontWeight="700" fill={ink}>{n}</text>
    </g>
  );

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`Time of one forward pass of the target against the number of tokens in it, on a log axis from 1 to 129 tokens, measured with CUDA graph replay at a context of 200 tokens. The 16-bit target takes ${bit16.map((p) => f2(p.ms)).join(', ')} ms for ${bit16.map((p) => p.tokens).join(', ')} tokens; the 4-bit NF4 target takes ${nf4.map((p) => f2(p.ms)).join(', ')} ms. For the 16-bit target 9 tokens cost ${f2(ratio16At9)} times one token: the weights are read once, so checking five tokens is nearly free. For the 4-bit target 5 tokens cost ${f2(ratio4At5)} times one token, because the fused one-token kernel is not used for more than one token. Past about 33 tokens the arithmetic starts to count. A round with k = ${k} verifies ${k + 1} tokens`}
      fontSize="13"
    >
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Checking several tokens is nearly free in 16 bits, not in 4 bits
      </text>
      <text x="20" y="54" fontSize="12.5" fontWeight="600" fill={ink}>time of one forward pass of the target (ms)</text>
      <text x="20" y="70" fontSize="11.5" fill={quiet}>measured, replayed from a CUDA graph, context of 200 tokens</text>

      {/* shaded region */}
      <rect x={X(33)} y={top} width={x1 - X(33)} height={bot - top} fill={tint} />
      <text x={X(33) + 6} y={top + 16} fontSize="11.5" fill={ink}>arithmetic starts</text>
      <text x={X(33) + 6} y={top + 30} fontSize="11.5" fill={ink}>to count</text>

      {[0, 10, 20, 30, 40, 50].map((v) => (
        <g key={v}>
          <line x1={x0} y1={Y(v)} x2={x1} y2={Y(v)} stroke={grid} strokeWidth="1" />
          <text x={x0 - 6} y={Y(v) + 4} textAnchor="end" fontSize="11.5" fill={quiet}>{v}</text>
        </g>
      ))}
      <line x1={x0} y1={top} x2={x0} y2={bot} stroke={edge} strokeWidth="1.15" />
      <line x1={x0} y1={bot} x2={x1} y2={bot} stroke={edge} strokeWidth="1.15" />
      {bit16.map((p) => (
        <g key={p.tokens}>
          <line x1={X(p.tokens)} y1={bot} x2={X(p.tokens)} y2={bot + 4} stroke={edge} strokeWidth="1.1" />
          <text x={X(p.tokens)} y={bot + 17} textAnchor="middle" fontSize="11.5" fill={quiet}>{p.tokens}</text>
        </g>
      ))}
      <text x={(x0 + x1) / 2} y={bot + 38} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>tokens in the pass (log axis)</text>

      {/* k + 1 marker */}
      <line x1={X(k + 1)} y1={top} x2={X(k + 1)} y2={bot} stroke={ink} strokeWidth="1.3" strokeDasharray="5 3" />
      <text x={X(k + 1) + 5} y={top + 14} fontSize="11.5" fontWeight="700" fill={ink}>{`k = ${k}`}</text>
      <text x={X(k + 1) + 5} y={top + 28} fontSize="11.5" fill={ink}>{`${k + 1} tokens`}</text>

      {/* series */}
      <polyline points={pts(bit16)} fill="none" stroke={accent} strokeWidth="2" />
      <polyline points={pts(nf4)} fill="none" stroke={cat2} strokeWidth="2" strokeDasharray="6 3" />
      {bit16.map((p) => <Marker key={p.tokens} shape="circle" cx={X(p.tokens)} cy={Y(p.ms)} r={4.4} stroke={accent} />)}
      {nf4.map((p) => <Marker key={p.tokens} shape="square" filled={false} cx={X(p.tokens)} cy={Y(p.ms)} r={4.4} stroke={cat2} sw={1.8} />)}
      <text x={x1 + 12} y={Y(last16.ms) + 4} fontSize="12" fontWeight="700" fill={ink}>16-bit target</text>
      <text x={x1 + 12} y={Y(last16.ms) + 19} fontSize="11.5" fill={quiet}>solid, circles</text>
      <text x={x1 + 12} y={Y(last4.ms) + 4} fontSize="12" fontWeight="700" fill={ink}>4-bit (NF4) target</text>
      <text x={x1 + 12} y={Y(last4.ms) + 19} fontSize="11.5" fill={quiet}>dashed, squares</text>

      {/* badges */}
      <Badge x={X(9)} y={Y(at(bit16, 9).ms) + 19} n="1" />
      <Badge x={X(5)} y={Y(at(nf4, 5).ms) - 18} n="2" />

      {/* notes */}
      <Badge x={496} y={216} n="1" />
      <text x="512" y="212" fontSize="11.5" fill={ink}>{`16-bit: 9 tokens cost ${f2(ratio16At9)} x one`}</text>
      <text x="512" y="226" fontSize="11.5" fill={ink}>token (memory-bound: the</text>
      <text x="512" y="240" fontSize="11.5" fill={ink}>weights are read once)</text>
      <Badge x={496} y={278} n="2" />
      <text x="512" y="274" fontSize="11.5" fill={ink}>{`4-bit: 5 tokens cost ${f2(ratio4At5)} x one`}</text>
      <text x="512" y="288" fontSize="11.5" fill={ink}>token (the fused one-token</text>
      <text x="512" y="302" fontSize="11.5" fill={ink}>kernel is not used for more</text>
      <text x="512" y="316" fontSize="11.5" fill={ink}>than one token)</text>

      <text x="20" y={H - 14} fontSize="11.5" fill={quiet}>context 200 tokens, CUDA graph replay, median of 30; RTX 3060; Lab 6.3</text>
    </svg>
  );
}
