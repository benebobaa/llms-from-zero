// Ch 6.3, part 6: one matrix-vector product, three implementations. Left: the data path of each (the extra trips of
// the own 4-bit version are hatched, in the warning tone). Right: time in microseconds on a log axis. Numbers come from
// ch-6-3-08.props.json (data/make-props.py, from dequant-microbench.csv).
import { C, grp, logScale, HatchDef } from './kit.jsx';

const warn = 'var(--cds-chart-status-warning)';

export default function Ch6308Dequant({ us = [], storedMB = [], errorPct = [], gbps = [], slower, faster, fewerBytes }) {
  const { edge, grid, accent, cat2, cat3, ink, quiet, bg, surface } = C;
  const W = 760;
  const H = 512;
  const f2 = (v) => Number(v).toFixed(2);
  const copyMB = f2(storedMB[0]);

  const cw = 96;
  const cg = 17;
  const chip = (x, y, lines, hatched = false, h = 36) => (
    <g key={`${x}-${y}`}>
      <rect x={x} y={y} width={cw} height={h} rx="6" fill={hatched ? 'url(#c63-08-hatch)' : bg} stroke={hatched ? warn : ink} strokeWidth={hatched ? 2 : 1.3} />
      {lines.map((t, i) => (
        <text key={i} x={x + cw / 2} y={y + h / 2 + 4 - ((lines.length - 1) * 7) + i * 14} textAnchor="middle" fontSize="11.5" fontWeight={hatched ? 700 : 400} fill={ink} stroke={hatched ? bg : 'none'} strokeWidth={hatched ? 4.5 : 0} paintOrder="stroke">{t}</text>
      ))}
    </g>
  );
  const arrow = (x1, y1, x2, y2, hot = false) => <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={hot ? warn : edge} strokeWidth={hot ? 2.2 : 1.5} strokeDasharray={hot ? '4 2.5' : undefined} markerEnd={hot ? 'url(#c63-08-warn)' : 'url(#arrow)'} />;
  const cx0 = 32;
  const col = (i) => cx0 + i * (cw + cg);

  const cards = [
    { y: 56, h: 84 },
    { y: 154, h: 156 },
    { y: 324, h: 84 },
  ];
  const X = logScale(10, 2000, 430, 722);
  const centers = cards.map((c) => c.y + c.h / 2);
  const bars = [
    { label: '16-bit F.linear', fill: accent, note: null },
    { label: 'own unpack, then multiply', fill: cat3, note: `${slower} x slower` },
    { label: 'bitsandbytes NF4 kernel', fill: cat2, note: null },
  ];

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`One matrix-vector product, three implementations. (a) 16-bit: read ${copyMB} MB, multiply, ${us[0]} microseconds. (b) our own 4-bit in PyTorch: read ${f2(storedMB[1])} MB, unpack, write a ${copyMB} MB 16-bit copy, read it again, multiply; ${grp(us[1], 1)} microseconds, ${slower} times slower than 16-bit, output error ${errorPct[1]} percent. (c) the fused bitsandbytes NF4 kernel: read ${f2(storedMB[2])} MB, unpack in registers, multiply; ${us[2]} microseconds, ${faster} times faster than 16-bit with ${fewerBytes} times fewer bytes, output error ${errorPct[2]} percent. The byte count is the same idea, the time is not: what is expensive is every trip of a tensor to memory`}
      fontSize="13"
    >
      <ArrowDefsLocal />
      <defs>
        <HatchDef id="c63-08-hatch" size={7} width={1} />
      </defs>
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        Fewer stored bytes only help if the multiply reads them packed
      </text>
      <text x="20" y="46" fontSize="12.5" fontWeight="600" fill={ink}>the data path</text>
      <text x="410" y="46" fontSize="12.5" fontWeight="600" fill={ink}>time of one product (microseconds, log axis)</text>

      {/* cards */}
      <rect x="20" y={cards[0].y} width="360" height={cards[0].h} rx="8" fill={surface} stroke={edge} strokeWidth="1.3" />
      <text x="32" y={cards[0].y + 20} fontSize="12.5" fontWeight="700" fill={ink}>(a) 16-bit F.linear</text>
      {chip(col(0), cards[0].y + 34, [`read ${copyMB} MB`])}
      {arrow(col(0) + cw + 1, cards[0].y + 52, col(1) - 1, cards[0].y + 52)}
      {chip(col(1), cards[0].y + 34, ['multiply'])}

      <rect x="20" y={cards[1].y} width="360" height={cards[1].h} rx="8" fill={surface} stroke={warn} strokeWidth="1.8" />
      <text x="32" y={cards[1].y + 20} fontSize="12.5" fontWeight="700" fill={ink}>(b) our own 4-bit, in PyTorch</text>
      {chip(col(0), cards[1].y + 34, [`read ${f2(storedMB[1])} MB`])}
      {arrow(col(0) + cw + 1, cards[1].y + 52, col(1) - 1, cards[1].y + 52)}
      {chip(col(1), cards[1].y + 34, ['unpack'])}
      {arrow(col(1) + cw + 1, cards[1].y + 52, col(2) - 1, cards[1].y + 52, true)}
      {chip(col(2), cards[1].y + 34, [`write ${copyMB} MB`, '16-bit copy'], true)}
      <path d={`M${col(2) + cw / 2} ${cards[1].y + 72} V${cards[1].y + 86} H${col(0) + cw / 2} V${cards[1].y + 98}`} fill="none" stroke={warn} strokeWidth="2.2" strokeDasharray="4 2.5" markerEnd="url(#c63-08-warn)" />
      {chip(col(0), cards[1].y + 100, ['read it again'], true, 36)}
      {arrow(col(0) + cw + 1, cards[1].y + 118, col(1) - 1, cards[1].y + 118, true)}
      {chip(col(1), cards[1].y + 100, ['multiply'])}
      <text x={col(2) - 2} y={cards[1].y + 108} fontSize="11.5" fill={ink}>hatched: extra</text>
      <text x={col(2) - 2} y={cards[1].y + 122} fontSize="11.5" fill={ink}>trips to memory</text>

      <rect x="20" y={cards[2].y} width="360" height={cards[2].h} rx="8" fill={surface} stroke={edge} strokeWidth="1.3" />
      <text x="32" y={cards[2].y + 20} fontSize="12.5" fontWeight="700" fill={ink}>(c) the fused kernel, bitsandbytes NF4</text>
      {chip(col(0), cards[2].y + 34, [`read ${f2(storedMB[2])} MB`])}
      {arrow(col(0) + cw + 1, cards[2].y + 52, col(1) - 1, cards[2].y + 52)}
      {chip(col(1), cards[2].y + 34, ['unpack in', 'registers'])}
      {arrow(col(1) + cw + 1, cards[2].y + 52, col(2) - 1, cards[2].y + 52)}
      {chip(col(2), cards[2].y + 34, ['multiply'])}

      {/* bars */}
      {[10, 100, 1000].map((v) => (
        <g key={v}>
          <line x1={X(v)} y1="56" x2={X(v)} y2="414" stroke={grid} strokeWidth="1" />
          <text x={X(v)} y="432" textAnchor="middle" fontSize="11.5" fill={quiet}>{grp(v)}</text>
        </g>
      ))}
      <line x1={X(10)} y1="56" x2={X(10)} y2="414" stroke={edge} strokeWidth="1.15" />
      <line x1={X(10)} y1="414" x2={X(2000)} y2="414" stroke={edge} strokeWidth="1.15" />
      <text x={X(2000)} y="432" textAnchor="middle" fontSize="11.5" fill={quiet}>2,000</text>
      <text x={(X(10) + X(2000)) / 2} y="450" textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>microseconds</text>
      {bars.map((b, i) => {
        const cy = centers[i];
        const bw = X(us[i]) - X(10);
        return (
          <g key={i}>
            <text x={X(10) + 6} y={cy - 20} fontSize="11.5" fill={ink}>
              <tspan fontWeight="700">{`${b.label}: ${grp(us[i], 1)} µs`}</tspan>
              {b.note && <tspan dx="6" fontWeight="700">{`(${b.note})`}</tspan>}
            </text>
            <rect x={X(10)} y={cy - 12} width={bw} height="22" fill={b.fill} stroke={ink} strokeWidth="1.4" />
            <text x={X(10) + 6} y={cy + 28} fontSize="11.5" fill={ink}>{`${f2(storedMB[i])} MB stored; output error ${errorPct[i]} %`}</text>
            {i === 2 && (
              <text x={X(10) + 6} y={cy + 44} fontSize="11.5" fontWeight="700" fill={ink}>{`${faster} x faster than 16-bit, with ${fewerBytes} x fewer bytes`}</text>
            )}
            {i === 0 && <text x={X(10) + 6} y={cy + 44} fontSize="11.5" fill={quiet}>{`${gbps[0]} GB/s effective`}</text>}
          </g>
        );
      })}

      <text x="20" y={H - 28} fontSize="11.5" fill={quiet}>one [8960, 1536] matrix (model.layers.10.mlp.up_proj), vector of 1,536; median of 7 loops of 50 timed with</text>
      <text x="20" y={H - 12} fontSize="11.5" fill={quiet}>CUDA events; Lab 6.3</text>
    </svg>
  );
}

function ArrowDefsLocal() {
  return (
    <defs>
      <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M0 0L10 5L0 10z" fill={C.edge} />
      </marker>
      <marker id="c63-08-warn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M0 0L10 5L0 10z" fill={warn} />
      </marker>
    </defs>
  );
}
