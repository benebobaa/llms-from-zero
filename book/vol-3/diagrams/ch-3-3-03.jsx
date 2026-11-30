// From text to training windows. Counts come from ch-3-3-03.props.json (data/make-props.py, from
// data/lab-3-3-tinygpt/config.json). The words in the squares are an illustration (also in the props file).
import { C, mono, grp, ArrowDefs } from './kit.jsx';

// A stack of n stories drawn as offset cards; the top card has grey text lines.
function Stack({ x, y, w, h, n, fill = C.bg, stroke = C.edge, dash }) {
  const cards = [];
  for (let i = n - 1; i >= 0; i--) {
    cards.push(
      <rect key={i} x={x + i * 5} y={y + i * 4} width={w} height={h} rx="5" fill={fill} stroke={stroke} strokeWidth="1.3" strokeDasharray={dash} />
    );
  }
  const lines = Math.max(2, Math.floor((h - 12) / 9));
  return (
    <g>
      {cards}
      {Array.from({ length: lines }).map((_, i) => (
        <line key={i} x1={x + 8} y1={y + 10 + i * 9} x2={x + w - 8 - (i % 3) * 10} y2={y + 10 + i * 9} stroke={C.muted} strokeWidth="2" />
      ))}
    </g>
  );
}

export default function Ch3303Windows({
  stories = 0, trainStories = 0, valStories = 0, trainTokens = 0, valTokens = 0, trainMB = 0, mbSlice = 0,
  T = 0, B = 0, storyTokens = [], windowTokens = [],
}) {
  const title = `From text to training windows: ${grp(stories)} stories are shuffled with a fixed seed into ${grp(trainStories)} training and ${grp(valStories)} validation stories, each set becomes one ribbon of token IDs with an end-of-story token between stories, and a training example is a random window of the ribbon with the same window shifted by one as the target.`;
  const eot = '<|endoftext|>';
  const sw = 32; // square width in the ribbons
  const sx = 20;
  const sy = 228;
  // ribbon 2: 18 train squares, a break, 3 validation squares
  const trainSq = 18;
  const eotAt = 15;
  const valX = 640;
  // ribbon 3
  const w3 = 36;
  const y3 = 372;
  const inStart = 4;
  const inLen = 8;
  const eot3 = 7;
  const sectionHead = (y, n, t) => (
    <g>
      <circle cx="30" cy={y - 4} r="10" fill={C.ink} />
      <text x="30" y={y} textAnchor="middle" fontSize="12" fontWeight="700" fill={C.bg}>{n}</text>
      <text x="48" y={y} fontSize="13.5" fontWeight="700" fill={C.ink}>{t}</text>
    </g>
  );

  return (
    <svg viewBox="0 0 760 578" role="img" aria-label={title} fontSize="12">
      <title>{title}</title>
      <ArrowDefs />

      {/* ============ panel 1: stories ============ */}
      {sectionHead(30, 1, 'stories')}
      <Stack x={24} y={52} w={96} h={56} n={5} />
      <text x="24" y="146" fontSize="12.5" fontWeight="600" fill={C.ink}>{`${grp(stories)} stories`}</text>
      <text x="24" y="161" fontSize="12" fill={C.quiet}>{`in the ${mbSlice} MB slice`}</text>

      {/* shuffle: two crossing curves */}
      <path d="M170 72C210 72 220 100 262 100" fill="none" stroke={C.edge} strokeWidth="1.6" markerEnd="url(#arrow)" />
      <path d="M170 100C210 100 220 72 262 72" fill="none" stroke={C.edge} strokeWidth="1.6" markerEnd="url(#arrow)" />
      <text x="216" y="125" textAnchor="middle" fontSize="12.5" fontWeight="600" fill={C.ink}>shuffle</text>
      <text x="216" y="140" textAnchor="middle" fontSize="12" fill={C.quiet}>“fixed seed”</text>

      <Stack x={280} y={52} w={150} h={56} n={5} fill={C.tint} stroke={C.accent} />
      <text x="280" y="146" fontSize="12.5" fontWeight="600" fill={C.ink}>{`${grp(trainStories)} train stories`}</text>
      <Stack x={520} y={52} w={44} h={56} n={2} dash="4 3" stroke={C.cat2} />
      <text x="520" y="146" fontSize="12.5" fontWeight="600" fill={C.ink}>{`${grp(valStories)} validation`}</text>
      <text x="520" y="161" fontSize="12.5" fontWeight="600" fill={C.ink}>stories</text>
      <text x="590" y="80" fontSize="12" fill={C.quiet}>split by story,</text>
      <text x="590" y="95" fontSize="12" fill={C.quiet}>not by token</text>

      <line x1="15" y1="176" x2="745" y2="176" stroke={C.grid} strokeWidth="1.2" />

      {/* ============ panel 2: one ribbon per set ============ */}
      {sectionHead(204, 2, 'one ribbon of token IDs per set')}
      <text x="20" y="220" fontSize="11.5" fill={C.quiet}>the first words of a story, as tokens (illustration)</text>
      {Array.from({ length: trainSq }).map((_, i) => {
        const x = sx + i * sw;
        const isEot = i === eotAt;
        const tok = storyTokens[i];
        return (
          <g key={i}>
            <rect x={x} y={sy} width={sw} height="32" fill={isEot ? C.ink : C.bg} stroke={C.edge} strokeWidth="1.1" />
            {tok && (
              <text x={x + sw / 2} y={sy + 20} textAnchor="middle" fontSize="11.5" fill={C.ink}>{tok}</text>
            )}
          </g>
        );
      })}
      <text x={sx + trainSq * sw + 14} y={sy + 22} textAnchor="middle" fontSize="16" fontWeight="700" fill={C.quiet}>…</text>
      {[0, 1, 2].map((i) => (
        <rect key={i} x={valX + i * sw} y={sy} width={sw} height="32" fill={i === 1 ? C.ink : C.bg} stroke={C.cat2} strokeWidth="1.1" />
      ))}
      <text x={sx + eotAt * sw + sw / 2} y="215" textAnchor="middle" fontSize="12" fontFamily={mono} fontWeight="600" fill={C.ink}>{eot}</text>
      <text x={sx + eotAt * sw + sw / 2 + 52} y="215" fontSize="11.5" fill={C.quiet}>between stories</text>
      <path d={`M${sx + eotAt * sw + sw / 2} 218V226`} fill="none" stroke={C.ink} strokeWidth="1.2" markerEnd="url(#arrow)" />
      {/* labels under each ribbon */}
      <path d={`M${sx} ${sy + 38}V${sy + 43}H${sx + trainSq * sw}V${sy + 38}`} fill="none" stroke={C.ink} strokeWidth="1.3" />
      <text x={sx} y={sy + 60} fontSize="12.5" fontWeight="600" fill={C.ink}>
        {`train: ${grp(trainTokens)} tokens (${trainMB.toFixed(1)} MB as uint16)`}
      </text>
      <path d={`M${valX} ${sy + 38}V${sy + 43}H${valX + 3 * sw}V${sy + 38}`} fill="none" stroke={C.cat2} strokeWidth="1.3" />
      <text x={valX + (3 * sw) / 2} y={sy + 60} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={C.ink}>{`val: ${grp(valTokens)} tokens`}</text>

      <line x1="15" y1="306" x2="745" y2="306" stroke={C.grid} strokeWidth="1.2" />

      {/* ============ panel 3: a window at a random start ============ */}
      {sectionHead(332, 3, 'a window at a random start i')}
      {Array.from({ length: 19 }).map((_, i) => {
        const x = sx + i * w3;
        const inWin = i >= inStart && i < inStart + inLen;
        return (
          <rect key={i} x={x} y={y3} width={w3} height="28"
            fill={i === eot3 ? C.ink : inWin ? C.tint : C.bg} stroke={C.edge} strokeWidth="1.1" />
        );
      })}
      <text x={sx + 19 * w3 + 14} y={y3 + 20} fontSize="16" fontWeight="700" fill={C.quiet}>…</text>
      <path d={`M${sx + inStart * w3 + 2} ${y3 - 6}V${y3 - 12}H${sx + (inStart + inLen) * w3 - 2}V${y3 - 6}`} fill="none" stroke={C.accent} strokeWidth="2.4" />
      <text x={sx + (inStart + inLen / 2) * w3} y={y3 - 18} textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="700" fill={C.ink}>data[i : i+T]  = input</text>
      <path d={`M${sx + (inStart + 1) * w3 + 2} ${y3 + 34}V${y3 + 40}H${sx + (inStart + 1 + inLen) * w3 - 2}V${y3 + 34}`} fill="none" stroke={C.cat2} strokeWidth="2.4" strokeDasharray="5 3" />
      <text x={sx + (inStart + 1 + inLen / 2) * w3} y={y3 + 56} textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="600" fill={C.ink}>data[i+1 : i+T+1]  = target</text>
      <text x="20" y={y3 + 70} fontSize="11.5" fill={C.quiet}>the dark square is an end-of-story token inside the window</text>

      {/* five-token illustration table */}
      <text x="20" y="470" fontSize="12.5" fontWeight="700" fill={C.ink}>{`a window of ${windowTokens.length} tokens gives ${windowTokens.length - 1} examples`}</text>
      {['input', 'target'].map((row, r) => (
        <g key={row}>
          <text x="20" y={497 + r * 32} fontSize="12.5" fontWeight="600" fill={C.ink}>{row}</text>
          {windowTokens.slice(r === 0 ? 0 : 1, r === 0 ? -1 : undefined).map((tok, i) => (
            <g key={i}>
              <rect x={90 + i * 78} y={481 + r * 32} width="70" height="26" rx="5"
                fill={r === 0 ? C.tint : C.bg} stroke={r === 0 ? C.accent : C.cat2} strokeWidth="1.4" strokeDasharray={r === 0 ? undefined : '4 3'} />
              <text x={90 + i * 78 + 35} y={498 + r * 32} textAnchor="middle" fontSize="12.5" fontFamily={mono} fill={C.ink}>{tok}</text>
            </g>
          ))}
        </g>
      ))}
      <text x="420" y="494" fontSize="12" fill={C.quiet}>{`T = ${windowTokens.length - 1} for the picture; the lab uses T = ${T}:`}</text>
      <text x="420" y="510" fontSize="12" fill={C.quiet}>{`${T} training examples per window,`}</text>
      <text x="420" y="526" fontSize="12" fill={C.quiet}>{`${B} windows = ${grp(B * T)} examples per step`}</text>

      <text x="20" y="566" fontSize="12" fill={C.ink}>
        windows may cross a story boundary: the <tspan fontFamily={mono}>{eot}</tspan> token says where one ended
      </text>
    </svg>
  );
}
