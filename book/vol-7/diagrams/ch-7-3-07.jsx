// Ch 7.3, part 5: an n-gram overlap check. Every window of n words of the test item is looked up in a hash set of the
// training text. The item text, the group sizes, the flagged counts and the index sizes come from
// ch-7-3-07.props.json (data/make-props.py, from items.csv, contamination.csv and the index sizes the notebook printed).
import { C, grp, mono, Card, ArrowDefs } from './kit.jsx';

export default function Ch7307Contamination({ text = '', groups = [], stories, distinct = [], ns = [5, 8, 13] }) {
  const { edge, grid, accent, ink, quiet, bg, surface, tint } = C;
  const words = text.split(' ');
  const cw = 7.22; // monospace advance at 12 px
  const maxW = 700;
  const n0 = ns[0];

  // greedy fill of words into lines
  const lines = [[]];
  let used = 0;
  words.forEach((w, i) => {
    const wpx = (w.length + 1) * cw;
    if (used + wpx > maxW + cw && lines[lines.length - 1].length) {
      lines.push([]);
      used = 0;
    }
    lines[lines.length - 1].push({ w, i, x: 20 + used });
    used += wpx;
  });
  const first = lines[0];
  const wx = (i) => first[i].x;
  const wEnd = (i) => first[i].x + first[i].w.length * cw;
  const nWin = words.length - n0 + 1;
  const g = groups;
  const labels = [`your ${g[0]?.items} facts`, `your ${g[1]?.items} story items`, `${g[2]?.items} passages copied from the corpus`, 'same, every 10th word replaced'];
  const label2 = [['your ' + g[0]?.items + ' facts'], ['your ' + g[1]?.items + ' story items'], [g[2]?.items + ' passages copied', 'from the corpus'], ['same, every 10th', 'word replaced']];
  const ty = 262;
  const rh = 40;
  const cx = (k) => 596 + k * 62;

  return (
    <svg
      viewBox="0 0 760 486"
      role="img"
      aria-label={`An n-gram overlap check. Every run of ${ns.join(', ')} words of a test item is looked up in a set of hashes of the training text: ${grp(stories)} TinyStories stories, ${grp(distinct[0])} distinct ${ns[0]}-grams, ${grp(distinct[1])} distinct ${ns[1]}-grams, ${grp(distinct[2])} distinct ${ns[2]}-grams. The test item has ${words.length} words, so ${nWin} windows of ${n0} words; the first three are drawn. Items flagged by at least one hit, at ${ns.join(', ')} words: ${g.map((r, i) => `${labels[i]}, ${r.flagged.join(' / ')} of ${r.items}`).join('; ')}. The check can prove a leak but cannot prove its absence: a reworded copy escapes the longer windows`}
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="24" fontSize="15" fontWeight="600" fill={ink}>
        Look up every window of n words of the test item in a set of hashes of the training text
      </text>

      {/* test item */}
      <text x="20" y="48" fontSize="12.5" fontWeight="600" fill={ink}>a test item (story item S01 of the lab), cut into windows of 5 words</text>
      {lines.map((ln, li) => (
        <text key={li} x="20" y={li === 0 ? 72 : 138} fontSize="12" fontFamily={mono} fill={ink}>
          {ln.map((o) => o.w).join(' ')}
        </text>
      ))}
      {[0, 1, 2].map((k) => {
        const y = 84 + k * 15;
        const xs = wx(k);
        const xe = wEnd(k + n0 - 1);
        return (
          <g key={k}>
            <path d={`M${xs} ${y - 5}V${y}H${xe}V${y - 5}`} fill="none" stroke={ink} strokeWidth="1.5" />
            <text x={xe + 8} y={y + 4} fontSize="11.5" fontWeight="600" fill={ink}>{`window ${k + 1}`}</text>
          </g>
        );
      })}
      <text x="20" y="160" fontSize="11.5" fill={quiet}>{`${words.length} words give ${nWin} windows of ${n0} words; the same slide is done for n = ${ns[1]} and n = ${ns[2]}`}</text>

      {/* arrow to hash set */}
      <path d="M190 168V212" stroke={edge} strokeWidth="1.6" fill="none" markerEnd="url(#arrow)" />
      <text x="200" y="196" fontSize="12" fontWeight="600" fill={ink}>each window: hash it, look it up</text>
      <text x="200" y="210" fontSize="12" fill={ink}>hit / no hit</text>

      <rect x="20" y="218" width="330" height="116" rx="8" fill={surface} stroke={accent} strokeWidth="1.9" />
      <text x="32" y="238" fontSize="12.5" fontWeight="700" fill={ink}>hash set of the training text</text>
      <text x="32" y="258" fontSize="12" fill={ink}>{`${grp(stories)} TinyStories stories`}</text>
      {distinct.map((d, k) => (
        <text key={k} x="32" y={276 + k * 17} fontSize="12" fill={ink}>{`${grp(d)} distinct ${ns[k]}-grams`}</text>
      ))}
      <text x="20" y="360" fontSize="11.5" fill={quiet}>a hit: that stretch of 5, 8 or 13 words was in the training text</text>

      {/* table */}
      <text x="380" y="232" fontSize="12.5" fontWeight="600" fill={ink}>flagged items (at least one hit)</text>
      <text x="380" y="252" fontSize="11.5" fill={quiet}>items flagged / items in the group, by window size n</text>
      {ns.map((n, k) => (
        <text key={n} x={cx(k)} y={ty + 6} textAnchor="middle" fontSize="12" fontWeight="700" fill={ink}>{`n = ${n}`}</text>
      ))}
      <line x1="380" y1={ty + 14} x2="740" y2={ty + 14} stroke={ink} strokeWidth="1.3" />
      {g.map((r, i) => (
        <g key={i}>
          {label2[i].map((t, k) => (
            <text key={k} x="384" y={ty + 14 + 18 + i * rh + (label2[i].length === 1 ? 6 : k * 14 - 1)} fontSize="11.5" fill={ink}>{t}</text>
          ))}
          {r.flagged.map((f, k) => (
            <text key={k} x={cx(k)} y={ty + 14 + 24 + i * rh} textAnchor="middle" fontSize="12" fontWeight={f > 0 ? 700 : 400} fill={ink}>{`${f} of ${r.items}`}</text>
          ))}
          <line x1="380" y1={ty + 14 + (i + 1) * rh} x2="740" y2={ty + 14 + (i + 1) * rh} stroke={grid} strokeWidth="1" />
        </g>
      ))}

      <rect x="20" y="448" width="720" height="26" rx="8" fill={tint} stroke={ink} strokeWidth="1.3" strokeDasharray="5 3" />
      <text x="32" y="465" fontSize="12" fontWeight="600" fill={ink}>can prove a leak, cannot prove its absence: a reworded copy escapes the longer windows</text>
    </svg>
  );
}
