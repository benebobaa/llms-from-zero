// Ch 6.2, part 6: the token budget of one step. Left: a schematic of the steps needed for an 8,192-token prompt at
// three budgets (width = tokens in the step, not time). Right: measured, mean of 3 repeats (long-prompt-stall.csv).
// Numbers come from ch-6-2-05.props.json (data/make-props.py).
import { C, grp, linScale, HatchDef, halo } from './kit.jsx';

export default function Ch6205TokenBudget({ promptTokens, runningStreams, budgets = [], baseShortTtftRange }) {
  const { edge, grid, accent, cat3, ink, quiet, bg, tint } = C;
  const W = 760;
  const H = 548;

  // left: schematic
  const L0 = 24;
  const scale = 288 / 16384; // px per token in a step
  const dec = 5; // the 4 decode tokens, drawn wider than to scale so that they can be seen
  const rows = budgets.map((b, i) => {
    const steps = Math.ceil(promptTokens / b.budget);
    return { ...b, steps, y: 112 + i * 96, chunkW: Math.min(b.budget, promptTokens) * scale };
  });

  // right: grouped bars
  const gl = 420;
  const gr = 744;
  const top = 104;
  const bot = 338;
  const Y = linScale(0, 1800, bot, top);
  const groupW = (gr - gl) / budgets.length;
  const bw = 32;
  const metrics = [
    { key: 'gapMs', base: 'baseGapMs', label: 'longest gap in a running stream', fill: accent },
    { key: 'shortTtftMs', base: 'baseShortTtftMs', label: 'median TTFT of the short requests', fill: cat3 },
    { key: 'longTtftMs', base: null, label: 'TTFT of the long prompt', fill: 'url(#c62-05-hatch)' },
  ];
  const fmt = (v) => grp(v, 1);

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-label={`The token budget of one step. Schematic: ${runningStreams} streams are running and a prompt of ${grp(promptTokens)} tokens waits; each step takes the decode tokens of the running requests first and fills the rest of the budget with a chunk of the prompt. With a budget of ${grp(budgets[0].budget)} the prompt takes 1 step, with ${grp(budgets[1].budget)} it takes ${Math.ceil(promptTokens / budgets[1].budget)} steps, with ${budgets[2].budget} it takes ${Math.ceil(promptTokens / budgets[2].budget)} steps. Measured, mean of 3 repeats, with the long prompt: the longest gap in a running stream is ${fmt(budgets[0].gapMs)}, ${fmt(budgets[1].gapMs)} and ${fmt(budgets[2].gapMs)} ms; the median TTFT of the short requests is ${fmt(budgets[0].shortTtftMs)}, ${fmt(budgets[1].shortTtftMs)} and ${fmt(budgets[2].shortTtftMs)} ms; the TTFT of the long prompt is ${fmt(budgets[0].longTtftMs)}, ${fmt(budgets[1].longTtftMs)} and ${fmt(budgets[2].longTtftMs)} ms. Without the long prompt the gap is about ${Math.round(budgets[0].baseGapMs)} ms and the short TTFT ${Math.round(baseShortTtftRange[0])} to ${Math.round(baseShortTtftRange[1])} ms. A smaller budget shortens the stall of running users and lengthens the long prompt's prefill`}
      fontSize="13"
    >
      <defs>
        <HatchDef id="c62-05-hatch" size={5} width={1.1} />
      </defs>
      <text x="20" y="26" fontSize="15" fontWeight="600" fill={ink}>
        The token budget of one step
      </text>

      {/* left: schematic */}
      <text x="20" y="54" fontSize="12.5" fontWeight="600" fill={ink}>
        {`how a ${grp(promptTokens)}-token prompt is spread over steps`}
      </text>
      <text x="20" y="70" fontSize="11.5" fill={quiet}>
        schematic: width = tokens in the step, not time
      </text>
      {rows.map((r, i) => (
        <g key={r.budget}>
          <text x={L0} y={r.y - 12} fontSize="12.5" fontWeight="700" fill={ink}>
            {`token budget ${grp(r.budget)}`}
          </text>
          {Array.from({ length: r.steps }, (_, k) => {
            const sw = dec + r.chunkW;
            const gap = 3;
            const x = L0 + k * (sw + gap);
            return (
              <g key={k}>
                <rect x={x} y={r.y} width={dec} height="26" fill={accent} stroke={ink} strokeWidth="1" />
                <rect x={x + dec} y={r.y} width={r.chunkW} height="26" fill={tint} stroke={ink} strokeWidth="1" />
              </g>
            );
          })}
          {r.steps === 1 && (
            <text x={L0 + dec + r.chunkW / 2 + dec / 2} y={r.y + 17} textAnchor="middle" fontSize="11.5" fill={ink}>
              prompt chunk
            </text>
          )}
          {r.steps === 4 && (
            <text x={L0 + dec + r.chunkW / 2} y={r.y + 17} textAnchor="middle" fontSize="11" fill={ink}>
              chunk
            </text>
          )}
          <text x={L0} y={r.y + 44} fontSize="12" fill={ink}>
            {`${r.steps} ${r.steps === 1 ? 'step' : 'steps'} × ${grp(r.budget)}${i === 1 ? ' (vLLM default here)' : ''}`}
          </text>
        </g>
      ))}
      <rect x={L0} y="400" width="12" height="14" fill={accent} stroke={ink} strokeWidth="1" />
      <text x={L0 + 18} y="412" fontSize="11.5" fill={ink}>
        {`${runningStreams} decode tokens, first (drawn wider than to scale)`}
      </text>
      <rect x={L0} y="422" width="12" height="14" fill={tint} stroke={ink} strokeWidth="1" />
      <text x={L0 + 18} y="434" fontSize="11.5" fill={ink}>
        a chunk of the waiting prompt
      </text>
      <text x={L0} y="460" fontSize="11.5" fill={quiet}>
        {`schematic; the ${grp(promptTokens)}-token prompt is the lab's.`}
      </text>
      <text x={L0} y="475" fontSize="11.5" fill={quiet}>
        The decode tokens take a few of the budget's tokens;
      </text>
      <text x={L0} y="490" fontSize="11.5" fill={quiet}>
        chunks are drawn as the budget, the step count as 8,192 ÷ budget.
      </text>

      {/* right: measured */}
      <text x={gl - 36} y="54" fontSize="12.5" fontWeight="600" fill={ink}>
        measured with the long prompt, mean of 3 runs (ms)
      </text>
      <text x={gl - 36} y="70" fontSize="11.5" fill={quiet}>
        {`${runningStreams} running streams, short requests every 100 ms; vLLM 0.34.0`}
      </text>
      {[0, 400, 800, 1200, 1600].map((v) => (
        <g key={v}>
          <line x1={gl} y1={Y(v)} x2={gr} y2={Y(v)} stroke={grid} strokeWidth="1" />
          <text x={gl - 6} y={Y(v) + 4} textAnchor="end" fontSize="11.5" fill={quiet}>
            {grp(v)}
          </text>
        </g>
      ))}
      <line x1={gl} y1={top} x2={gl} y2={bot} stroke={edge} strokeWidth="1.15" />
      <line x1={gl} y1={bot} x2={gr} y2={bot} stroke={edge} strokeWidth="1.15" />
      {budgets.map((b, gi) => {
        const cx = gl + groupW * gi + groupW / 2;
        return (
          <g key={b.budget}>
            {metrics.map((m, mi) => {
              const x = cx + (mi - 1) * (bw + 5) - bw / 2;
              const v = b[m.key];
              const base = m.base ? b[m.base] : null;
              return (
                <g key={m.key}>
                  <rect x={x} y={Y(v)} width={bw} height={bot - Y(v)} fill={m.fill} stroke={ink} strokeWidth="1.2" />
                  <text x={x + bw / 2 + 4} y={Y(v) - 5} fontSize="11.5" fontWeight="700" fill={ink} transform={`rotate(-90 ${x + bw / 2 + 4} ${Y(v) - 5})`}>
                    {fmt(v)}
                  </text>
                  {base !== null && (
                    <g>
                      <line x1={x - 5} y1={Y(base)} x2={x + bw + 5} y2={Y(base)} stroke={bg} strokeWidth="4.5" />
                      <line x1={x - 5} y1={Y(base)} x2={x + bw + 5} y2={Y(base)} stroke={ink} strokeWidth="1.6" strokeDasharray="3 2" />
                    </g>
                  )}
                </g>
              );
            })}
            <text x={cx} y={bot + 18} textAnchor="middle" fontSize="12" fontWeight="700" fill={ink}>
              {grp(b.budget)}
            </text>
            <text x={cx} y={bot + 33} textAnchor="middle" fontSize="11.5" fill={quiet}>
              {gi === 0 ? 'one step' : gi === 1 ? 'vLLM default' : 'smallest'}
            </text>
          </g>
        );
      })}
      <text x={(gl + gr) / 2} y={bot + 52} textAnchor="middle" fontSize="12" fontWeight="600" fill={ink}>
        token budget per step (--max-num-batched-tokens)
      </text>

      {/* legend */}
      {metrics.map((m, i) => (
        <g key={m.key}>
          <rect x={gl - 36} y={bot + 66 + i * 18} width="16" height="12" fill={m.fill} stroke={ink} strokeWidth="1.1" />
          <text x={gl - 14} y={bot + 76 + i * 18} fontSize="11.5" fill={ink}>
            {m.label}
          </text>
        </g>
      ))}
      <line x1={gl - 38} y1={bot + 130} x2={gl - 18} y2={bot + 130} stroke={ink} strokeWidth="1.6" strokeDasharray="3 2" />
      <text x={gl - 14} y={bot + 134} fontSize="11.5" fill={ink}>
        dashed tick: the same metric without the long prompt
      </text>
      <text x={gl - 14} y={bot + 149} fontSize="11.5" fill={ink}>
        {`(gap ${Math.round(budgets[0].baseGapMs)} ms; short TTFT ${Math.round(baseShortTtftRange[0])} to ${Math.round(baseShortTtftRange[1])} ms)`}
      </text>
      <text x={gl - 36} y={bot + 172} fontSize="11.5" fill={quiet}>
        the slowest short request waited the long prompt's TTFT minus its
      </text>
      <text x={gl - 36} y={bot + 187} fontSize="11.5" fill={quiet}>
        100 ms head start: first come, first served
      </text>
    </svg>
  );
}
