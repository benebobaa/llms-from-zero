// Interactive explorer: a timeline of requests arriving at one GPU, with static or continuous batching.
//
// A SIMULATION with simple timing rules; a model, not a measurement. The rules (all of them):
//   1. Time advances in steps; a step is a prefill step or a decode step.
//   2. A prefill step of n prompt tokens takes prefillMsPerToken x n ms (Lab 6.1's 4,096-token row of ttft.csv).
//   3. A decode step with n running requests takes decodeBaseMs + decodeSlopeMs x (n - 1) ms.
//   4. A request's first token is made at the end of its prefill; each decode step makes one more token for every
//      running request, so out - 1 decode steps. TTFT = first token - arrival; TPOT = (finish - first token) / (out - 1).
//   5. Static: when the GPU is idle, take the first S arrived requests, prefill them one after another, then decode with
//      the whole batch (finished requests still count in n) until the longest is done.
//   6. Continuous: before every decode step, admit arrived requests while fewer than S are running and prefill each
//      (whole, or in chunks of K tokens with one decode step after every chunk); a finished request leaves at once.
//   7. Not modelled: the cache, sampling, network, scheduling overhead, the quadratic growth of prefill.
// The constants come from prefill-decode.props.json (data/make-props.py, from the Lab 6.1 and Lab 6.2 CSVs).
// Server-rendered, then hydrated: no browser-only calls during render. Colours: var(--cds-*) only; waiting, prefill and
// token ticks are told apart by hatching, fill and shape, not by colour alone.
import { useId, useMemo, useState } from 'react';

const VB_W = 760;
const LEFT = 52;
const RIGHT = 14;
const mono = 'var(--font-mono, ui-monospace, Menlo, Consolas, monospace)';

function group(n, d = 0) {
  const [i, f] = Number(n).toFixed(d).split('.');
  const g = i.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  return f ? `${g}.${f}` : g;
}
const f1 = (v) => group(v, 1);

// ---------------------------------------------------------------------------------------------------------------
// The simulation. requests: [{ arrival, prompt, out }] in arrival order. Returns the per-request times and the GPU steps.
// ---------------------------------------------------------------------------------------------------------------
export function simulate(requests, opts, rules) {
  const { mode, slots, chunked, chunk } = opts;
  const { prefillMsPerToken, decodeBaseMs, decodeSlopeMs } = rules;
  const prefillMs = (n) => prefillMsPerToken * n;
  const decodeMs = (n) => decodeBaseMs + decodeSlopeMs * (n - 1);
  const reqs = requests.map((r, id) => ({ ...r, id, start: null, firstToken: null, finish: null, tokens: [] }));
  const order = reqs.slice().sort((a, b) => a.arrival - b.arrival || a.id - b.id);
  const steps = [];
  let t = 0;
  let slotSteps = 0;

  const addStep = (kind, start, end, n) => {
    const last = steps[steps.length - 1];
    if (kind === 'decode' && last && last.kind === 'decode' && last.n === n && Math.abs(last.end - start) < 1e-9) {
      last.end = end;
      last.count += 1;
    } else steps.push({ kind, start, end, n, count: 1 });
  };
  const firstToken = (r, at) => {
    r.firstToken = at;
    r.tokens.push(at);
    if (r.out <= 1) r.finish = at;
  };
  // one decode step for the requests in `list`; n is the batch size the step is charged for (a static batch holds
  // its finished requests, so n can exceed the number of requests that still make a token)
  const decodeStep = (list, n = list.length) => {
    const start = t;
    t += decodeMs(n);
    addStep('decode', start, t, n);
    for (const r of list) {
      if (r.tokens.length >= r.out) continue;
      r.tokens.push(t);
      if (r.tokens.length >= r.out) r.finish = t;
    }
  };

  if (mode === 'static') {
    let next = 0;
    while (next < order.length) {
      if (order[next].arrival > t) t = order[next].arrival;
      const batch = [];
      while (next < order.length && batch.length < slots && order[next].arrival <= t) batch.push(order[next++]);
      for (const r of batch) {
        r.start = t;
        const start = t;
        t += prefillMs(r.prompt);
        addStep('prefill', start, t, r.prompt);
        firstToken(r, t);
      }
      const longest = Math.max(...batch.map((r) => r.out));
      for (let s = 1; s < longest; s++) decodeStep(batch);
      slotSteps += batch.length * longest;
    }
  } else {
    const waiting = order.slice();
    let prefilling = [];
    let running = [];
    while (waiting.length || prefilling.length || running.length) {
      while (waiting.length && waiting[0].arrival <= t && running.length + prefilling.length < slots) {
        prefilling.push({ r: waiting.shift(), done: 0 });
      }
      if (!prefilling.length && !running.length) {
        t = waiting[0].arrival;
        continue;
      }
      if (prefilling.length) {
        if (!chunked) {
          for (const p of prefilling) {
            p.r.start = t;
            const start = t;
            t += prefillMs(p.r.prompt);
            addStep('prefill', start, t, p.r.prompt);
            firstToken(p.r, t);
            if (p.r.out > 1) running.push(p.r);
          }
          prefilling = [];
        } else {
          const p = prefilling[0];
          if (p.done === 0) p.r.start = t;
          const n = Math.min(chunk, p.r.prompt - p.done);
          const start = t;
          t += prefillMs(n);
          addStep('prefill', start, t, n);
          p.done += n;
          if (p.done >= p.r.prompt) {
            firstToken(p.r, t);
            if (p.r.out > 1) running.push(p.r);
            prefilling.shift();
          }
        }
      }
      if (running.length) {
        decodeStep(running);
        running = running.filter((r) => r.finish === null);
      }
    }
  }

  const total = Math.max(0, ...reqs.map((r) => r.finish));
  for (const r of reqs) {
    r.ttft = r.firstToken - r.arrival;
    r.tpot = r.out > 1 ? (r.finish - r.firstToken) / (r.out - 1) : null;
  }
  const outTokens = reqs.reduce((a, r) => a + r.out, 0);
  const ttfts = reqs.map((r) => r.ttft).sort((a, b) => a - b);
  const tpots = reqs.filter((r) => r.tpot !== null).map((r) => r.tpot);
  const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);
  return {
    reqs,
    steps,
    total,
    outTokens,
    slotSteps,
    meanTtft: mean(ttfts),
    p95Ttft: ttfts[Math.max(0, Math.ceil(0.95 * ttfts.length) - 1)] || 0,
    meanTpot: mean(tpots),
    tokPerS: total > 0 ? outTokens / (total / 1000) : 0,
    useful: mode === 'static' && slotSteps > 0 ? outTokens / slotSteps : null,
  };
}

function niceStep(total, target = 7) {
  const raw = total / target;
  const pow = 10 ** Math.floor(Math.log10(raw));
  for (const m of [1, 2, 5, 10]) if (m * pow >= raw) return m * pow;
  return 10 * pow;
}

export default function PrefillDecodeExplorer({
  prefillMsPerToken,
  prefillTokPerS,
  prefillRow,
  decodeBaseMs,
  decodeBaseMeasuredMs,
  decodeSlopeMs,
  rooflineStepMs,
  labMix,
  staggered,
  longPrompt,
  slotsRange = [1, 16],
  slotsDefault = 4,
  gapRange = [0, 500],
  chunkSizes = [512, 2048],
  measured,
}) {
  const idPrefix = useId().replace(/:/g, '');
  const [mode, setMode] = useState('continuous');
  const [slots, setSlots] = useState(slotsDefault);
  const [workload, setWorkload] = useState('lab');
  const [gap, setGap] = useState(0);
  const [chunked, setChunked] = useState(false);
  const [chunk, setChunk] = useState(chunkSizes[chunkSizes.length - 1]);
  const [addLong, setAddLong] = useState(false);
  const [sel, setSel] = useState(null);

  const rules = { prefillMsPerToken, decodeBaseMs, decodeSlopeMs };
  const requests = useMemo(() => {
    const w = workload === 'lab' ? labMix : staggered;
    const list = w.outputs.map((out, i) => ({ arrival: i * gap, prompt: w.prompt, out }));
    return addLong ? [{ arrival: 0, prompt: longPrompt.tokens, out: longPrompt.output, long: true }, ...list] : list;
  }, [workload, gap, addLong, labMix, staggered, longPrompt]);
  const sim = useMemo(
    () => simulate(requests, { mode, slots, chunked: mode === 'continuous' && chunked, chunk }, rules),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [requests, mode, slots, chunked, chunk, prefillMsPerToken, decodeBaseMs, decodeSlopeMs],
  );

  // ---- geometry ----
  const n = sim.reqs.length;
  const rowH = n > 20 ? 11 : n > 12 ? 15 : 24;
  const laneTop = 34;
  const laneH = 46;
  const rowsTop = laneTop + laneH + 30;
  const plotW = VB_W - LEFT - RIGHT;
  const axisY = rowsTop + n * rowH + 6;
  const VB_H = axisY + 40;
  const T = Math.max(sim.total, 1);
  const toX = (ms) => LEFT + (ms / T) * plotW;
  const tickStep = niceStep(T);
  const ticks = [];
  for (let v = 0; v <= T + 1e-6; v += tickStep) ticks.push(v);
  const hatchId = `${idPrefix}-wait`;
  const halo = { stroke: 'var(--cds-bg-primary)', strokeWidth: 3.5, paintOrder: 'stroke' };

  const nameOf = (r) => (r.long ? 'the long prompt' : `request ${addLong ? r.id : r.id + 1}`);
  const describe = (r) =>
    `${nameOf(r)}: ${group(r.prompt)} prompt tokens, ${group(r.out)} output tokens, arrives at ${f1(r.arrival)} ms, waits ${f1(r.start - r.arrival)} ms, TTFT ${f1(r.ttft)} ms, ${
      r.tpot === null ? 'TPOT not defined for one token' : `TPOT ${r.tpot.toFixed(2)} ms`
    }, finishes at ${f1(r.finish)} ms`;
  const selected = sel !== null && sim.reqs[sel] ? sim.reqs[sel] : null;

  const idMode = `${idPrefix}-mode`;
  const idSlots = `${idPrefix}-slots`;
  const idWork = `${idPrefix}-work`;
  const idGap = `${idPrefix}-gap`;
  const idChunked = `${idPrefix}-chunked`;
  const idChunk = `${idPrefix}-chunk`;
  const idLong = `${idPrefix}-long`;

  const setWorkloadAndGap = (w) => {
    setWorkload(w);
    setGap(w === 'lab' ? 0 : staggered.gapMs);
    setSel(null);
  };
  const reset = () => {
    setMode('continuous');
    setSlots(slotsDefault);
    setWorkload('lab');
    setGap(0);
    setChunked(false);
    setChunk(chunkSizes[chunkSizes.length - 1]);
    setAddLong(false);
    setSel(null);
  };

  const noteStyle = { margin: '0.5rem 0 0', fontSize: '0.8rem', color: 'var(--cds-text-secondary)' };
  const cellL = { textAlign: 'left', padding: '2px 6px 2px 0', borderBottom: '1px solid var(--cds-border)' };
  const cellR = { textAlign: 'right', padding: '2px 0 2px 6px', borderBottom: '1px solid var(--cds-border)', fontFamily: mono };
  const wordMode = mode === 'static' ? 'static' : chunked ? `continuous, chunked prefill (${group(chunk)})` : 'continuous';

  const summary = `${wordMode}, ${slots} slots, ${n} requests: mean TTFT ${f1(sim.meanTtft)} ms, p95 TTFT ${f1(sim.p95Ttft)} ms, mean TPOT ${sim.meanTpot.toFixed(2)} ms, total ${f1(sim.total)} ms, ${f1(sim.tokPerS)} useful tokens per second`;

  return (
    <div className="explorer-root">
      <div className="explorer-header">
        <span className="explorer-metric" aria-live="polite">
          {mode === 'static' ? 'static' : 'continuous'} · {f1(sim.tokPerS)} tokens/s · mean TTFT {f1(sim.meanTtft)} ms
        </span>
        <div className="explorer-legend" aria-label="Plot legend">
          <span className="explorer-legend-item">
            <svg width="22" height="12" viewBox="0 0 22 12" aria-hidden="true">
              <defs>
                <pattern id={`${idPrefix}-lw`} patternUnits="userSpaceOnUse" width="4" height="4" patternTransform="rotate(45)">
                  <rect width="4" height="4" fill="var(--cds-bg-primary)" />
                  <line x1="0" y1="0" x2="0" y2="4" stroke="var(--cds-chart-categorical-1)" strokeWidth="1.2" />
                </pattern>
              </defs>
              <rect x="1" y="1" width="20" height="10" fill={`url(#${idPrefix}-lw)`} stroke="var(--cds-chart-axis)" strokeWidth="1" />
            </svg>
            waiting
          </span>
          <span className="explorer-legend-item">
            <svg width="22" height="12" viewBox="0 0 22 12" aria-hidden="true">
              <rect x="1" y="1" width="20" height="10" fill="var(--cds-chart-categorical-1)" />
            </svg>
            prefill
          </span>
          <span className="explorer-legend-item">
            <svg width="22" height="12" viewBox="0 0 22 12" aria-hidden="true">
              <path d="M1 6H21M3 2V10M8 2V10M13 2V10M18 2V10" stroke="var(--cds-chart-categorical-2)" strokeWidth="1.2" fill="none" />
            </svg>
            a token
          </span>
          <span className="explorer-legend-item">
            <svg width="14" height="12" viewBox="0 0 14 12" aria-hidden="true">
              <polygon points="7,0.5 12.5,6 7,11.5 1.5,6" fill="var(--cds-bg-primary)" stroke="var(--cds-chart-categorical-1)" strokeWidth="1.4" />
            </svg>
            first token (TTFT)
          </span>
          <span className="explorer-legend-item">
            <svg width="10" height="12" viewBox="0 0 10 12" aria-hidden="true">
              <path d="M5 0V12" stroke="var(--cds-chart-categorical-1)" strokeWidth="2.4" />
            </svg>
            finish
          </span>
        </div>
      </div>

      <p style={{ ...noteStyle, marginTop: 0, fontWeight: 600, color: 'var(--cds-text-primary)' }}>
        A simulation with simple timing rules, a model and not a measurement. The rules and their sources are listed below the plot.
      </p>

      <svg
        viewBox={`0 0 ${VB_W} ${VB_H}`}
        role="img"
        aria-label={`Timeline, x is time in milliseconds from 0 to ${f1(sim.total)}. One row per request: a hatched segment for waiting, a solid segment for prefill, ticks for each generated token, a diamond at the first token and a bar at the end. Above the rows, one lane with the GPU steps: black for prefill steps, grey bars whose height is the batch size for decode steps. ${summary}.`}
      >
        <defs>
          <pattern id={hatchId} patternUnits="userSpaceOnUse" width="5" height="5" patternTransform="rotate(45)">
            <rect width="5" height="5" fill="var(--cds-bg-primary)" />
            <line x1="0" y1="0" x2="0" y2="5" stroke="var(--cds-chart-categorical-1)" strokeWidth="1.1" />
          </pattern>
        </defs>

        {/* GPU lane */}
        <text x="2" y={laneTop - 16} fontSize="11.5" fontWeight="600" fill="var(--cds-text-primary)">
          GPU steps (black: prefill; grey height: batch size n, full height = {slots} slots)
        </text>
        <rect x={LEFT} y={laneTop} width={plotW} height={laneH} fill="var(--cds-bg-secondary)" stroke="var(--cds-chart-axis)" strokeWidth="1" />
        {sim.steps.map((s, i) => {
          const x = toX(s.start);
          const w = Math.max(toX(s.end) - x, 0.6);
          if (s.kind === 'prefill') {
            return <rect key={i} x={x} y={laneTop} width={w} height={laneH} fill="var(--cds-chart-categorical-1)" />;
          }
          const h = Math.max(2, Math.min(1, s.n / slots) * laneH);
          return <rect key={i} x={x} y={laneTop + laneH - h} width={w} height={h} fill="var(--cds-chart-categorical-3)" />;
        })}

        {/* time axis */}
        {ticks.map((v) => (
          <g key={v}>
            <line x1={toX(v)} y1={rowsTop - 6} x2={toX(v)} y2={axisY} stroke="var(--cds-chart-grid)" strokeWidth="1" />
            <text x={toX(v)} y={axisY + 15} textAnchor={v === 0 ? 'start' : toX(v) > VB_W - 26 ? 'end' : 'middle'} fontSize="11" fontFamily={mono} fill="var(--cds-text-secondary)">
              {group(v)}
            </text>
          </g>
        ))}
        <text x={LEFT + plotW / 2} y={VB_H - 6} textAnchor="middle" fontSize="12" fontFamily={mono} fill="var(--cds-text-primary)">
          time, ms
        </text>

        {/* one row per request */}
        {sim.reqs.map((r, i) => {
          const y = rowsTop + i * rowH;
          const bh = Math.max(rowH * 0.62, 5);
          const yc = y + rowH / 2;
          const x0 = toX(r.arrival);
          const xs = toX(r.start);
          const xf = toX(r.firstToken);
          const xe = toX(r.finish);
          const tick = r.tokens
            .slice(1)
            .map((tt) => `M${toX(tt).toFixed(1)} ${(yc - bh / 4).toFixed(1)}v${(bh / 2).toFixed(1)}`)
            .join('');
          const isSel = sel === i;
          const d = Math.min(rowH * 0.45, 6);
          return (
            <g
              key={i}
              tabIndex={0}
              role="img"
              aria-label={describe(r)}
              onMouseEnter={() => setSel(i)}
              onFocus={() => setSel(i)}
              style={{ outline: 'none', cursor: 'default' }}
            >
              <rect x={LEFT} y={y} width={plotW} height={rowH} fill={isSel ? 'var(--cds-chart-reference-tint)' : 'transparent'} />
              {(n <= 12 || i % 4 === 0 || isSel || r.long) && (
                <text x={LEFT - 6} y={yc + 4} textAnchor="end" fontSize="10.5" fontFamily={mono} fill="var(--cds-text-secondary)">
                  {r.long ? 'long' : `#${addLong ? r.id : r.id + 1}`}
                </text>
              )}
              {xs > x0 + 0.3 && <rect x={x0} y={yc - bh / 2} width={xs - x0} height={bh} fill={`url(#${hatchId})`} stroke="var(--cds-chart-axis)" strokeWidth="0.6" />}
              <rect x={xs} y={yc - bh / 2} width={Math.max(xf - xs, 1)} height={bh} fill="var(--cds-chart-categorical-1)" />
              {r.tokens.length > 1 && <line x1={xf} y1={yc} x2={xe} y2={yc} stroke="var(--cds-chart-categorical-2)" strokeWidth="0.8" />}
              {tick && <path d={tick} stroke="var(--cds-chart-categorical-2)" strokeWidth="0.7" fill="none" />}
              <polygon points={`${xf},${yc - d} ${xf + d},${yc} ${xf},${yc + d} ${xf - d},${yc}`} fill="var(--cds-bg-primary)" stroke="var(--cds-chart-categorical-1)" strokeWidth="1.3" />
              <path d={`M${xe} ${yc - bh / 2 - 1}V${yc + bh / 2 + 1}`} stroke="var(--cds-chart-categorical-1)" strokeWidth="2.4" />
              {isSel && (
                <text x={Math.min(xe + 6, VB_W - 150)} y={yc + 4} fontSize="11.5" fontWeight="700" fill="var(--cds-text-primary)" {...halo}>
                  {`TTFT ${f1(r.ttft)} ms${r.tpot === null ? '' : ` · TPOT ${r.tpot.toFixed(2)} ms`}`}
                </text>
              )}
            </g>
          );
        })}
      </svg>

      <div className="explorer-controls">
        <fieldset className="explorer-control" style={{ border: 'none', padding: 0, margin: 0 }}>
          <legend className="explorer-control-head" style={{ padding: 0 }}>
            Batching
          </legend>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem 1rem' }}>
            {[
              ['continuous', 'continuous'],
              ['static', 'static'],
            ].map(([v, label]) => (
              <label key={v} style={{ fontSize: '0.85rem', display: 'inline-flex', alignItems: 'center', gap: '0.3rem' }}>
                <input type="radio" name={idMode} value={v} checked={mode === v} onChange={() => setMode(v)} />
                {label}
              </label>
            ))}
          </div>
        </fieldset>

        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={idSlots}>Slots S (requests in the batch)</label>
            <output htmlFor={idSlots}>{slots}</output>
          </div>
          <input id={idSlots} type="range" min={slotsRange[0]} max={slotsRange[1]} step={1} value={slots} aria-valuetext={`${slots} slots`} onChange={(e) => setSlots(Number(e.target.value))} />
        </div>

        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={idWork}>Workload</label>
            <span className="explorer-metric">{n} requests</span>
          </div>
          <select id={idWork} className="explorer-select" value={workload} onChange={(e) => setWorkloadAndGap(e.target.value)}>
            <option value="lab">{`Lab mix: ${labMix.outputs.length} requests, ${labMix.prompt}-token prompts`}</option>
            <option value="staggered">{`Staggered: ${staggered.outputs.length} requests, ${staggered.prompt}-token prompts`}</option>
          </select>
        </div>

        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={idGap}>Arrival gap (between requests)</label>
            <output htmlFor={idGap}>{gap} ms</output>
          </div>
          <input id={idGap} type="range" min={gapRange[0]} max={gapRange[1]} step={10} value={gap} aria-valuetext={`${gap} milliseconds`} onChange={(e) => setGap(Number(e.target.value))} />
        </div>

        <div className="explorer-control">
          <label htmlFor={idChunked} style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem', fontSize: '0.85rem' }}>
            <input id={idChunked} type="checkbox" checked={chunked} disabled={mode === 'static'} onChange={(e) => setChunked(e.target.checked)} />
            Chunked prefill (continuous mode only)
          </label>
          <div style={{ marginTop: '0.4rem' }}>
            <label htmlFor={idChunk} style={{ fontSize: '0.8rem', marginRight: '0.4rem' }}>
              Chunk size K
            </label>
            <select id={idChunk} className="explorer-select" value={chunk} disabled={mode === 'static' || !chunked} onChange={(e) => setChunk(Number(e.target.value))}>
              {chunkSizes.map((c) => (
                <option key={c} value={c}>
                  {group(c)} tokens
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="explorer-control">
          <label htmlFor={idLong} style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem', fontSize: '0.85rem' }}>
            <input id={idLong} type="checkbox" checked={addLong} onChange={(e) => setAddLong(e.target.checked)} />
            {`Add one ${group(longPrompt.tokens)}-token prompt at t = 0 (${longPrompt.output} output tokens)`}
          </label>
        </div>
      </div>

      <div className="explorer-inspector">
        <div className="explorer-inspector-head">
          <span style={{ fontFamily: mono, fontSize: '0.75rem', color: 'var(--cds-text-secondary)' }}>Readout</span>
          <button type="button" className="explorer-reset" onClick={reset}>
            Reset
          </button>
        </div>

        <div className="explorer-math" aria-live="polite">
          <div>
            <strong>{wordMode}</strong>, {slots} {slots === 1 ? 'slot' : 'slots'}, {n} requests.
          </div>
          <div>
            Mean TTFT <strong>{f1(sim.meanTtft)} ms</strong> · p95 TTFT <strong>{f1(sim.p95Ttft)} ms</strong> · mean TPOT <strong>{sim.meanTpot.toFixed(2)} ms</strong>
          </div>
          <div>
            Total time <strong>{f1(sim.total)} ms</strong> · useful tokens per second <strong>{f1(sim.tokPerS)}</strong> ({group(sim.outTokens)} output tokens)
          </div>
          <div>
            Slots doing useful work:{' '}
            {sim.useful === null ? (
              <span style={{ color: 'var(--cds-text-secondary)' }}>counted for static mode only (here the slots are refilled)</span>
            ) : (
              <strong>
                {(100 * sim.useful).toFixed(1)} % ({group(sim.outTokens)} of {group(sim.slotSteps)} slot-steps)
              </strong>
            )}
          </div>
          <div style={{ color: 'var(--cds-text-secondary)', minHeight: '1.4em' }}>
            {selected ? describe(selected) : 'Hover or focus a row of the plot for one request’s values, or open the table below.'}
          </div>
        </div>

        <p style={noteStyle}>
          Lab 6.2 measured vLLM: continuous batching {measured.ratio} × the throughput of waves of 8 on the Lab mix ({f1(measured.continuousTokPerS)} against {f1(measured.wavesTokPerS)} tokens/s); this
          model’s ratio will differ because it ignores the cache, the quadratic prefill and the scheduler’s own cost.
        </p>

        <details style={{ marginTop: '0.6rem' }}>
          <summary style={{ cursor: 'pointer', fontSize: '0.85rem' }}>Per-request table ({n} rows)</summary>
          <table style={{ marginTop: '0.5rem', borderCollapse: 'collapse', fontSize: '0.78rem', width: '100%' }}>
            <caption style={{ textAlign: 'left', color: 'var(--cds-text-secondary)', paddingBottom: '0.25rem' }}>Times in ms; TPOT = (finish − first token) / (out − 1)</caption>
            <thead>
              <tr>
                <th scope="col" style={{ ...cellL, fontWeight: 600 }}>Request</th>
                <th scope="col" style={{ ...cellR, fontFamily: 'inherit', fontWeight: 600 }}>Prompt</th>
                <th scope="col" style={{ ...cellR, fontFamily: 'inherit', fontWeight: 600 }}>Out</th>
                <th scope="col" style={{ ...cellR, fontFamily: 'inherit', fontWeight: 600 }}>Arrives</th>
                <th scope="col" style={{ ...cellR, fontFamily: 'inherit', fontWeight: 600 }}>TTFT</th>
                <th scope="col" style={{ ...cellR, fontFamily: 'inherit', fontWeight: 600 }}>TPOT</th>
                <th scope="col" style={{ ...cellR, fontFamily: 'inherit', fontWeight: 600 }}>Finish</th>
              </tr>
            </thead>
            <tbody>
              {sim.reqs.map((r) => (
                <tr key={r.id}>
                  <td style={cellL}>{r.long ? 'long prompt' : `#${addLong ? r.id : r.id + 1}`}</td>
                  <td style={cellR}>{group(r.prompt)}</td>
                  <td style={cellR}>{r.out}</td>
                  <td style={cellR}>{f1(r.arrival)}</td>
                  <td style={cellR}>{f1(r.ttft)}</td>
                  <td style={cellR}>{r.tpot === null ? '-' : r.tpot.toFixed(2)}</td>
                  <td style={cellR}>{f1(r.finish)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </details>

        <p style={{ ...noteStyle, marginTop: '0.9rem', fontWeight: 600, color: 'var(--cds-text-primary)' }}>Timing rules (all of them) and where their numbers come from</p>
        <ol style={{ ...noteStyle, marginTop: '0.25rem', paddingLeft: '1.2rem' }}>
          <li>Time advances in steps. A step is either a prefill step or a decode step.</li>
          <li>
            A prefill step of <em>n</em> prompt tokens takes <strong>{prefillMsPerToken} × n ms</strong> (1 / {group(prefillTokPerS)} tokens per second: the {group(prefillRow.tokens)}-token row of Lab 6.1’s ttft.csv,{' '}
            {prefillRow.ms} ms / {group(prefillRow.tokens)}). The quadratic growth of attention is ignored.
          </li>
          <li>
            A decode step with <em>n</em> running requests takes <strong>{decodeBaseMs} + {decodeSlopeMs} × (n − 1) ms</strong> ({decodeBaseMs} ms rounds vLLM’s measured TPOT at one user, {decodeBaseMeasuredMs} ms in
            concurrency.csv; {decodeSlopeMs} ms is the slope of the memory-side roofline of the chapter, ({rooflineStepMs.users64} − {rooflineStepMs.users1}) / 63).
          </li>
          <li>
            A request’s first token is made at the end of its prefill; each decode step then makes one more token for every running request, so a request with <em>out</em> output tokens needs <em>out</em> − 1 decode
            steps. TTFT = first token time − arrival time. TPOT = (finish − first token) / (<em>out</em> − 1).
          </li>
          <li>
            <strong>Static:</strong> when the GPU is idle and requests have arrived, take the first <em>S</em> waiting requests, prefill them one after another (whole prompts), then run decode steps with the whole batch
            (a finished request still counts in <em>n</em>; its slot is held) until the longest is done. Requests arriving meanwhile wait for the next batch.
          </li>
          <li>
            <strong>Continuous:</strong> before every decode step, admit arrived waiting requests while fewer than <em>S</em> are running and prefill each admitted prompt (whole, or in chunks of <em>K</em> tokens when chunked
            prefill is on: after every chunk, one decode step for the running requests runs before the next chunk). A finished request leaves at once and <em>n</em> counts only unfinished requests.
          </li>
          <li>Not modelled: the cache (never full), sampling cost, network, scheduling overhead, and the first request’s warm-up.</li>
        </ol>
      </div>
    </div>
  );
}
