// Interactive explorer: softmax, temperature, top-k, top-p, and seeded sampling on the five-token example.
// Colours: var(--cds-*) only. No network.
import { useId, useMemo, useState } from 'react';

const TOKENS = ['" time"', '" day"', '" sunny"', '" little"', '" banana"'];
const DEFAULT_LOGITS = [4.0, 2.5, 2.0, 1.0, -1.0];

// Mulberry32 seeded PRNG: deterministic across browsers.
function mulberry32(seed) {
  let a = (Number(seed) >>> 0) || 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function computeDistribution(logits, T, greedy, useTopK, topK, useTopP, topP) {
  const n = logits.length;
  const maxZ = Math.max(...logits);

  // Pre-filter probabilities via max-subtracted softmax(z / T)
  let rawExps;
  let sumExps;
  let preProbs;
  let argmaxIdx = 0;
  for (let i = 1; i < n; i += 1) {
    if (logits[i] > logits[argmaxIdx]) argmaxIdx = i;
  }

  if (greedy) {
    rawExps = logits.map((_, i) => (i === argmaxIdx ? 1 : 0));
    sumExps = 1;
    preProbs = logits.map((_, i) => (i === argmaxIdx ? 1 : 0));
  } else {
    rawExps = logits.map((z) => Math.exp((z - maxZ) / T));
    sumExps = rawExps.reduce((a, b) => a + b, 0);
    preProbs = rawExps.map((e) => e / sumExps);
  }

  // Sort token indices by descending pre-filter probability (stable tie-break by index)
  const order = logits.map((_, i) => i).sort((a, b) => preProbs[b] - preProbs[a] || a - b);

  // Active mask starts with all tokens kept
  const kept = new Array(n).fill(true);

  if (greedy) {
    for (let i = 0; i < n; i += 1) kept[i] = i === argmaxIdx;
  } else {
    if (useTopK) {
      const k = Math.max(1, Math.min(n, topK));
      for (let rank = k; rank < n; rank += 1) {
        kept[order[rank]] = false;
      }
    }
    if (useTopP) {
      // Renormalise survivors so far if top-k was also applied, then apply nucleus cut
      const surviving = order.filter((idx) => kept[idx]);
      const survSum = surviving.reduce((acc, idx) => acc + preProbs[idx], 0) || 1;
      let cum = 0;
      let reached = false;
      for (const idx of surviving) {
        if (reached) {
          kept[idx] = false;
        } else {
          cum += preProbs[idx] / survSum;
          if (cum >= topP - 1e-12) reached = true;
        }
      }
    }
  }

  const keptSum = preProbs.reduce((acc, p, i) => acc + (kept[i] ? p : 0), 0);
  const probs = preProbs.map((p, i) => (kept[i] && keptSum > 0 ? p / keptSum : 0));

  // Shannon entropy H = -sum p_i log p_i and perplexity e^H
  let H = 0;
  for (const p of probs) {
    if (p > 0) H -= p * Math.log(p);
  }
  const effectiveChoices = Math.exp(H);

  return { maxZ, rawExps, sumExps, preProbs, kept, keptSum, probs, H, effectiveChoices, argmaxIdx };
}

function drawSamples(probs, seed, count = 100) {
  const rng = mulberry32(seed);
  const cdf = [];
  let acc = 0;
  for (let i = 0; i < probs.length; i += 1) {
    acc += probs[i];
    cdf.push(acc);
  }
  if (cdf.length) cdf[cdf.length - 1] = 1;

  const counts = new Array(probs.length).fill(0);
  const draws = [];
  for (let s = 0; s < count; s += 1) {
    const u = rng();
    let pick = cdf.length - 1;
    for (let i = 0; i < cdf.length; i += 1) {
      if (u < cdf[i]) {
        pick = i;
        break;
      }
    }
    counts[pick] += 1;
    draws.push(pick);
  }
  return { counts, freqs: counts.map((c) => c / count), draws };
}

const fmtSigned = (n, d = 1) => {
  const v = Math.abs(n) < 1e-9 ? 0 : n;
  return v < 0 ? `−${Math.abs(v).toFixed(d)}` : v.toFixed(d);
};

export default function SoftmaxExplorer() {
  const idPrefix = useId();
  const [logits, setLogits] = useState(DEFAULT_LOGITS);
  const [sliderMax, setSliderMax] = useState(10.0);
  const [T, setT] = useState(1.0);
  const [greedy, setGreedy] = useState(false);
  const [useTopK, setUseTopK] = useState(false);
  const [topK, setTopK] = useState(2);
  const [useTopP, setUseTopP] = useState(false);
  const [topP, setTopP] = useState(0.9);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [seed, setSeed] = useState(42);
  const [sampleRun, setSampleRun] = useState(null);

  const dist = useMemo(
    () => computeDistribution(logits, T, greedy, useTopK, topK, useTopP, topP),
    [logits, T, greedy, useTopK, topK, useTopP, topP],
  );

  const updateLogit = (idx, value) => {
    setLogits((prev) => prev.map((v, i) => (i === idx ? value : v)));
    setSampleRun(null);
  };

  const addTen = () => {
    setLogits((prev) => {
      const next = prev.map((v) => Math.round((v + 10) * 10) / 10);
      const hi = Math.max(...next);
      if (hi > sliderMax) setSliderMax(Math.ceil(hi / 5) * 5);
      return next;
    });
  };

  const reset = () => {
    setLogits(DEFAULT_LOGITS);
    setSliderMax(10.0);
    setT(1.0);
    setGreedy(false);
    setUseTopK(false);
    setTopK(2);
    setUseTopP(false);
    setTopP(0.9);
    setSelectedIdx(0);
    setSeed(42);
    setSampleRun(null);
  };

  const onSample = () => {
    setSampleRun(drawSamples(dist.probs, seed, 100));
  };

  // SVG bar chart geometry
  const VB_W = 540;
  const VB_H = 232;
  const PAD = { top: 24, right: 18, bottom: 42, left: 48 };
  const PLOT_W = VB_W - PAD.left - PAD.right;
  const PLOT_H = VB_H - PAD.top - PAD.bottom;
  const toY = (p) => PAD.top + (1 - p) * PLOT_H;
  const slotW = PLOT_W / TOKENS.length;
  const barW = 46;
  const empBarW = 14;
  const yTicks = [0, 0.25, 0.5, 0.75, 1.0];

  const selZ = logits[selectedIdx];
  const selShifted = selZ - dist.maxZ;
  const selExp = dist.rawExps[selectedIdx];
  const selPreP = dist.preProbs[selectedIdx];
  const selP = dist.probs[selectedIdx];
  const selKept = dist.kept[selectedIdx];
  const filtered = !greedy && (useTopK || useTopP);

  return (
    <div className="explorer-root">
      {/* Header metric & legend */}
      <div className="explorer-header">
        <div>
          <span className="explorer-metric" aria-live="polite">
            effective choices = e<sup>H</sup> = {dist.effectiveChoices.toFixed(2)}
          </span>
          <span
            style={{
              marginLeft: '0.6rem',
              fontFamily: 'var(--font-mono)',
              fontSize: '0.72rem',
              color: 'var(--cds-text-secondary)',
            }}
          >
            (the perplexity of this distribution)
          </span>
        </div>
        <div className="explorer-legend" aria-label="Chart legend">
          <span className="explorer-legend-item">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
              <rect x="1" y="1" width="10" height="10" fill="var(--cds-chart-categorical-1)" />
            </svg>
            active p
          </span>
          {filtered && (
            <span className="explorer-legend-item">
              <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
                <rect
                  x="1.5"
                  y="1.5"
                  width="9"
                  height="9"
                  fill="none"
                  stroke="var(--cds-chart-axis)"
                  strokeWidth="1.2"
                  strokeDasharray="2.5 2"
                />
              </svg>
              filtered out
            </span>
          )}
          {sampleRun && (
            <span className="explorer-legend-item">
              <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
                <rect x="3" y="1" width="6" height="10" fill="var(--cds-chart-categorical-3)" stroke="var(--cds-chart-axis)" strokeWidth="1" />
              </svg>
              100 draws
            </span>
          )}
        </div>
      </div>

      {/* Probability bar chart */}
      <svg
        viewBox={`0 0 ${VB_W} ${VB_H}`}
        role="img"
        aria-label={`Softmax probabilities for five tokens: ${TOKENS.map((t, i) => `${t} ${dist.probs[i].toFixed(4)}`).join(', ')}. Effective choices ${dist.effectiveChoices.toFixed(2)}.`}
      >
        {yTicks.map((t) => (
          <g key={`yt-${t}`}>
            <line
              x1={PAD.left}
              y1={toY(t)}
              x2={PAD.left + PLOT_W}
              y2={toY(t)}
              stroke={t === 0 ? 'var(--cds-chart-axis)' : 'var(--cds-chart-grid)'}
              strokeWidth={t === 0 ? 1.3 : 1}
            />
            <text
              x={PAD.left - 8}
              y={toY(t) + 3.5}
              textAnchor="end"
              fontSize="10.5"
              fontFamily="var(--font-mono)"
              fill="var(--cds-text-secondary)"
            >
              {t === 0 || t === 1 ? t.toFixed(0) : t.toFixed(2)}
            </text>
          </g>
        ))}

        {TOKENS.map((tok, i) => {
          const cx = PAD.left + i * slotW + slotW / 2;
          const bx = sampleRun ? cx - (barW + empBarW + 4) / 2 : cx - barW / 2;
          const preP = dist.preProbs[i];
          const p = dist.probs[i];
          const kept = dist.kept[i];
          const isSel = i === selectedIdx;

          const preH = preP * PLOT_H;
          const pH = p * PLOT_H;
          const empP = sampleRun ? sampleRun.freqs[i] : 0;
          const empH = empP * PLOT_H;

          return (
            <g
              key={tok}
              role="button"
              tabIndex={0}
              aria-label={`Select ${tok}: logit ${logits[i].toFixed(1)}, probability ${p.toFixed(4)}${kept ? '' : ', filtered out'}`}
              aria-pressed={isSel}
              onClick={() => setSelectedIdx(i)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  setSelectedIdx(i);
                }
              }}
            >
              {/* Hit area */}
              <rect x={PAD.left + i * slotW + 2} y={PAD.top} width={slotW - 4} height={PLOT_H + 34} fill="transparent" />

              {/* Removed token: dashed empty outline at pre-filter height */}
              {!kept && preH > 0.5 && (
                <rect
                  x={bx}
                  y={toY(preP)}
                  width={barW}
                  height={Math.max(2, preH)}
                  fill="none"
                  stroke="var(--cds-chart-axis)"
                  strokeWidth="1.4"
                  strokeDasharray="3.5 2.5"
                />
              )}

              {/* Surviving token: filled bar */}
              {kept && (
                <rect
                  x={bx}
                  y={toY(p)}
                  width={barW}
                  height={Math.max(p > 0 ? 1.5 : 0, pH)}
                  fill={isSel ? 'var(--cds-chart-categorical-1)' : 'var(--cds-chart-categorical-2)'}
                  fillOpacity={isSel ? 0.92 : 0.65}
                  stroke={isSel ? 'var(--cds-chart-categorical-1)' : 'var(--cds-chart-categorical-2)'}
                  strokeWidth={isSel ? 1.8 : 1.1}
                />
              )}

              {/* Empirical frequency bar from Sample 100 */}
              {sampleRun && (
                <g>
                  <rect
                    x={bx + barW + 4}
                    y={toY(empP)}
                    width={empBarW}
                    height={Math.max(empP > 0 ? 1.5 : 0, empH)}
                    fill="var(--cds-chart-categorical-3)"
                    stroke="var(--cds-chart-axis)"
                    strokeWidth="1"
                  />
                  {sampleRun.counts[i] > 0 && (
                    <text
                      x={bx + barW + 4 + empBarW / 2}
                      y={toY(empP) - 4}
                      textAnchor="middle"
                      fontSize="9"
                      fontFamily="var(--font-mono)"
                      fill="var(--cds-text-secondary)"
                    >
                      {sampleRun.counts[i]}
                    </text>
                  )}
                </g>
              )}

              {/* Probability label to 4 decimals */}
              <text
                x={bx + barW / 2}
                y={toY(kept ? p : preP) - 6}
                textAnchor="middle"
                fontSize="11"
                fontFamily="var(--font-mono)"
                fontWeight={isSel ? 700 : 600}
                fill={kept ? 'var(--cds-text-primary)' : 'var(--cds-text-tertiary)'}
              >
                {p.toFixed(4)}
              </text>

              {/* Token label on x-axis */}
              <text
                x={cx}
                y={PAD.top + PLOT_H + 18}
                textAnchor="middle"
                fontSize="11.5"
                fontFamily="var(--font-mono)"
                fontWeight={isSel ? 700 : 500}
                fill={isSel ? 'var(--cds-text-primary)' : 'var(--cds-text-secondary)'}
              >
                {tok}
              </text>
              <text
                x={cx}
                y={PAD.top + PLOT_H + 33}
                textAnchor="middle"
                fontSize="10"
                fontFamily="var(--font-mono)"
                fill="var(--cds-text-tertiary)"
              >
                z={fmtSigned(logits[i])}
              </text>
            </g>
          );
        })}
      </svg>

      {/* Temperature, greedy, top-k, top-p controls */}
      <div className="explorer-controls">
        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={`${idPrefix}-T`}>temperature T</label>
            <output htmlFor={`${idPrefix}-T`}>{greedy ? '0 (greedy)' : T.toFixed(2)}</output>
          </div>
          <input
            id={`${idPrefix}-T`}
            type="range"
            min={0.05}
            max={3.0}
            step={0.05}
            value={T}
            disabled={greedy}
            onChange={(e) => {
              setT(Number(e.target.value));
              setSampleRun(null);
            }}
          />
          <label
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '0.4rem',
              fontFamily: 'var(--font-mono)',
              fontSize: '0.74rem',
              color: 'var(--cds-text-primary)',
              marginTop: '0.15rem',
            }}
          >
            <input
              type="checkbox"
              checked={greedy}
              onChange={(e) => {
                setGreedy(e.target.checked);
                setSampleRun(null);
              }}
            />
            greedy (T = 0)
          </label>
        </div>

        <div className="explorer-control">
          <div className="explorer-control-head">
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem' }}>
              <input
                type="checkbox"
                checked={useTopK}
                disabled={greedy}
                onChange={(e) => {
                  setUseTopK(e.target.checked);
                  setSampleRun(null);
                }}
              />
              top-k
            </label>
            <output htmlFor={`${idPrefix}-topk`}>{useTopK && !greedy ? `k = ${topK}` : 'off'}</output>
          </div>
          <input
            id={`${idPrefix}-topk`}
            type="range"
            min={1}
            max={5}
            step={1}
            value={topK}
            disabled={greedy || !useTopK}
            onChange={(e) => {
              setTopK(Number(e.target.value));
              setSampleRun(null);
            }}
          />
        </div>

        <div className="explorer-control">
          <div className="explorer-control-head">
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem' }}>
              <input
                type="checkbox"
                checked={useTopP}
                disabled={greedy}
                onChange={(e) => {
                  setUseTopP(e.target.checked);
                  setSampleRun(null);
                }}
              />
              top-p (nucleus)
            </label>
            <output htmlFor={`${idPrefix}-topp`}>{useTopP && !greedy ? `p = ${topP.toFixed(2)}` : 'off'}</output>
          </div>
          <input
            id={`${idPrefix}-topp`}
            type="range"
            min={0.05}
            max={1.0}
            step={0.05}
            value={topP}
            disabled={greedy || !useTopP}
            onChange={(e) => {
              setTopP(Number(e.target.value));
              setSampleRun(null);
            }}
          />
        </div>
      </div>

      {/* Five logit sliders */}
      <div className="explorer-controls">
        {TOKENS.map((tok, i) => {
          const sid = `${idPrefix}-z-${i}`;
          return (
            <div key={tok} className="explorer-control">
              <div className="explorer-control-head">
                <label htmlFor={sid}>{tok}</label>
                <output htmlFor={sid}>{fmtSigned(logits[i])}</output>
              </div>
              <input
                id={sid}
                type="range"
                min={-5.0}
                max={sliderMax}
                step={0.1}
                value={logits[i]}
                onChange={(e) => updateLogit(i, Number(e.target.value))}
              />
            </div>
          );
        })}
      </div>

      {/* Action buttons + Sampling panel */}
      <div className="explorer-inspector">
        <div className="explorer-inspector-head">
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.45rem', alignItems: 'center' }}>
            <button type="button" className="explorer-reset" onClick={addTen}>
              add +10 to all logits
            </button>
            <button type="button" className="explorer-reset" onClick={reset}>
              reset
            </button>
          </div>

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.45rem', alignItems: 'center' }}>
            <label htmlFor={`${idPrefix}-seed`}>
              seed
              <input
                id={`${idPrefix}-seed`}
                type="number"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value) || 0)}
                className="explorer-select"
                style={{ width: '4.5rem' }}
              />
            </label>
            <button
              type="button"
              className="explorer-reset"
              onClick={onSample}
              style={{
                borderColor: 'var(--cds-chart-categorical-1)',
                color: 'var(--cds-text-primary)',
                fontWeight: 600,
              }}
            >
              Sample 100
            </button>
          </div>
        </div>

        {/* Live formula readout for the selected token (max-subtracted) */}
        <div className="explorer-inspector-head">
          <label htmlFor={`${idPrefix}-tok`}>
            Inspect token (click any bar):
            <select
              id={`${idPrefix}-tok`}
              className="explorer-select"
              value={selectedIdx}
              onChange={(e) => setSelectedIdx(Number(e.target.value))}
            >
              {TOKENS.map((tok, i) => (
                <option key={tok} value={i}>
                  {tok} (z = {fmtSigned(logits[i])})
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="explorer-math" aria-live="polite">
          <div>
            m = max(z) = <strong>{fmtSigned(dist.maxZ)}</strong> · shifted logit z<sub>i</sub> − m ={' '}
            <strong>{fmtSigned(selShifted)}</strong> (always ≤ 0)
          </div>
          {greedy ? (
            <div>
              greedy (T = 0): argmax is <strong>{TOKENS[dist.argmaxIdx]}</strong> → p({TOKENS[selectedIdx]}) ={' '}
              <strong>{selP.toFixed(4)}</strong>
            </div>
          ) : (
            <div>
              e<sup>({fmtSigned(selShifted)}) / {T.toFixed(2)}</sup> ÷ {dist.sumExps.toFixed(4)} ={' '}
              {selExp.toFixed(4)} ÷ {dist.sumExps.toFixed(4)} = <strong>{selPreP.toFixed(4)}</strong>
              {filtered && (
                <>
                  {' '}→ after filter:{' '}
                  <strong>{selKept ? `${selP.toFixed(4)} (÷ ${dist.keptSum.toFixed(4)})` : '0.0000 (filtered out)'}</strong>
                </>
              )}
            </div>
          )}
          {sampleRun && (
            <div style={{ borderTop: '1px solid var(--cds-border)', paddingTop: '0.35rem', marginTop: '0.35rem' }}>
              <div>
                <strong>100 draws (seed {seed}):</strong>{' '}
                {TOKENS.map((tok, i) => `${tok} ${sampleRun.counts[i]}`).join(' · ')}
              </div>
              <div style={{ color: 'var(--cds-text-secondary)' }}>
                last 20 draws: {sampleRun.draws.slice(-20).map((idx) => TOKENS[idx]).join(', ')}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
