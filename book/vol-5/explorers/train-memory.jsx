// Interactive explorer: training memory calculator (static model state + activation estimate).
//
// Exact formulas (matching book/vol-5/ch-5-1.md Parts 1, 2, 5 and notebooks/src/lab-5-1-memory.py; 1 GB = 10^9 B):
//   Inference (16-bit):
//     weights = 2 * N, grads = 0, optimizer = 0, activations = 0 (excludes KV cache, Vol 6)
//   Training:
//     fp32:       weights = 4 * N, grads = 4 * N, master = 0,     b_act = 4
//     autocast:   weights = 4 * N, grads = 4 * N, master = 0,     b_act = 2
//     zero_mixed: weights = 2 * N, grads = 2 * N, master = 4 * N, b_act = 2
//     opt_state:  8 * N (AdamW) | 4 * N (SGD + momentum) | 0 (SGD)
//     optimizer = master + opt_state
//     activations (estimate, SDPA/FlashAttention, excluding [B, T, V] logits):
//       checkpointing off: 19 * L * B * T * d_model * b_act
//       checkpointing on:  (L + 19) * B * T * d_model * b_act
//
// Presets come from train-memory.props.json (data/make-props.py; SmallGPT N read from Lab 5.1 configs.csv).
// Server-rendered, then hydrated: no browser-only calls during render. Colours: var(--cds-*) only.
import { useId, useState } from 'react';

const VB_W = 560;
const VB_H = 186;
const PAD = { top: 44, right: 20, bottom: 48, left: 20 };
const PLOT_W = VB_W - PAD.left - PAD.right;
const PLOT_H = VB_H - PAD.top - PAD.bottom;
const mono = 'var(--font-mono, ui-monospace, Menlo, Consolas, monospace)';

const N_LOG_MIN = 7; // 10 M
const N_LOG_MAX = 11; // 100 B
const SEQ_OPTIONS = [128, 256, 512, 1024, 2048, 4096, 8192];

const DEFAULT_PRESETS = [
  {
    id: 'smallgpt-fp32',
    label: 'Lab 5.1 SmallGPT (29.7 M, fp32, B = 16)',
    params: 29676544,
    layers: 8,
    dModel: 512,
    batch: 16,
    seqLen: 512,
    precision: 'fp32',
    optimizer: 'adamw',
    checkpointing: false,
  },
];

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function group(n, d = 2) {
  const [i, f] = Number(n).toFixed(d).split('.');
  const g = i.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  return f !== undefined ? `${g}.${f}` : g;
}

function fmtGB(gb) {
  if (gb >= 1000) return group(gb, 1);
  return group(gb, 2);
}

function fmtParams(n) {
  if (n >= 1e9) {
    const b = n / 1e9;
    return b >= 10 ? `${b.toFixed(0)} B` : `${b.toFixed(1)} B`;
  }
  const m = n / 1e6;
  return m >= 100 ? `${m.toFixed(0)} M` : `${m.toFixed(1)} M`;
}

function niceAxisMax(raw) {
  if (raw <= 16) return 16;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const norm = raw / mag;
  const step = norm <= 1.2 ? 1.2 : norm <= 1.5 ? 1.5 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 3 ? 3 : norm <= 4 ? 4 : norm <= 5 ? 5 : norm <= 6 ? 6 : norm <= 8 ? 8 : 10;
  return step * mag;
}

function axisTicks(maxVal) {
  if (maxVal === 16) return [0, 4, 8, 12, 16];
  if (maxVal <= 100) return [0, 20, 40, 60, 80, maxVal];
  const step = niceAxisMax(maxVal / 4);
  const ticks = [0];
  for (let v = step; v < maxVal - step * 0.15; v += step) {
    ticks.push(Math.round(v));
  }
  ticks.push(Math.round(maxVal));
  return ticks;
}

export default function TrainMemoryExplorer({ presets = DEFAULT_PRESETS, initialPreset = 'smallgpt-fp32' }) {
  const idPrefix = useId().replace(/:/g, '');
  const list = presets.length ? presets : DEFAULT_PRESETS;
  const first = list.find((p) => p.id === initialPreset) || list[0];

  const [presetId, setPresetId] = useState(first.id);
  const [params, setParams] = useState(first.params);
  const [precision, setPrecision] = useState(first.precision);
  const [optimizer, setOptimizer] = useState(first.optimizer);
  const [batch, setBatch] = useState(first.batch);
  const [seqLen, setSeqLen] = useState(first.seqLen);
  const [layers, setLayers] = useState(first.layers);
  const [dModel, setDModel] = useState(first.dModel);
  const [checkpointing, setCheckpointing] = useState(Boolean(first.checkpointing));
  const [zoom16, setZoom16] = useState(false);

  const isInference = precision === 'inference';

  // ---- exact memory formulas (1 GB = 10^9 bytes) ----
  let weightsB = 0;
  let gradsB = 0;
  let optB = 0;
  let actB = 0;
  let bppStatic = 0;

  if (isInference) {
    weightsB = 2 * params;
    gradsB = 0;
    optB = 0;
    actB = 0;
    bppStatic = 2;
  } else {
    let masterB = 0;
    let bAct = 2;
    if (precision === 'fp32') {
      weightsB = 4 * params;
      gradsB = 4 * params;
      masterB = 0;
      bAct = 4;
    } else if (precision === 'autocast') {
      weightsB = 4 * params;
      gradsB = 4 * params;
      masterB = 0;
      bAct = 2;
    } else {
      // zero_mixed
      weightsB = 2 * params;
      gradsB = 2 * params;
      masterB = 4 * params;
      bAct = 2;
    }

    const optStateB = optimizer === 'adamw' ? 8 * params : optimizer === 'sgd_momentum' ? 4 * params : 0;
    optB = masterB + optStateB;
    bppStatic = Math.round((weightsB + gradsB + optB) / params);

    const blockMult = checkpointing ? layers + 19 : 19 * layers;
    actB = blockMult * batch * seqLen * dModel * bAct;
  }

  const weightsGB = weightsB / 1e9;
  const gradsGB = gradsB / 1e9;
  const optGB = optB / 1e9;
  const staticGB = weightsGB + gradsGB + optGB;
  const actGB = actB / 1e9;
  const totalGB = staticGB + actGB;

  const fits12 = totalGB <= 12;
  const fits80 = totalGB <= 80;
  const canZoom = totalGB <= 15;
  const zoomed = canZoom && zoom16;

  // ---- chart geometry ----
  const axisMax = zoomed ? 16 : niceAxisMax(Math.max(95, totalGB * 1.12));
  const toX = (gb) => PAD.left + (clamp(gb, 0, axisMax) / axisMax) * PLOT_W;
  const ticks = axisTicks(axisMax);
  const bottom = PAD.top + PLOT_H;
  const barY = PAD.top + 28;
  const barH = 38;

  const optHatchId = `${idPrefix}-opt-hatch`;
  const actHatchId = `${idPrefix}-act-hatch`;
  const halo = { stroke: 'var(--cds-bg-primary)', strokeWidth: 3.5, paintOrder: 'stroke' };

  const segments = [
    { id: 'weights', label: 'Weights', short: 'W', gb: weightsGB, fill: 'var(--cds-chart-categorical-1)', textFill: 'var(--cds-bg-primary)' },
    { id: 'grads', label: 'Gradients', short: 'G', gb: gradsGB, fill: 'var(--cds-chart-categorical-2)', textFill: 'var(--cds-bg-primary)' },
    { id: 'optimizer', label: 'Optimizer (+ master)', short: 'Opt', gb: optGB, fill: `url(#${optHatchId})`, textFill: 'var(--cds-text-primary)' },
    { id: 'activations', label: 'Activations (est.)', short: 'Act', gb: actGB, fill: `url(#${actHatchId})`, textFill: 'var(--cds-text-primary)' },
  ];

  let cursorGB = 0;
  const laidSegs = segments.map((s) => {
    const x0 = toX(cursorGB);
    cursorGB += s.gb;
    const x1 = toX(cursorGB);
    return { ...s, x: x0, w: Math.max(0, x1 - x0) };
  });

  const x12 = toX(12);
  const x80 = toX(80);
  const show80 = !zoomed && 80 <= axisMax;

  // ---- handlers ----
  const applyPreset = (id) => {
    const p = list.find((item) => item.id === id);
    if (!p) return;
    setPresetId(p.id);
    setParams(p.params);
    setPrecision(p.precision);
    setOptimizer(p.optimizer);
    setBatch(p.batch);
    setSeqLen(p.seqLen);
    setLayers(p.layers);
    setDModel(p.dModel);
    setCheckpointing(Boolean(p.checkpointing));
    if (p.params > 1e9) setZoom16(false);
  };

  const reset = () => {
    applyPreset(first.id);
    setZoom16(false);
  };

  const seqIdx = Math.max(0, SEQ_OPTIONS.indexOf(seqLen));

  const presetSelId = `${idPrefix}-preset`;
  const paramsId = `${idPrefix}-params`;
  const precId = `${idPrefix}-prec`;
  const optId = `${idPrefix}-opt`;
  const batchId = `${idPrefix}-batch`;
  const seqId = `${idPrefix}-seq`;
  const layersId = `${idPrefix}-layers`;
  const dModelId = `${idPrefix}-dmodel`;
  const ckptId = `${idPrefix}-ckpt`;
  const zoomId = `${idPrefix}-zoom`;

  return (
    <div className="explorer-root">
      <div className="explorer-header">
        <span className="explorer-metric" aria-live="polite">
          Total: {fmtGB(totalGB)} GB · fits 12 GB? {fits12 ? 'Yes' : 'No'} · fits 80 GB? {fits80 ? 'Yes' : 'No'}
        </span>
        <div className="explorer-legend" aria-label="Memory bucket legend">
          <span className="explorer-legend-item">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
              <rect x="1" y="1" width="10" height="10" fill="var(--cds-chart-categorical-1)" />
            </svg>
            Weights
          </span>
          <span className="explorer-legend-item">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
              <rect x="1" y="1" width="10" height="10" fill="var(--cds-chart-categorical-2)" />
            </svg>
            Grads
          </span>
          <span className="explorer-legend-item">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
              <rect x="1" y="1" width="10" height="10" fill="var(--cds-chart-categorical-3)" stroke="var(--cds-chart-categorical-1)" strokeWidth="1" />
              <line x1="1" y1="11" x2="11" y2="1" stroke="var(--cds-bg-primary)" strokeWidth="1.5" />
            </svg>
            Optimizer (+ master)
          </span>
          <span className="explorer-legend-item">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
              <rect x="1" y="1" width="10" height="10" fill="var(--cds-chart-reference-tint)" stroke="var(--cds-chart-categorical-1)" strokeWidth="1" />
              <line x1="1" y1="1" x2="11" y2="11" stroke="var(--cds-chart-categorical-2)" strokeWidth="1.3" />
              <line x1="6" y1="1" x2="11" y2="6" stroke="var(--cds-chart-categorical-2)" strokeWidth="1.3" />
            </svg>
            Activations (est.)
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${VB_W} ${VB_H}`}
        role="img"
        aria-label={`Stacked training memory bar chart: total ${fmtGB(totalGB)} GB consisting of weights ${fmtGB(weightsGB)} GB, gradients ${fmtGB(gradsGB)} GB, optimizer ${fmtGB(optGB)} GB, and estimated activations ${fmtGB(actGB)} GB. Reference lines at 12 GB (RTX 3060, ${fits12 ? 'fits' : 'exceeds'}) and 80 GB (H100 or A100, ${fits80 ? 'fits' : 'exceeds'}).`}
      >
        <defs>
          <pattern id={optHatchId} width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="7" height="7" fill="var(--cds-chart-categorical-3)" />
            <line x1="0" y1="0" x2="0" y2="7" stroke="var(--cds-bg-primary)" strokeWidth="1.6" />
          </pattern>
          <pattern id={actHatchId} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
            <rect width="6" height="6" fill="var(--cds-chart-reference-tint)" />
            <line x1="0" y1="0" x2="0" y2="6" stroke="var(--cds-chart-categorical-2)" strokeWidth="1.4" />
          </pattern>
        </defs>

        {/* Plot frame and vertical grid lines */}
        <rect x={PAD.left} y={PAD.top} width={PLOT_W} height={PLOT_H} fill="var(--cds-bg-primary)" stroke="var(--cds-chart-axis)" strokeWidth="1" />
        {ticks.map((v) => {
          const tx = toX(v);
          return (
            <g key={`t-${v}`}>
              <line x1={tx} y1={PAD.top} x2={tx} y2={bottom} stroke="var(--cds-chart-grid)" strokeWidth="1" />
              <text x={tx} y={bottom + 16} textAnchor="middle" fontSize="11" fontFamily={mono} fill="var(--cds-text-secondary)">
                {group(v, 0)}
              </text>
            </g>
          );
        })}
        <text x={PAD.left + PLOT_W / 2} y={VB_H - 8} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill="var(--cds-text-primary)">
          memory (GB, 1 GB = 10⁹ bytes){zoomed ? ' · zoomed 0–16 GB (80 GB off right →)' : ''}
        </text>

        {/* Stacked memory segments */}
        {laidSegs.map((s) =>
          s.w > 0.3 ? (
            <g key={s.id}>
              <rect
                x={s.x}
                y={barY}
                width={s.w}
                height={barH}
                fill={s.fill}
                stroke="var(--cds-chart-categorical-1)"
                strokeWidth="1.1"
              />
              {s.w >= 34 && (
                <text
                  x={s.x + s.w / 2}
                  y={barY + barH / 2 + 4}
                  textAnchor="middle"
                  fontSize="11"
                  fontFamily={mono}
                  fontWeight="700"
                  fill={s.textFill}
                  stroke={s.textFill === 'var(--cds-text-primary)' ? 'var(--cds-bg-primary)' : 'none'}
                  strokeWidth={s.textFill === 'var(--cds-text-primary)' ? 3 : 0}
                  paintOrder="stroke"
                >
                  {s.short}
                </text>
              )}
            </g>
          ) : null,
        )}

        {/* Direct total callout at end of stacked bar */}
        <text
          x={toX(totalGB) > PAD.left + PLOT_W - 76 ? toX(totalGB) - 6 : toX(totalGB) + 7}
          y={barY + barH / 2 + 4}
          textAnchor={toX(totalGB) > PAD.left + PLOT_W - 76 ? 'end' : 'start'}
          fontSize="11.5"
          fontFamily={mono}
          fontWeight="700"
          fill="var(--cds-text-primary)"
          {...halo}
        >
          {`${fmtGB(totalGB)} GB`}
        </text>

        {/* Reference line: 12 GB (RTX 3060) */}
        <g>
          <line
            x1={x12}
            y1={PAD.top - 4}
            x2={x12}
            y2={bottom}
            stroke="var(--cds-chart-reference)"
            strokeWidth="1.6"
            strokeDasharray="5 3"
          />
          <text
            x={clamp(x12, PAD.left + 44, PAD.left + PLOT_W - 44)}
            y={PAD.top - 10}
            textAnchor={x12 < PAD.left + 80 ? 'start' : 'middle'}
            fontSize="11"
            fontFamily={mono}
            fontWeight="700"
            fill="var(--cds-text-primary)"
            {...halo}
          >
            12 GB (RTX 3060)
          </text>
        </g>

        {/* Reference line: 80 GB (H100 / A100) */}
        {show80 && (
          <g>
            <line
              x1={x80}
              y1={PAD.top - 4}
              x2={x80}
              y2={bottom}
              stroke="var(--cds-chart-categorical-2)"
              strokeWidth="1.6"
              strokeDasharray="2.5 3"
            />
            <text
              x={x80 - x12 < 110 ? Math.min(PAD.left + PLOT_W - 4, x80 + 6) : clamp(x80, PAD.left + 64, PAD.left + PLOT_W - 64)}
              y={x80 - x12 < 110 ? PAD.top - 24 : PAD.top - 10}
              textAnchor={x80 > PAD.left + PLOT_W - 70 ? 'end' : x80 - x12 < 110 ? 'start' : 'middle'}
              fontSize="11"
              fontFamily={mono}
              fontWeight="600"
              fill="var(--cds-text-secondary)"
              {...halo}
            >
              80 GB (H100 / A100)
            </text>
          </g>
        )}
      </svg>

      {/* Controls */}
      <div className="explorer-controls">
        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={presetSelId}>Preset</label>
            <output htmlFor={presetSelId}>{presetId === 'custom' ? 'custom' : 'preset'}</output>
          </div>
          <select
            id={presetSelId}
            className="explorer-select"
            value={presetId}
            onChange={(e) => applyPreset(e.target.value)}
          >
            {presetId === 'custom' && <option value="custom">custom (controls edited)</option>}
            {list.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
          </select>
        </div>

        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={paramsId}>Parameters N</label>
            <output htmlFor={paramsId}>{fmtParams(params)}</output>
          </div>
          <input
            id={paramsId}
            type="range"
            min={N_LOG_MIN}
            max={N_LOG_MAX}
            step={0.01}
            value={clamp(Math.log10(params), N_LOG_MIN, N_LOG_MAX)}
            aria-valuetext={`${fmtParams(params)} parameters`}
            onChange={(e) => {
              setParams(Math.round(10 ** Number(e.target.value)));
              setPresetId('custom');
            }}
          />
        </div>

        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={precId}>Precision</label>
            <output htmlFor={precId}>{isInference ? 'inference' : precision === 'fp32' ? 'fp32' : '16-bit'}</output>
          </div>
          <select
            id={precId}
            className="explorer-select"
            value={precision}
            onChange={(e) => {
              setPrecision(e.target.value);
              setPresetId('custom');
            }}
          >
            <option value="fp32">fp32</option>
            <option value="autocast">bf16 / fp16 (PyTorch autocast)</option>
            <option value="zero_mixed">bf16 / fp16 (ZeRO 16-bit + master)</option>
            <option value="inference">16-bit inference (no training)</option>
          </select>
        </div>

        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={optId}>Optimizer</label>
            <output htmlFor={optId}>
              {isInference ? 'none' : optimizer === 'adamw' ? '8 B/p' : optimizer === 'sgd_momentum' ? '4 B/p' : '0 B/p'}
            </output>
          </div>
          <select
            id={optId}
            className="explorer-select"
            value={optimizer}
            disabled={isInference}
            onChange={(e) => {
              setOptimizer(e.target.value);
              setPresetId('custom');
            }}
          >
            <option value="adamw">AdamW (8 B/p)</option>
            <option value="sgd_momentum">SGD + momentum (4 B/p)</option>
            <option value="sgd">SGD (0 B/p)</option>
          </select>
        </div>

        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={batchId}>Micro-batch B</label>
            <output htmlFor={batchId}>{batch}</output>
          </div>
          <input
            id={batchId}
            type="range"
            min={1}
            max={128}
            step={1}
            value={batch}
            onChange={(e) => {
              setBatch(Number(e.target.value));
              setPresetId('custom');
            }}
          />
        </div>

        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={seqId}>Sequence length T</label>
            <output htmlFor={seqId}>{group(seqLen, 0)}</output>
          </div>
          <input
            id={seqId}
            type="range"
            min={0}
            max={SEQ_OPTIONS.length - 1}
            step={1}
            value={seqIdx}
            aria-valuetext={`${group(seqLen, 0)} tokens`}
            onChange={(e) => {
              setSeqLen(SEQ_OPTIONS[Number(e.target.value)]);
              setPresetId('custom');
            }}
          />
        </div>

        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={layersId}>Layers L</label>
            <output htmlFor={layersId}>{layers}</output>
          </div>
          <input
            id={layersId}
            type="range"
            min={4}
            max={96}
            step={1}
            value={layers}
            onChange={(e) => {
              setLayers(Number(e.target.value));
              setPresetId('custom');
            }}
          />
        </div>

        <div className="explorer-control">
          <div className="explorer-control-head">
            <label htmlFor={dModelId}>Width d_model</label>
            <output htmlFor={dModelId}>{group(dModel, 0)}</output>
          </div>
          <input
            id={dModelId}
            type="range"
            min={128}
            max={8192}
            step={128}
            value={dModel}
            onChange={(e) => {
              setDModel(Number(e.target.value));
              setPresetId('custom');
            }}
          />
        </div>

        <div className="explorer-control">
          <div className="explorer-control-head">
            <span style={{ color: 'var(--cds-text-secondary)', fontWeight: 500 }}>Checkpointing</span>
            <output htmlFor={ckptId}>{isInference ? 'n/a' : checkpointing ? 'on' : 'off'}</output>
          </div>
          <label
            htmlFor={ckptId}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '0.45rem',
              fontFamily: mono,
              fontSize: '0.75rem',
              color: isInference ? 'var(--cds-text-tertiary)' : 'var(--cds-text-primary)',
              paddingTop: '0.2rem',
              cursor: isInference ? 'not-allowed' : 'pointer',
            }}
          >
            <input
              id={ckptId}
              type="checkbox"
              checked={checkpointing}
              disabled={isInference}
              style={{ accentColor: 'var(--cds-chart-categorical-1)' }}
              onChange={(e) => {
                setCheckpointing(e.target.checked);
                setPresetId('custom');
              }}
            />
            Activation checkpointing
          </label>
        </div>
      </div>

      {/* Live readout and zoom/reset controls */}
      <div className="explorer-inspector">
        <div className="explorer-inspector-head">
          <label
            htmlFor={zoomId}
            style={{
              cursor: canZoom ? 'pointer' : 'not-allowed',
              color: canZoom ? 'var(--cds-text-primary)' : 'var(--cds-text-tertiary)',
            }}
          >
            <input
              id={zoomId}
              type="checkbox"
              checked={zoomed}
              disabled={!canZoom}
              style={{ accentColor: 'var(--cds-chart-categorical-1)' }}
              onChange={(e) => setZoom16(e.target.checked)}
            />
            Zoom 0–16 GB {canZoom ? '(shows 12 GB RTX 3060 clearly)' : '(available under 15 GB)'}
          </label>
          <button type="button" className="explorer-reset" onClick={reset}>
            Reset
          </button>
        </div>

        <div className="explorer-math" aria-live="polite">
          <div>
            Weights <strong>{fmtGB(weightsGB)} GB</strong> + Grads <strong>{fmtGB(gradsGB)} GB</strong> + Optimizer{' '}
            <strong>{fmtGB(optGB)} GB</strong> (static <strong>{fmtGB(staticGB)} GB</strong> = {bppStatic} B/param) + Activations (est.){' '}
            <strong>{fmtGB(actGB)} GB</strong> = Total <strong>{fmtGB(totalGB)} GB</strong>
            {isInference ? ' · excludes KV cache, Vol 6' : ''}
          </div>
          <div style={{ color: 'var(--cds-text-secondary)' }}>
            Activations are an estimate (~19 · B · T · d per layer with SDPA/FlashAttention, or L + 19 with per-block checkpointing) and omit the [B, T, V] logits tensor and CUDA allocator overhead.
          </div>
        </div>
      </div>
    </div>
  );
}
