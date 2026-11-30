// CHART: Measured peak VRAM, step time (B_eff = 16, T = 512), and max single micro-batch on RTX 3060.
// Reads ch-5-1-07.props.json (data/make-props.py from configs.csv and max-batch.csv).
export default function Ch5107MeasuredConfigsAndMaxBatch({
  configs = [],
  bf16Callout = '',
  all3Callout = '',
  maxBatches = [],
}) {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const cat1 = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const cat3 = 'var(--cds-chart-categorical-3)';
  const cat4 = 'var(--cds-chart-categorical-4)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const tint = 'var(--cds-chart-reference-tint)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // Left panel: stacked VRAM bars (0..4,000 MB) + aligned step-time dot-bars (0..400 ms)
  const vramX = 148;
  const vramW = 166;
  const vramMax = 4000;
  const vramToW = (mb) => (mb / vramMax) * vramW;
  const vramTicks = [0, 2000, 4000];

  const msX = 382;
  const msW = 60;
  const msMax = 400;
  const msToX = (ms) => msX + (ms / msMax) * msW;

  const rowY0 = 104;
  const rowPitch = 36;
  const barH = 18;
  const leftBottom = rowY0 + configs.length * rowPitch - 6;

  // Right panel: vertical bars for max single micro-batch on 12 GB (0..210)
  const rx0 = 528;
  const rPlotW = 212;
  const rTop = 104;
  const rPlotH = 196;
  const rBottom = rTop + rPlotH;
  const rMax = 210;
  const rToY = (b) => rBottom - (b / rMax) * rPlotH;
  const rTicks = [0, 50, 100, 150, 200];

  const barFills = [cat4, cat3, 'url(#c517-hatch)', cat1];
  const shortCfg = (name) => {
    if (name === 'fp32 + ckpt') return ['fp32', '+ ckpt'];
    if (name === 'bf16 + ckpt') return ['bf16', '+ ckpt'];
    return [name, ''];
  };

  const title =
    'Measured on the 12 GB RTX 3060: combining bf16, gradient accumulation, and activation checkpointing cuts peak VRAM 4.93 times while running 1.97 times faster than fp32, and raises max single batch 3.43 times to 185.';

  return (
    <svg
      viewBox="0 0 760 458"
      role="img"
      aria-label={`Measured peak VRAM, step time, and max batch on RTX 3060: ${title} Left panel at B_eff = 16, T = 512: ${bf16Callout}; ${all3Callout}. Right panel largest single micro-batch on 12 GB at T = 512: fp32 54, bf16 82, fp32 + ckpt 140, bf16 + ckpt 185 (3.43x). With gradient accumulation, VRAM no longer limits the effective batch.`}
      fontSize="13"
    >
      <title>{title}</title>
      <defs>
        <pattern id="c517-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="6" height="6" fill={tint} />
          <line x1="0" y1="0" x2="0" y2="6" stroke={cat1} strokeWidth="1.4" />
        </pattern>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Measured peak VRAM, step time, and max batch on RTX 3060
      </text>

      {/* ==================== LEFT PANEL ==================== */}
      <text x="20" y="54" fontSize="11.5" fontFamily={mono} fontWeight="700" letterSpacing="0.03em" fill={quiet}>
        A · B_EFF = 16, T = 512 (8,192 TOK/STEP)
      </text>

      {/* Legend */}
      <g fontSize="11.5" fill={quiet}>
        <rect x="20" y="66" width="12" height="10" fill={cat1} />
        <text x="37" y="75">static (~485 MB)</text>
        <rect x="148" y="66" width="12" height="10" fill="url(#c517-hatch)" stroke={cat1} strokeWidth="1" />
        <text x="165" y="75">activations</text>
        <text x={msX} y="75" fontFamily={mono} fontWeight="600" fill={ink}>
          step time
        </text>
      </g>

      {/* Column headers */}
      <text x={vramX} y="94" fontSize="11.5" fontFamily={mono} fill={quiet}>
        Peak VRAM (MB)
      </text>
      <text x={msX} y="94" fontSize="11.5" fontFamily={mono} fill={quiet}>
        ms / step
      </text>

      {/* VRAM vertical gridlines */}
      {vramTicks.map((t) => {
        const gx = vramX + vramToW(t);
        return (
          <g key={`vt-${t}`}>
            <line x1={gx} y1="98" x2={gx} y2={leftBottom} stroke={grid} strokeWidth="1" />
            <text x={gx} y={leftBottom + 16} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
              {t.toLocaleString('en-US')}
            </text>
          </g>
        );
      })}
      <line x1={vramX} y1={leftBottom} x2={vramX + vramW} y2={leftBottom} stroke={edge} strokeWidth="1.1" />

      {/* ms/step axis baseline */}
      <line x1={msX} y1="98" x2={msX} y2={leftBottom} stroke={edge} strokeWidth="1" />
      <line x1={msX + msW} y1="98" x2={msX + msW} y2={leftBottom} stroke={grid} strokeWidth="1" />
      <text x={msX} y={leftBottom + 16} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        0
      </text>
      <text x={msX + msW} y={leftBottom + 16} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        400
      </text>

      {/* Six config rows */}
      {configs.map((c, i) => {
        const y = rowY0 + i * rowPitch;
        const sw = vramToW(c.staticMB);
        const aw = vramToW(c.activationsMB);
        const isBest = i === configs.length - 1;
        const mx = msToX(c.ms);
        return (
          <g key={c.config}>
            <text
              x={vramX - 8}
              y={y + 13}
              textAnchor="end"
              fontSize="11.5"
              fontWeight={isBest || c.config === 'fp32' ? '700' : '500'}
              fill={ink}
            >
              {c.config}
            </text>
            {/* Static segment */}
            <rect x={vramX} y={y} width={sw} height={barH} fill={cat1} stroke={cat1} strokeWidth="1" />
            {/* Activations segment */}
            <rect
              x={vramX + sw}
              y={y}
              width={aw}
              height={barH}
              fill="url(#c517-hatch)"
              stroke={cat1}
              strokeWidth="1"
            />
            {/* Direct total VRAM label */}
            <text
              x={vramX + sw + aw + 5}
              y={y + 13}
              fontSize="11.5"
              fontFamily={mono}
              fontWeight={isBest || c.config === 'fp32' ? '700' : '500'}
              fill={ink}
            >
              {c.peakLabel.replace(' MB', '')}
            </text>

            {/* Aligned step-time dot-bar */}
            <line x1={msX} y1={y + barH / 2} x2={mx} y2={y + barH / 2} stroke={cat2} strokeWidth="2" />
            <circle cx={mx} cy={y + barH / 2} r="4" fill={isBest || c.config === 'bf16' ? cat1 : cat2} />
            <text
              x="504"
              y={y + 13}
              textAnchor="end"
              fontSize="11.5"
              fontFamily={mono}
              fontWeight={c.config === 'bf16' || isBest ? '700' : '400'}
              fill={ink}
            >
              {c.msLabel}
            </text>
          </g>
        );
      })}

      {/* Direct callout badges under left panel */}
      <rect x="20" y="346" width="484" height="66" rx="8" fill={surface} stroke={edge} strokeWidth="1.15" />
      <text x="34" y="370" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        {bf16Callout}
      </text>
      <text x="34" y="394" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
        {all3Callout}
      </text>

      {/* Vertical divider */}
      <line x1="516" y1="48" x2="516" y2="416" stroke={grid} strokeWidth="1.2" />

      {/* ==================== RIGHT PANEL ==================== */}
      <text x="528" y="54" fontSize="11.5" fontFamily={mono} fontWeight="700" letterSpacing="0.03em" fill={quiet}>
        B · MAX BATCH (12 GB, T = 512)
      </text>
      <text x="528" y="75" fontSize="11.5" fill={quiet}>
        largest single micro-batch (K = 1)
      </text>

      {/* Right panel horizontal gridlines */}
      {rTicks.map((t) => {
        const gy = rToY(t);
        return (
          <g key={`rt-${t}`}>
            <line x1={rx0 + 24} y1={gy} x2="742" y2={gy} stroke={grid} strokeWidth="1" />
            <text x={rx0 + 20} y={gy + 4} textAnchor="end" fontSize="11.5" fontFamily={mono} fill={quiet}>
              {t}
            </text>
          </g>
        );
      })}
      <line x1={rx0 + 24} y1={rBottom} x2="742" y2={rBottom} stroke={edge} strokeWidth="1.15" />

      {/* Four vertical max-batch bars */}
      {maxBatches.map((m, i) => {
        const bw = 34;
        const gap = 14;
        const bx = rx0 + 32 + i * (bw + gap);
        const cx = bx + bw / 2;
        const by = rToY(m.maxBatch);
        const bh = rBottom - by;
        const [l1, l2] = shortCfg(m.config);
        const isMax = i === maxBatches.length - 1;
        return (
          <g key={m.config}>
            <rect
              x={bx}
              y={by}
              width={bw}
              height={bh}
              fill={barFills[i] || cat2}
              stroke={cat1}
              strokeWidth={isMax ? 1.5 : 1.1}
            />
            <text
              x={cx}
              y={by - 6}
              textAnchor="middle"
              fontSize="12"
              fontFamily={mono}
              fontWeight="700"
              fill={ink}
            >
              {m.maxBatch}
            </text>
            {isMax && (
              <text
                x={cx}
                y={by - 21}
                textAnchor="middle"
                fontSize="11.5"
                fontFamily={mono}
                fontWeight="700"
                fill={ink}
              >
                {m.multLabel}
              </text>
            )}
            <text x={cx} y={rBottom + 16} textAnchor="middle" fontSize="11.5" fontWeight={isMax ? '700' : '500'} fill={ink}>
              {l1}
            </text>
            {l2 && (
              <text x={cx} y={rBottom + 30} textAnchor="middle" fontSize="11.5" fontWeight={isMax ? '700' : '500'} fill={ink}>
                {l2}
              </text>
            )}
            <text x={cx} y={rBottom + 46} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
              {m.tokKLabel.replace(' tok/s', '')}
            </text>
          </g>
        );
      })}
      <text x="646" y={rBottom + 61} textAnchor="middle" fontSize="11.5" fill={quiet}>
        (throughput: k tok/s)
      </text>

      {/* Small note under right panel */}
      <rect x="528" y="370" width="214" height="42" rx="6" fill={surface} stroke={edge} strokeWidth="1" />
      <text x="635" y="388" textAnchor="middle" fontSize="11.5" fill={ink}>
        With gradient accumulation,
      </text>
      <text x="635" y="404" textAnchor="middle" fontSize="11.5" fill={quiet}>
        VRAM no longer limits the batch
      </text>

      {/* Footnote */}
      <text x="20" y="444" fontSize="11.5" fill={quiet}>
        RTX 3060 12 GB (11.63 GiB CUDA), SmallGPT 29.7 M, median of 7 steps (left) / 3 steps (right), CUDA events; Lab 5.1
      </text>
    </svg>
  );
}
