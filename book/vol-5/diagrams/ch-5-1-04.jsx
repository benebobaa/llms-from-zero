// IEEE float32, bfloat16, and float16 bit layouts with Lab 5.1 master-weight and GradScaler results.
export default function Ch5104PrecisionBitLayouts() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const cat1 = 'var(--cds-chart-categorical-1)';
  const cat2 = 'var(--cds-chart-categorical-2)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const tint = 'var(--cds-chart-reference-tint)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  const x0 = 20;
  const bitW = 14.5; // 32 bits = 464 px (x = 20..484); 16 bits = 232 px (x = 20..252)
  const barH = 34;
  const calloutX = 500;

  const formats = [
    {
      name: 'float32 (32 bits)',
      y: 66,
      expBits: 8,
      manBits: 23,
      expLabel: 'Exponent: 8 bits',
      manLabel: 'Mantissa: 23 bits',
      callouts: ['max 3.40×10³⁸', 'min normal 1.18×10⁻³⁸', 'eps 1.19×10⁻⁷'],
    },
    {
      name: 'bfloat16 (16 bits)',
      y: 150,
      expBits: 8,
      manBits: 7,
      expLabel: 'Exponent: 8 bits',
      manLabel: 'Mantissa: 7',
      truncated: true,
      callouts: ['max 3.39×10³⁸', 'min normal 1.18×10⁻³⁸', 'eps 7.81×10⁻³'],
    },
    {
      name: 'float16 (16 bits)',
      y: 236,
      expBits: 5,
      manBits: 10,
      expLabel: 'Exp: 5',
      manLabel: 'Mantissa: 10 bits',
      callouts: ['max 65,504 · eps 9.77×10⁻⁴', 'min normal 6.10×10⁻⁵', 'min subnorm 5.96×10⁻⁸'],
    },
  ];

  const title =
    'bfloat16 keeps float32’s 8-bit exponent for the same range at 7-bit mantissa precision; float16 keeps 10 mantissa bits but only 5 exponent bits, overflowing at 65,504 and underflowing below 6e-8.';

  return (
    <svg
      viewBox="0 0 760 468"
      role="img"
      aria-label={`float32, bfloat16, and float16 bit layouts: ${title} Master weights test (w = 1.0, 1,000 steps of minus 1e-4): pure bf16 and pure fp16 stall at 1.000000 while fp32 master reaches 0.899983. Playground 7a at loss 0.02379: unscaled fp16 has 27.31 percent exact-zero block gradients (6.89 M of 25.2 M) vs 0.00 percent for bf16 without a scaler.`}
      fontSize="13"
    >
      <title>{title}</title>
      <defs>
        <pattern id="c514-exp" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="6" height="6" fill={cat2} />
          <line x1="0" y1="0" x2="0" y2="6" stroke={cat1} strokeWidth="1.2" />
        </pattern>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        float32, bfloat16, and float16 bit layouts
      </text>

      {/* Legend */}
      <g fontSize="11.5" fill={quiet}>
        <rect x="442" y="16" width="12" height="12" fill={cat1} />
        <text x="459" y="26">sign (1 bit)</text>
        <rect x="536" y="16" width="14" height="12" fill="url(#c514-exp)" stroke={cat1} strokeWidth="1" />
        <text x="556" y="26">exponent</text>
        <rect x="626" y="16" width="14" height="12" fill={surface} stroke={edge} strokeWidth="1" />
        <text x="646" y="26">mantissa</text>
      </g>

      {/* Vertical alignment guide showing bf16 keeps fp32's exact 8-bit exponent */}
      <line x1={x0 + 1 * bitW} y1="74" x2={x0 + 1 * bitW} y2="210" stroke={grid} strokeWidth="1" strokeDasharray="3 2" />
      <line x1={x0 + 9 * bitW} y1="74" x2={x0 + 9 * bitW} y2="210" stroke={grid} strokeWidth="1" strokeDasharray="3 2" />

      {/* Three aligned bit-field strips */}
      {formats.map((f) => {
        const sW = 1 * bitW;
        const eW = f.expBits * bitW;
        const mW = f.manBits * bitW;
        const yBar = f.y + 8;
        return (
          <g key={f.name}>
            <text x={x0} y={f.y} fontSize="12.5" fontFamily={mono} fontWeight="700" fill={ink}>
              {f.name}
            </text>
            {/* Sign bit */}
            <rect x={x0} y={yBar} width={sW} height={barH} fill={cat1} stroke={cat1} strokeWidth="1.2" />
            <text x={x0 + sW / 2} y={yBar + 21} textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={bg}>
              S
            </text>
            {/* Exponent bits */}
            <rect x={x0 + sW} y={yBar} width={eW} height={barH} fill="url(#c514-exp)" stroke={cat1} strokeWidth="1.2" />
            <text
              x={x0 + sW + eW / 2}
              y={yBar + 21}
              textAnchor="middle"
              fontSize="11.5"
              fontFamily={mono}
              fontWeight="700"
              fill={bg}
              stroke={cat1}
              strokeWidth="2.8"
              paintOrder="stroke"
            >
              {f.expLabel}
            </text>
            {/* Mantissa bits */}
            <rect x={x0 + sW + eW} y={yBar} width={mW} height={barH} fill={surface} stroke={cat1} strokeWidth="1.2" />
            <text
              x={x0 + sW + eW + mW / 2}
              y={yBar + 21}
              textAnchor="middle"
              fontSize="11.5"
              fontFamily={mono}
              fontWeight="600"
              fill={ink}
            >
              {f.manLabel}
            </text>

            {/* Truncated 16 bits for bfloat16 */}
            {f.truncated && (
              <g>
                <rect
                  x={x0 + 16 * bitW}
                  y={yBar}
                  width={16 * bitW}
                  height={barH}
                  fill={bg}
                  stroke={edge}
                  strokeWidth="1.2"
                  strokeDasharray="5 3"
                />
                <text
                  x={x0 + 24 * bitW}
                  y={yBar + 21}
                  textAnchor="middle"
                  fontSize="11.5"
                  fill={quiet}
                >
                  16 lower mantissa bits dropped
                </text>
                <text
                  x={x0 + 5 * bitW}
                  y={yBar + barH + 15}
                  textAnchor="middle"
                  fontSize="11.5"
                  fontWeight="600"
                  fill={ink}
                >
                  same 8-bit exponent as fp32
                </text>
              </g>
            )}

            {/* Right callouts */}
            {f.callouts.map((line, i) => (
              <text
                key={line}
                x={calloutX}
                y={yBar + 7 + i * 15}
                fontSize="11.5"
                fontFamily={mono}
                fill={i === 0 ? ink : quiet}
                fontWeight={i === 0 ? '600' : '400'}
              >
                {line}
              </text>
            ))}
          </g>
        );
      })}

      {/* Bottom two compact callout boxes */}
      <g>
        <rect x="20" y="306" width="350" height="144" rx="8" fill={surface} stroke={edge} strokeWidth="1.25" />
        <text x="34" y="329" fontSize="12.5" fontWeight="700" fill={ink}>
          Why fp32 master weights are required
        </text>
        <text x="34" y="349" fontSize="11.5" fill={quiet}>
          w = 1.0, 1,000 steps of −10⁻⁴ (expected 0.900000):
        </text>
        <rect x="34" y="360" width="322" height="76" rx="6" fill={bg} stroke={grid} strokeWidth="1" />
        <text x="46" y="381" fontSize="12" fontFamily={mono} fill={quiet}>
          pure bf16   → 1.000000 (stalled)
        </text>
        <text x="46" y="402" fontSize="12" fontFamily={mono} fill={quiet}>
          pure fp16   → 1.000000 (stalled)
        </text>
        <text x="46" y="423" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
          fp32 master → 0.899983 (updates)
        </text>
      </g>

      <g>
        <rect x="390" y="306" width="350" height="144" rx="8" fill={surface} stroke={cat1} strokeWidth="1.35" />
        <text x="404" y="329" fontSize="12.5" fontWeight="700" fill={ink}>
          Why fp16 needs GradScaler (Playground 7a)
        </text>
        <text x="404" y="349" fontSize="11.5" fill={quiet}>
          SmallGPT at loss 0.02379 (25.2 M block grads):
        </text>
        <rect x="404" y="360" width="322" height="76" rx="6" fill={bg} stroke={grid} strokeWidth="1" />
        <text x="416" y="381" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
          unscaled fp16: 27.31 % exact-zero
        </text>
        <text x="416" y="400" fontSize="11.5" fill={quiet}>
          (6.89 M / 25.2 M block grads vanish)
        </text>
        <text x="416" y="423" fontSize="12" fontFamily={mono} fontWeight="700" fill={ink}>
          bf16 (no scaler): 0.00 % exact-zero
        </text>
      </g>
    </svg>
  );
}
