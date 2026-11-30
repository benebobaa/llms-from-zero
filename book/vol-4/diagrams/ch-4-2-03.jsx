export default function Ch4203CoalescedVsStrided() {
  const edge = 'var(--cds-chart-axis)';
  const grid = 'var(--cds-chart-grid)';
  const accent = 'var(--cds-chart-categorical-1)';
  const shade = 'var(--cds-chart-categorical-4)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // Top panel (Strided): 4 separated 32-byte sectors (8 floats x 15 px = 120 px each)
  const sFloatW = 15;
  const sSecW = 8 * sFloatW; // 120
  const sGap = 44;
  const sStartX = 36;
  const sSecX = (i) => sStartX + i * (sSecW + sGap);
  const sMemY = 166;
  const sThrX = [98, 152, 206, 260];

  // Bottom panel (Coalesced): 4 contiguous 32-byte sectors (8 floats x 16 px = 128 px each, total 512 px)
  const cFloatW = 16;
  const cSecW = 8 * cFloatW; // 128
  const cStartX = 36;
  const cMemY = 410;
  const cThrY = 342;

  const point =
    'Coalesced versus strided memory access across a 32-thread warp. Strided (row on threadIdx.x): lanes 0, 1, 2, 3 jump by stride N floats (4N bytes) into four different 32-byte cache sectors, wasting 7 of 8 floats per sector; Nsight Compute at N equals 2,048 measures 4,563.4 million global load sectors and 202.4 GFLOP/s at N equals 4,096. Coalesced (col on threadIdx.x): lanes 0 to 31 drop straight into contiguous floats B[k, 0..31] packed into four 32-byte sectors (one 128-byte cache line), while A[row, k] broadcasts to all lanes; Nsight Compute measures 1,073.7 million sectors (4.25x fewer) and 823.3 GFLOP/s (4.07x faster).';

  return (
    <svg viewBox="0 0 760 562" role="img" aria-label={point} fontSize="13">
      <title>{point}</title>
      <defs>
        <marker
          id="coal-arrow"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="5.5"
          markerHeight="5.5"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={accent} />
        </marker>
        <marker
          id="coal-arrow-quiet"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="5.5"
          markerHeight="5.5"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
      </defs>

      <text x="20" y="28" fontSize="15" fontWeight="600" fill={ink}>
        Warp memory access: strided column reads vs coalesced row reads
      </text>

      {/* ==================== TOP PANEL: STRIDED ==================== */}
      <rect x="20" y="44" width="720" height="238" rx="10" fill={surface} stroke={edge} strokeWidth="1.25" />
      <text x="36" y="67" fontSize="13" fontWeight="700" fill={ink}>
        Strided (row on threadIdx.x)
      </text>
      <text x="724" y="67" textAnchor="end" fontSize="11.5" fill={quiet}>
        stride = N floats (4N bytes) · 1 hit per 32-byte sector
      </text>

      {/* Warp thread row */}
      <text x="36" y="102" fontSize="11.5" fontFamily={mono} fill={quiet}>
        warp:
      </text>
      {sThrX.map((tx, i) => (
        <g key={`st-${i}`}>
          <rect x={tx} y="84" width="46" height="26" rx="5" fill={bg} stroke={accent} strokeWidth="1.35" />
          <text x={tx + 23} y="101" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
            tx={i}
          </text>
        </g>
      ))}
      <text x="322" y="101" textAnchor="middle" fontSize="13" fontFamily={mono} fill={quiet}>
        …
      </text>
      <rect x="338" y="84" width="52" height="26" rx="5" fill={bg} stroke={edge} strokeWidth="1.15" />
      <text x="364" y="101" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
        tx=31
      </text>

      {/* Key on right of warp row */}
      <g>
        <rect x="468" y="88" width="14" height="14" fill={accent} stroke={accent} strokeWidth="1" />
        <text x="488" y="99" fontSize="11.5" fill={ink}>
          used float
        </text>
        <rect x="572" y="88" width="14" height="14" fill={shade} fillOpacity="0.4" stroke={edge} strokeWidth="1" />
        <text x="592" y="99" fontSize="11.5" fill={quiet}>
          wasted in 32 B sector
        </text>
      </g>

      {/* Fanning arrows from threads to separated sectors */}
      {sThrX.map((tx, i) => (
        <path
          key={`sa-${i}`}
          d={`M${tx + 23} 111L${sSecX(i) + sFloatW / 2} ${sMemY - 3}`}
          fill="none"
          stroke={accent}
          strokeWidth="1.35"
          markerEnd="url(#coal-arrow)"
        />
      ))}

      {/* Four separated 32-byte sectors */}
      {[0, 1, 2, 3].map((i) => {
        const sx = sSecX(i);
        return (
          <g key={`ssec-${i}`}>
            {/* Wasted cells 1..7 */}
            <rect
              x={sx + sFloatW}
              y={sMemY}
              width={sSecW - sFloatW}
              height="28"
              fill={shade}
              fillOpacity="0.38"
            />
            {/* Used cell 0 */}
            <rect x={sx} y={sMemY} width={sFloatW} height="28" fill={accent} />
            {/* Cell dividers */}
            {Array.from({ length: 7 }, (_, c) => (
              <line
                key={`sc-${i}-${c}`}
                x1={sx + (c + 1) * sFloatW}
                y1={sMemY}
                x2={sx + (c + 1) * sFloatW}
                y2={sMemY + 28}
                stroke={edge}
                strokeWidth="0.9"
              />
            ))}
            {/* Outer sector frame (alternating weight) */}
            <rect
              x={sx}
              y={sMemY}
              width={sSecW}
              height="28"
              fill="none"
              stroke={i % 2 === 0 ? accent : edge}
              strokeWidth={i % 2 === 0 ? 1.6 : 1.3}
            />
            <text x={sx} y={sMemY + 44} fontSize="11.5" fontFamily={mono} fontWeight="600" fill={ink}>
              A[{i}, k]
            </text>
            <text x={sx + sSecW} y={sMemY + 44} textAnchor="end" fontSize="11.5" fill={quiet}>
              32 B
            </text>
            {i < 3 && (
              <g>
                <text
                  x={sx + sSecW + sGap / 2}
                  y={sMemY + 18}
                  textAnchor="middle"
                  fontSize="12"
                  fontFamily={mono}
                  fill={quiet}
                >
                  …
                </text>
                {i === 0 && (
                  <text
                    x={sx + sSecW + sGap / 2}
                    y={sMemY + 44}
                    textAnchor="middle"
                    fontSize="11.5"
                    fill={quiet}
                  >
                    +N
                  </text>
                )}
              </g>
            )}
          </g>
        );
      })}
      <text x="706" y={sMemY + 18} textAnchor="middle" fontSize="13" fontFamily={mono} fill={quiet}>
        …
      </text>

      {/* Top panel badge */}
      <rect x="36" y="238" width="688" height="30" rx="6" fill={bg} stroke={edge} strokeWidth="1.15" />
      <text x="380" y="257" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={ink}>
        N = 2,048 (ncu): 4,563.4 M global load sectors  ·  N = 4,096: 202.4 GFLOP/s
      </text>

      {/* ==================== BOTTOM PANEL: COALESCED ==================== */}
      <rect x="20" y="296" width="720" height="252" rx="10" fill={surface} stroke={accent} strokeWidth="1.6" />
      <text x="36" y="319" fontSize="13" fontWeight="700" fill={ink}>
        Coalesced (col on threadIdx.x)
      </text>
      <text x="724" y="319" textAnchor="end" fontSize="11.5" fontWeight="600" fill={ink}>
        32 adjacent floats → 4 contiguous 32-byte sectors
      </text>

      {/* Warp lanes bar aligned directly over B[k, 0..31] */}
      <rect x={cStartX} y={cThrY} width={4 * cSecW} height="26" rx="4" fill={bg} stroke={edge} strokeWidth="1.15" />
      {[0, 1, 2, 3].map((i) => (
        <g key={`ct-${i}`}>
          <rect
            x={cStartX + i * cFloatW}
            y={cThrY}
            width={cFloatW}
            height="26"
            fill={bg}
            stroke={accent}
            strokeWidth="1.2"
          />
          <text
            x={cStartX + i * cFloatW + cFloatW / 2}
            y={cThrY + 17}
            textAnchor="middle"
            fontSize="11.5"
            fontFamily={mono}
            fontWeight="700"
            fill={ink}
          >
            {i}
          </text>
        </g>
      ))}
      <text x={cStartX + 4 * cFloatW + 12} y={cThrY + 17} fontSize="11.5" fontFamily={mono} fill={quiet}>
        tx = 4, 5, 6 … 30
      </text>
      <rect
        x={cStartX + 30 * cFloatW}
        y={cThrY}
        width={2 * cFloatW}
        height="26"
        fill={bg}
        stroke={accent}
        strokeWidth="1.2"
      />
      <text
        x={cStartX + 31 * cFloatW}
        y={cThrY + 17}
        textAnchor="middle"
        fontSize="11.5"
        fontFamily={mono}
        fontWeight="700"
        fill={ink}
      >
        31
      </text>

      {/* Straight down arrows into contiguous floats */}
      {[0, 1, 2, 3, 7, 8, 15, 16, 23, 24, 31].map((lane) => {
        const ax = cStartX + lane * cFloatW + cFloatW / 2;
        const primary = lane <= 3 || lane === 31;
        return (
          <path
            key={`ca-${lane}`}
            d={`M${ax} ${cThrY + 27}V${cMemY - 3}`}
            fill="none"
            stroke={primary ? accent : edge}
            strokeWidth={primary ? 1.35 : 1.05}
            markerEnd={primary ? 'url(#coal-arrow)' : 'url(#coal-arrow-quiet)'}
          />
        );
      })}

      {/* Four contiguous 32-byte sectors (32 floats packed with zero waste) */}
      {[0, 1, 2, 3].map((sec) => {
        const sx = cStartX + sec * cSecW;
        return (
          <g key={`csec-${sec}`}>
            <rect
              x={sx}
              y={cMemY}
              width={cSecW}
              height="28"
              fill={accent}
              fillOpacity={sec % 2 === 0 ? 0.2 : 0.11}
            />
            {Array.from({ length: 7 }, (_, c) => (
              <line
                key={`cc-${sec}-${c}`}
                x1={sx + (c + 1) * cFloatW}
                y1={cMemY}
                x2={sx + (c + 1) * cFloatW}
                y2={cMemY + 28}
                stroke={grid}
                strokeWidth="0.9"
              />
            ))}
            <rect
              x={sx}
              y={cMemY}
              width={cSecW}
              height="28"
              fill="none"
              stroke={sec % 2 === 0 ? accent : edge}
              strokeWidth={sec % 2 === 0 ? 1.8 : 1.35}
            />
            <text x={sx + cSecW / 2} y={cMemY + 44} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
              32 B ({sec * 8}..{sec * 8 + 7})
            </text>
          </g>
        );
      })}
      {/* Bracket for one 128-byte cache line */}
      <path
        d={`M${cStartX} ${cMemY + 50}V${cMemY + 57}H${cStartX + 4 * cSecW}V${cMemY + 50}`}
        fill="none"
        stroke={accent}
        strokeWidth="1.25"
      />
      <text
        x={cStartX + 2 * cSecW}
        y={cMemY + 73}
        textAnchor="middle"
        fontSize="11.5"
        fontWeight="600"
        fill={ink}
      >
        B[k, 0..31]: four 32-byte sectors = one 128-byte cache line (100 % used)
      </text>

      {/* Side note: A[row, k] broadcast */}
      <rect x="562" y="342" width="162" height="106" rx="7" fill={bg} stroke={edge} strokeWidth="1.15" strokeDasharray="3 3" />
      <text x="574" y="363" fontSize="12" fontWeight="600" fill={ink}>
        And A[row, k]?
      </text>
      <text x="574" y="384" fontSize="11.5" fill={quiet}>
        same address for all
      </text>
      <text x="574" y="401" fontSize="11.5" fill={quiet}>
        32 lanes in the warp
      </text>
      <text x="574" y="422" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        → broadcast (1 read)
      </text>

      {/* Bottom panel badge */}
      <rect x="36" y="502" width="688" height="30" rx="6" fill={bg} stroke={accent} strokeWidth="1.45" />
      <text x="380" y="521" textAnchor="middle" fontSize="11.5" fontFamily={mono} fontWeight="700" fill={ink}>
        N = 2,048 (ncu): 1,073.7 M sectors (4.25× fewer) · N = 4,096: 823.3 GFLOP/s (4.07× faster)
      </text>
    </svg>
  );
}
