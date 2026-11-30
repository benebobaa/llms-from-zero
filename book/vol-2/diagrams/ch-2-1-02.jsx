export default function Ch2102TextToIds() {
  const edge = 'var(--cds-chart-axis)';
  const accent = 'var(--cds-chart-categorical-1)';
  const ink = 'var(--cds-text-primary)';
  const quiet = 'var(--cds-text-secondary)';
  const bg = 'var(--cds-bg-primary)';
  const surface = 'var(--cds-bg-secondary)';
  const border = 'var(--cds-border)';
  const toneA = 'var(--cds-chart-reference-tint)';
  const toneB = 'var(--cds-chart-categorical-8)';
  const mono = 'ui-monospace, Menlo, Consolas, monospace';

  // " a little girl": 14 characters, one byte each. Tokens: " a" (bytes 1-2), " little" (3-9), " girl" (10-14).
  const chars = ['␣', 'a', '␣', 'l', 'i', 't', 't', 'l', 'e', '␣', 'g', 'i', 'r', 'l'];
  const bytes = [32, 97, 32, 108, 105, 116, 116, 108, 101, 32, 103, 105, 114, 108];
  const tokens = [
    { from: 0, to: 1, text: '" a"', id: 258 },
    { from: 2, to: 8, text: '" little"', id: 387 },
    { from: 9, to: 13, text: '" girl"', id: 462 },
  ];
  const toneOf = (i) => (tokens.findIndex((t) => i >= t.from && i <= t.to) % 2 === 0 ? toneA : toneB);

  const x0 = 124;
  const cw = 42;
  const cx = (i) => x0 + i * cw;

  const rows = { chars: 52, bytes: 104, brackets: 152, tokens: 166, ids: 214 };

  return (
    <svg
      viewBox="0 0 760 392"
      role="img"
      aria-label="The string space-a-space-little-space-girl: 14 characters, 14 UTF-8 bytes (32 97 32 108 105 116 116 108 101 32 103 105 114 108), cut by the lab tokenizer into three tokens, space-a (ID 258), space-little (ID 387) and space-girl (ID 462). Below, the character é is 2 bytes, 195 and 169, which stay as two raw-byte tokens: 1 character, 2 bytes, 2 tokens"
      fontSize="13"
    >
      <defs>
        <marker
          id="t2i-arrow"
          viewBox="0 0 10 10"
          refX="8.5"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M0 0L10 5L0 10z" fill={edge} />
        </marker>
        <pattern id="t2i-hatch" patternUnits="userSpaceOnUse" width="6" height="6" patternTransform="rotate(45)">
          <rect width="6" height="6" fill={bg} />
          <line x1="0" y1="0" x2="0" y2="6" stroke={toneB} strokeWidth="3" />
        </pattern>
      </defs>

      <text x="20" y="30" fontSize="15" fontWeight="600" fill={ink}>
        Text, bytes, tokens, IDs: &quot; a little girl&quot; (it starts with a space)
      </text>

      {/* Row labels */}
      <g fontSize="12.5" fontWeight="600" fill={ink}>
        <text x="20" y={rows.chars + 21}>text</text>
        <text x="20" y={rows.bytes + 20}>UTF-8 bytes</text>
        <text x="20" y={rows.tokens + 17}>tokens</text>
        <text x="20" y={rows.ids + 20}>IDs</text>
      </g>
      <text x="20" y={rows.tokens + 33} fontSize="11.5" fill={quiet}>
        500 merges
      </text>

      {/* Row 1: characters */}
      {chars.map((ch, i) => (
        <g key={`c${i}`}>
          <rect x={cx(i) + 1} y={rows.chars} width={cw - 2} height="32" rx="4" fill={toneOf(i)} stroke={edge} strokeWidth="1.1" />
          <text x={cx(i) + cw / 2} y={rows.chars + 22} textAnchor="middle" fontSize="15" fontFamily={mono} fill={ink}>
            {ch}
          </text>
        </g>
      ))}

      {/* Row 2: bytes (decimal) */}
      {bytes.map((b, i) => (
        <g key={`b${i}`}>
          <line x1={cx(i) + cw / 2} y1={rows.chars + 34} x2={cx(i) + cw / 2} y2={rows.bytes - 2} stroke={border} strokeWidth="1.2" />
          <rect x={cx(i) + 1} y={rows.bytes} width={cw - 2} height="30" rx="4" fill={toneOf(i)} stroke={edge} strokeWidth="1.1" />
          <text x={cx(i) + cw / 2} y={rows.bytes + 20} textAnchor="middle" fontSize="13" fontFamily={mono} fill={ink}>
            {b}
          </text>
        </g>
      ))}

      {/* Row 3: brackets and tokens; row 4: IDs */}
      {tokens.map((t) => {
        const xa = cx(t.from) + 3;
        const xb = cx(t.to + 1) - 3;
        const xm = (xa + xb) / 2;
        const w = Math.min(xb - xa, 118);
        return (
          <g key={t.id}>
            <path
              d={`M${xa} ${rows.brackets - 8}V${rows.brackets}H${xb}V${rows.brackets - 8}`}
              fill="none"
              stroke={edge}
              strokeWidth="1.4"
            />
            <path d={`M${xm} ${rows.brackets}V${rows.tokens - 1}`} stroke={edge} strokeWidth="1.2" fill="none" />
            <rect x={xm - w / 2} y={rows.tokens} width={w} height="32" rx="6" fill={bg} stroke={accent} strokeWidth="1.6" />
            <text x={xm} y={rows.tokens + 21} textAnchor="middle" fontSize="14" fontFamily={mono} fill={ink}>
              {t.text}
            </text>
            <path d={`M${xm} ${rows.tokens + 33}V${rows.ids - 2}`} stroke={edge} strokeWidth="1.2" fill="none" markerEnd="url(#t2i-arrow)" />
            <rect x={xm - 28} y={rows.ids} width="56" height="30" rx="6" fill={accent} fillOpacity="0.09" stroke={accent} strokeWidth="1.6" />
            <text x={xm} y={rows.ids + 20} textAnchor="middle" fontSize="14" fontFamily={mono} fontWeight="700" fill={ink}>
              {t.id}
            </text>
          </g>
        );
      })}

      {/* Second block: a character that is more than one byte */}
      <line x1="20" y1="268" x2="740" y2="268" stroke={border} strokeWidth="1" />
      <text x="20" y="292" fontSize="13" fontWeight="600" fill={ink}>
        A character that needs more than one byte
      </text>

      <g>
        {/* é */}
        <rect x="124" y="312" width="48" height="36" rx="4" fill={toneA} stroke={edge} strokeWidth="1.1" />
        <text x="148" y="337" textAnchor="middle" fontSize="17" fontFamily={mono} fill={ink}>
          é
        </text>
        <text x="148" y="364" textAnchor="middle" fontSize="11.5" fill={quiet}>
          1 character
        </text>

        <path d="M176 330H206" fill="none" stroke={edge} strokeWidth="1.4" markerEnd="url(#t2i-arrow)" />
        <text x="191" y="322" textAnchor="middle" fontSize="11.5" fill={quiet}>
          UTF-8
        </text>

        {/* bytes 195 169 (hex c3 a9) */}
        {[
          { x: 212, dec: 195, h: 'c3' },
          { x: 268, dec: 169, h: 'a9' },
        ].map((b) => (
          <g key={b.dec}>
            <rect x={b.x} y="312" width="52" height="36" rx="4" fill={toneB} stroke={edge} strokeWidth="1.1" />
            <text x={b.x + 26} y="335" textAnchor="middle" fontSize="13.5" fontFamily={mono} fill={ink}>
              {b.dec}
            </text>
            <text x={b.x + 26} y="364" textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
              hex {b.h}
            </text>
          </g>
        ))}

        <path d="M328 330H368" fill="none" stroke={edge} strokeWidth="1.4" markerEnd="url(#t2i-arrow)" />
        <text x="348" y="322" textAnchor="middle" fontSize="11.5" fill={quiet}>
          no merge
        </text>

        {/* two raw-byte tokens, hatched like the explorer's partial-character tokens */}
        {[
          { x: 376, h: 'c3', id: 195 },
          { x: 440, h: 'a9', id: 169 },
        ].map((t) => (
          <g key={t.id}>
            <rect x={t.x} y="312" width="56" height="36" rx="6" fill="url(#t2i-hatch)" stroke={accent} strokeWidth="1.6" />
            <text x={t.x + 28} y="335" textAnchor="middle" fontSize="14" fontFamily={mono} fontWeight="600" fill={ink}>
              {t.h}
            </text>
            <text x={t.x + 28} y="364" textAnchor="middle" fontSize="12.5" fontFamily={mono} fontWeight="700" fill={ink}>
              {t.id}
            </text>
          </g>
        ))}
        <text x="468" y="302" textAnchor="middle" fontSize="11.5" fill={quiet}>
          two tokens: raw bytes, joined only when decoded
        </text>
      </g>

      <text x="530" y="330" fontSize="13" fontWeight="600" fill={ink}>
        1 character = 2 bytes
      </text>
      <text x="530" y="348" fontSize="13" fontWeight="600" fill={ink}>
        = 2 tokens in this tokenizer
      </text>

      <text x="20" y="384" fontSize="12.5" fill={quiet}>
        decode = look up each token&apos;s bytes, join them, read as UTF-8
      </text>
    </svg>
  );
}
