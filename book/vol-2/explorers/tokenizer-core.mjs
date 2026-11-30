// The lab's byte-level BPE tokenizer in JavaScript (same algorithm as notebooks/src/lab-2-1-tokens.py).
// Pure functions, no network, no randomness: server render and browser render give identical output.
//
//   encode(text):  split on the special string, cut each remainder into pieces with the pre-splitting
//                  regex, UTF-8 bytes per piece, then repeatedly merge the adjacent pair with the
//                  lowest rank (rank = index in `merges`; merge i creates token 256 + i).
//   decode(ids):   join the bytes of every token, read the result as UTF-8.

const hexToBytes = (hex) => {
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i += 1) out[i] = parseInt(hex.slice(2 * i, 2 * i + 2), 16);
  return out;
};

export function makeTokenizer({ pattern_js, pattern_js_flags, merges, vocab_hex, special }) {
  const enc = new TextEncoder();
  const dec = new TextDecoder('utf-8');
  const strictDec = new TextDecoder('utf-8', { fatal: true });
  const pattern = new RegExp(pattern_js, pattern_js_flags);

  const rankOf = new Map(); // a * 1024 + b -> rank (every ID is below 1024)
  merges.forEach(([a, b], i) => rankOf.set(a * 1024 + b, i));

  const specialEntries = Object.entries(special); // [["<|endoftext|>", 756]]
  const specialById = new Map(specialEntries.map(([s, id]) => [id, s]));
  const vocab = vocab_hex.map(hexToBytes); // token id -> bytes, for 0 .. 755
  for (const [s, id] of specialEntries) vocab[id] = enc.encode(s);

  function encodePiece(bytes) {
    let ids = Array.from(bytes);
    while (ids.length > 1) {
      let best = Infinity;
      for (let i = 0; i < ids.length - 1; i += 1) {
        const r = rankOf.get(ids[i] * 1024 + ids[i + 1]);
        if (r !== undefined && r < best) best = r;
      }
      if (best === Infinity) break;
      const [a, b] = merges[best];
      const next = [];
      for (let i = 0; i < ids.length; ) {
        if (i < ids.length - 1 && ids[i] === a && ids[i + 1] === b) {
          next.push(256 + best);
          i += 2;
        } else {
          next.push(ids[i]);
          i += 1;
        }
      }
      ids = next;
    }
    return ids;
  }

  function encodeOrdinary(text) {
    const ids = [];
    for (const m of text.matchAll(pattern)) ids.push(...encodePiece(enc.encode(m[0])));
    return ids;
  }

  function encode(text) {
    // split on each special string; the special string itself becomes its one ID
    let parts = [text];
    for (const [s, id] of specialEntries) {
      const next = [];
      for (const part of parts) {
        if (typeof part !== 'string') {
          next.push(part);
          continue;
        }
        const pieces = part.split(s);
        pieces.forEach((p, i) => {
          if (i > 0) next.push(id);
          if (p) next.push(p);
        });
      }
      parts = next;
    }
    const ids = [];
    for (const part of parts) {
      if (typeof part === 'number') ids.push(part);
      else ids.push(...encodeOrdinary(part));
    }
    return ids;
  }

  function decodeBytes(ids) {
    const chunks = ids.map((id) => vocab[id]);
    const total = chunks.reduce((n, c) => n + c.length, 0);
    const out = new Uint8Array(total);
    let at = 0;
    for (const c of chunks) {
      out.set(c, at);
      at += c.length;
    }
    return out;
  }

  const decode = (ids) => dec.decode(decodeBytes(ids));

  // Text of one token if its bytes are valid UTF-8 on their own, otherwise null (a partial character).
  const tokenText = (id) => {
    try {
      return strictDec.decode(vocab[id]);
    } catch {
      return null;
    }
  };

  return {
    encode,
    decode,
    vocab,
    merges,
    tokenText,
    isSpecial: (id) => specialById.has(id),
    nEntries: 256 + merges.length + specialEntries.length,
  };
}

// Self-test: does the encoder reproduce the IDs the Python tokenizer produced?
export function runGolden(tok, golden) {
  const results = golden.map((g) => {
    const ids = tok.encode(g.text);
    return { text: g.text, ok: ids.length === g.ids.length && ids.every((v, i) => v === g.ids[i]) };
  });
  return { pass: results.filter((r) => r.ok).length, total: results.length, results };
}
