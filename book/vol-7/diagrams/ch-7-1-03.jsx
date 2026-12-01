// Ch 7.1, part 2: the stream in time. Everything comes from ch-7-1-03.props.json (data/make-props.py, from
// data/lab-7-1-serve/sse-events.csv; RTX 3060, vLLM 0.34.0). The CSV keeps the first and the last events only, so the
// events in between are written as text, not drawn at invented times.
import { C, mono, ArrowDefs, halo } from './kit.jsx';

export default function Ch7103Stream({
  completions = [],
  chat = [],
  nEvents,
  ttftMs,
  firstGaps = [],
  meanGapMs,
  lastMs,
  chatEvents,
  chatUsage,
}) {
  const { edge, grid, accent, cat3, ink, quiet, bg, surface, border, tint } = C;
  const x0 = 40;
  const x1 = 730;
  const tMax = 190;
  const X = (t) => x0 + (t / tMax) * (x1 - x0);

  const ev = completions.filter((e) => !e.done);
  const done = completions.find((e) => e.done);
  const first = ev[0];
  const second = ev[1];
  const third = ev[2];
  const nearEnd = ev[3];
  const last = ev[ev.length - 1];
  const hidden = nEvents - ev.length;
  const nearEndIdx = nearEnd.lineNo / 2 + 1; // each event takes 2 lines (data + blank)

  const axisY = 168;
  const ticks = [];
  for (let t = 0; t <= 180; t += 20) ticks.push(t);

  const q = (s) => `"${s}"`;
  const rows = [
    { label: `${first.t.toFixed(1)} ms`, tag: 'first event', lines: [`data: {…"text":${q(first.text)},…}`] },
    { label: `${nearEnd.t.toFixed(1)} ms`, tag: `event ${nearEndIdx} of ${nEvents}`, lines: [`data: {…"text":${q(nearEnd.text)},…}`] },
    { label: `${last.t.toFixed(1)} ms`, tag: 'last event', lines: [`data: {…"text":${q(last.text)},`, `"finish_reason":"${last.finish}",…}`] },
    { label: `${done.t.toFixed(1)} ms`, tag: 'end of stream', lines: ['data: [DONE]'] },
  ];
  let ry = 232;
  const rowEls = rows.map((r) => {
    const h = 14 + r.lines.length * 15;
    const y = ry;
    ry += h + 22;
    return { ...r, y, h };
  });
  const rowsEnd = ry;

  // chat strip
  const cy = rowsEnd + 84;
  const chatFirst = chat[0];
  const chatText1 = chat[1];
  const chatStop = chat.find((e) => e.finish === 'stop');
  const chatUsageEv = chat.find((e) => e.usage);
  const chatDone = chat.find((e) => e.done);
  const H = cy + 56;

  return (
    <svg
      viewBox={`0 0 760 ${H}`}
      role="img"
      aria-label={`The stream in time, from the lab's /v1/completions request. The request leaves the client at 0 ms (POST, stream: true). The first of ${nEvents} events arrives at ${first.t} ms, so the TTFT is ${ttftMs} ms; the next events arrive at ${second.t} and ${third.t} ms, so the first two inter-token latencies are ${firstGaps[0]} and ${firstGaps[1]} ms; the mean gap over the ${nEvents - 1} gaps is (${last.t} - ${ttftMs}) / ${nEvents - 1} = ${meanGapMs} ms. The last event, at ${last.t} ms, carries finish_reason ${last.finish}; data: [DONE] follows at ${done.t} ms. Each event is a line starting with data: followed by a blank line. Below, the chat stream has ${chatEvents} events: the first carries delta role assistant with empty content at ${chatFirst.t} ms, the text events follow, and the last before [DONE] has empty choices and the usage record, prompt ${chatUsage.prompt}, completion ${chatUsage.completion}, total ${chatUsage.total}.`}
      fontSize="13"
    >
      <ArrowDefs />
      <text x="20" y="24" fontSize="15" fontWeight="600" fill={ink}>
        The stream in time
      </text>
      <text x="20" y="42" fontSize="11.5" fill={quiet}>
        {`measured: the completion stream of Lab 7.1 (/v1/completions, ${nEvents} events), times since the request was sent`}
      </text>

      {/* request */}
      <path d={`M${x0} 62 V${axisY - 4}`} stroke={ink} strokeWidth="1.8" fill="none" markerEnd="url(#arrow-dark)" />
      <text x={x0 + 8} y="72" fontSize="12" fontWeight="600" fill={ink}>
        POST, stream: true
      </text>

      {/* TTFT bracket */}
      <path d={`M${x0} 118 H${X(first.t)}`} stroke={accent} strokeWidth="1.6" fill="none" />
      <path d={`M${x0} 113 V123 M${X(first.t)} 113 V123`} stroke={accent} strokeWidth="1.6" fill="none" />
      <text x={x0 + 6} y="108" fontSize="12.5" fontWeight="700" fill={ink}>
        {`TTFT ${ttftMs.toFixed(1)} ms`}
      </text>

      {/* ITL brackets */}
      {[
        [first, second, firstGaps[0], 'ITL '],
        [second, third, firstGaps[1], ''],
      ].map(([a, b, v, pre], i) => (
        <g key={i}>
          <path d={`M${X(a.t)} ${140} H${X(b.t)} M${X(a.t)} 135 V145 M${X(b.t)} 135 V145`} stroke={ink} strokeWidth="1.2" fill="none" />
        </g>
      ))}
      <text x={X(first.t) + 4} y="130" fontSize="12" fontWeight="600" fill={ink}>
        {`ITL ${firstGaps[0]} ms`}
      </text>
      <text x={X(third.t) + 6} y="144" fontSize="12" fontWeight="600" fill={ink}>
        {`${firstGaps[1]} ms`}
      </text>

      {/* axis */}
      <line x1={x0} y1={axisY} x2={x1} y2={axisY} stroke={edge} strokeWidth="1.3" />
      {ticks.map((t) => (
        <g key={t}>
          <line x1={X(t)} y1={axisY} x2={X(t)} y2={axisY + 5} stroke={edge} strokeWidth="1" />
          <text x={X(t)} y={axisY + 19} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {t}
          </text>
        </g>
      ))}
      <text x={x1} y={axisY + 36} textAnchor="end" fontSize="12" fontWeight="600" fill={ink}>
        ms since the request was sent
      </text>

      {/* event ticks */}
      {[first, second, third, nearEnd, last].map((e) => (
        <g key={e.t}>
          <line x1={X(e.t)} y1={axisY} x2={X(e.t)} y2={axisY - 22} stroke={accent} strokeWidth="1.8" />
          <circle cx={X(e.t)} cy={axisY - 22} r="3.6" fill={accent} />
        </g>
      ))}
      {/* the end of the stream */}
      <path d={`M${X(done.t) + 7} ${axisY - 36} l5 5 l-5 5 l-5 -5 z`} fill={bg} stroke={ink} strokeWidth="1.4" />

      {/* the events not drawn */}
      <text x={(X(third.t) + X(nearEnd.t)) / 2 + 14} y={axisY - 12} textAnchor="middle" fontSize="12" fill={quiet}>
        {`… ${hidden} more events, a gap of about ${meanGapMs} ms each …`}
      </text>
      <text x={(X(third.t) + X(nearEnd.t)) / 2 + 14} y={axisY - 52} textAnchor="middle" fontSize="12.5" fontWeight="600" fill={ink}>
        {`${nEvents} events, mean gap (${last.t.toFixed(1)} − ${ttftMs.toFixed(1)}) / ${nEvents - 1} = ${meanGapMs} ms`}
      </text>
      <text x={x1} y={axisY - 88} textAnchor="end" fontSize="12" fontWeight="600" fill={ink}>
        {`last event ${last.t.toFixed(1)} ms: finish_reason ${last.finish}`}
      </text>
      <text x={x1} y={axisY - 72} textAnchor="end" fontSize="12" fill={ink}>
        {`data: [DONE] ${done.t.toFixed(1)} ms`}
      </text>
      <path d={`M${X(last.t)} ${axisY - 66} V${axisY - 30}`} stroke={edge} strokeWidth="1" fill="none" />

      {/* raw lines */}
      <text x="20" y="218" fontSize="12.5" fontWeight="700" fill={ink}>
        what each event looks like on the wire (shortened)
      </text>
      {rowEls.map((r) => (
        <g key={r.label}>
          <text x="20" y={r.y + 13} fontSize="12" fontWeight="600" fill={ink}>
            {r.label}
          </text>
          <text x="20" y={r.y + 27} fontSize="11.5" fill={quiet}>
            {r.tag}
          </text>
          <rect x="110" y={r.y} width="330" height={r.h} rx="4" fill={surface} stroke={edge} strokeWidth="1.1" />
          {r.lines.map((t, k) => (
            <text key={k} x="120" y={r.y + 19 + k * 15} fontSize="11.5" fontFamily={mono} fill={ink}>
              {t}
            </text>
          ))}
          <rect x="110" y={r.y + r.h + 3} width="330" height="10" rx="2" fill="none" stroke={border} strokeWidth="1" strokeDasharray="3 3" />
        </g>
      ))}
      <text x="454" y={rowEls[0].y + 12} fontSize="11.5" fill={quiet}>
        dashed gap = the blank line that ends each event
      </text>
      <rect x="454" y={rowEls[0].y + 28} width="286" height={148} rx="8" fill={bg} stroke={edge} strokeWidth="1.2" />
      {[
        ['TTFT', 'time to the first event'],
        ['ITL', 'gap between two events'],
        ['TPOT', 'mean ITL of one request'],
        ['finish_reason', 'null until the last event'],
        ['lines', `${2 * (nEvents + 1)} = ${nEvents} events + [DONE]`],
      ].map(([k, v], i) => (
        <g key={k}>
          <text x="466" y={rowEls[0].y + 52 + i * 21} fontSize="11.5" fontWeight="700" fontFamily={mono} fill={ink}>
            {k}
          </text>
          <text x="566" y={rowEls[0].y + 52 + i * 21} fontSize="11.5" fill={quiet}>
            {v}
          </text>
        </g>
      ))}
      <text x="466" y={rowEls[0].y + 52 + 4 * 21 + 16} fontSize="11.5" fill={quiet}>
        each one followed by a blank line
      </text>

      {/* chat strip */}
      <text x="20" y={cy - 72} fontSize="12.5" fontWeight="700" fill={ink}>
        {`the chat stream (/v1/chat/completions, ${chatEvents} events)`}
      </text>
      <line x1={x0} y1={cy} x2={x1} y2={cy} stroke={edge} strokeWidth="1.2" />
      {ticks.map((t) => (
        <g key={t}>
          <line x1={X(t)} y1={cy} x2={X(t)} y2={cy + 4} stroke={edge} strokeWidth="1" />
          <text x={X(t)} y={cy + 18} textAnchor="middle" fontSize="11.5" fontFamily={mono} fill={quiet}>
            {t}
          </text>
        </g>
      ))}
      {[chatFirst, chatText1, chat[2], chatStop, chatUsageEv].map((e, i) => (
        <g key={i}>
          <line x1={X(e.t)} y1={cy} x2={X(e.t)} y2={cy - 18} stroke={cat3} strokeWidth="1.8" />
          {i === 0 ? (
            <circle cx={X(e.t)} cy={cy - 18} r="3.6" fill={bg} stroke={ink} strokeWidth="1.4" />
          ) : i === 4 ? (
            <rect x={X(e.t) - 3.4} y={cy - 21.4} width="6.8" height="6.8" fill={bg} stroke={ink} strokeWidth="1.4" />
          ) : (
            <circle cx={X(e.t)} cy={cy - 18} r="3.6" fill={cat3} />
          )}
        </g>
      ))}
      <text x={X(chatFirst.t) - 6} y={cy - 28} fontSize="11.5" fill={ink}>
        {`${chatFirst.t} ms: delta: role assistant, content empty`}
      </text>
      <text x={X(chatText1.t) + 4} y={cy - 46} fontSize="11.5" fill={quiet}>
        {`${chatText1.t.toFixed(1)} ms: the text events (${q(chatText1.content)}, ${q(chat[2].content)}, …)`}
      </text>
      <text x={X(chatStop.t) - 10} y={cy - 12} textAnchor="end" fontSize="11.5" fill={ink} {...halo}>
        {`finish_reason: ${chatStop.finish}`}
      </text>
      <path d={`M${X(chatUsageEv.t)} ${cy - 24} V${cy - 42}`} stroke={edge} strokeWidth="1" fill="none" />
      <text x={x1} y={cy - 46} textAnchor="end" fontSize="11.5" fill={ink} {...halo}>
        {`${chatUsageEv.t.toFixed(1)} ms: choices: [], usage: prompt ${chatUsage.prompt}, completion ${chatUsage.completion}, total ${chatUsage.total}`}
      </text>
      <text x={x1} y={cy + 38} textAnchor="end" fontSize="11.5" fill={quiet}>
        {`then data: [DONE] at ${chatDone.t.toFixed(1)} ms; events between the first and the last are not in the CSV`}
      </text>
    </svg>
  );
}
