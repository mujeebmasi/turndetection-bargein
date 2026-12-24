// Turn by turn: each thing the caller said, and what the agent did, before and after.
import { useMemo } from "react";
import type { Call, CallTimeline, Line } from "../api";
import { player, usePlaying } from "../parts/player";
import { seconds, times } from "../parts/words";
import { around } from "./timeline";

interface TurnsProps {
  call: Call;
  before: CallTimeline;
  after: CallTimeline;
  busy: boolean;
  onFocus: (line: number | null) => void;
}

export function Turns({ call, before, after, busy, onFocus }: TurnsProps) {
  const rows = useMemo(
    () => call.lines.map((line, index) => ({ line, index })).filter(({ index }) =>
      [before, after].some((data) => data.caller.some((block) => block.line === index)),
    ),
    [call, before, after],
  );
  return (
    <section>
      <h2>Turn by turn</h2>
      <div className="turns" role="table" aria-label="What happened to each thing the caller said">
        <div className="turn turn-head" role="row">
          <span role="columnheader">The caller says</span>
          <span role="columnheader">Before</span>
          <span role="columnheader">With your settings</span>
        </div>
        {rows.map(({ line, index }) => (
          <div
            key={index} className="turn" role="row"
            onPointerEnter={() => onFocus(index)} onPointerLeave={() => onFocus(null)}
          >
            <p role="cell" className={line.kind === "turn" ? "said" : `said ${line.kind}`}>
              <Words line={line} />
            </p>
            <Outcome data={before} line={line} index={index} />
            <Outcome data={after} line={line} index={index} busy={busy} />
          </div>
        ))}
      </div>
    </section>
  );
}

/** What the caller said, with their pauses marked. */
function Words({ line }: { line: Line }) {
  const nothing = line.parts.every((part) => !part.text);
  if (line.kind === "noise") return <span className="quiet">{nothing ? "A noise" : `A ${line.parts[0]!.text}`}</span>;
  if (nothing) return <span className="quiet">{line.kind === "backchannel" ? "A murmur" : "Something said"}</span>;
  return (
    <>
      {line.parts.map((part, index) => (
        <span key={index}>
          {part.text}
          {part.pause_ms > 0 && <mark> {seconds(part.pause_ms)} </mark>}
        </span>
      ))}
    </>
  );
}

/** What the agent did about one line, with a button to hear it. */
function Outcome({ data, line, index, busy }: { data: CallTimeline; line: Line; index: number; busy?: boolean }) {
  const playing = usePlaying(data.sound);
  const [from, until] = around(data, index);
  const { text, wrong, agent } = outcome(data, line, index);
  if (!until) return <p role="cell" className="outcome quiet">{text}</p>;
  return (
    <div role="cell" className={`outcome${wrong ? " is-wrong" : ""}${busy ? " is-busy" : ""}`}>
      <button
        className="hear" aria-label={`Hear it: ${text}`}
        onClick={() => (playing ? player.stop() : void player.play(data.sound, from, until))}
      >
        <svg viewBox="0 0 20 20" aria-hidden="true"><path d="M6 4v12l10-6z" /></svg>
      </button>
      <p>
        <strong>{text}</strong>
        {agent && <span>{agent}</span>}
      </p>
    </div>
  );
}

/** The same in words, going by the marks on the timeline. */
function outcome(data: CallTimeline, line: Line, index: number): { text: string; wrong: boolean; agent?: string } {
  const own = data.caller.find((block) => block.line === index);
  if (!own) return { text: "The call never got this far", wrong: false };
  const next = data.caller.find((b) => b.start_ms > own.start_ms && b.line !== index);
  const until = next?.start_ms ?? data.length_ms;
  const marks = data.marks.filter((mark) => mark.at_ms >= own.start_ms && mark.at_ms < until);
  const of = (kind: string) => marks.filter((mark) => mark.kind === kind);
  const reply = data.agent.find((b) => b.kind !== "cut-in" && b.start_ms >= own.start_ms && b.start_ms < until + 1);
  const agent = reply?.text;
  if (line.kind === "backchannel" || line.kind === "noise") {
    if (of("false-stop").length) return { text: "The agent gives up", wrong: true };
    if (of("paused").length) return { text: "It hesitates, then carries on", wrong: false };
    return { text: "The agent carries on", wrong: false };
  }
  if (of("ignored").length) return { text: "The agent talks over them", wrong: true, agent };
  if (of("asked-again").length) return { text: "Nobody answers, so they ask again", wrong: true, agent };
  const cuts = of("cut-off").length;
  if (cuts) return { text: `The agent cuts in${cuts > 1 ? ` ${times(cuts)}` : ""}`, wrong: true, agent };
  const answered = of("answered")[0];
  if (answered) return { text: `Answered after ${seconds(answered.ms)}`, wrong: false, agent };
  return { text: "The call ends here", wrong: false, agent };
}
