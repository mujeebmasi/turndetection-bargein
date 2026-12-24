// One call: what happened, the settings to change, and what would have happened instead.
import { useEffect, useState } from "react";
import {
  api, messageOf, type Call, type Pauses, type PhoneLine, type Settings, type CallTimeline,
} from "../api";
import { player } from "../parts/player";
import { useWidth } from "../parts/width";
import { Controls } from "./controls";
import { Numbers } from "./numbers";
import { OwnCall } from "./own-call";
import { Legend, Timeline } from "./timeline";
import { Turns } from "./turns";

const NO_CHANGE: PhoneLine = { think_ms: null, delay_ms: 0, loss: 0, echo: 0 };
const NAMES = 104; // the play button, and the words "Caller" and "Agent"
const LEAST_SCALE = 0.011; // pixels per millisecond: longer calls scroll

interface Props {
  id: string;
  settings: Settings;
  onSettings: (settings: Settings) => void;
  onChanged: () => void; // the list of calls is out of date
}

export function CallPage({ id, settings, onSettings, onChanged }: Props) {
  const [call, setCall] = useState<Call | null>(null);
  const [pauses, setPauses] = useState<Pauses | null>(null);
  const [after, setAfter] = useState<CallTimeline | null>(null);
  const [line, setLine] = useState(NO_CHANGE);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const [focus, setFocus] = useState<number | null>(null);
  const [version, setVersion] = useState(0); // goes up when the call itself was changed
  const [page, width] = useWidth<HTMLElement>(960);

  // Another call was opened: get it, and its pauses.
  useEffect(() => {
    const stop = new AbortController();
    const failed = (error: unknown) => {
      if (!stop.signal.aborted) setProblem(messageOf(error));
    };
    setCall(null);
    setPauses(null);
    setAfter(null);
    setProblem("");
    setLine(NO_CHANGE);
    player.stop();
    api.call(id, stop.signal).then(setCall, failed);
    api.pauses(id, stop.signal).then(setPauses, failed);
    return () => stop.abort();
  }, [id, version]);

  // A setting was changed: make the call again, once the slider has been still for a moment.
  useEffect(() => {
    const stop = new AbortController();
    setBusy(true);
    const wait = setTimeout(() => {
      api.replay(id, settings, line, stop.signal).then(
        (found) => {
          setAfter(found);
          setBusy(false);
          setProblem("");
        },
        (error) => {
          if (stop.signal.aborted) return;
          setProblem(messageOf(error));
          setBusy(false);
        },
      );
    }, 180);
    return () => {
      clearTimeout(wait);
      stop.abort();
    };
  }, [id, settings, line, version]);

  const longest = Math.max(call?.before.length_ms ?? 0, after?.length_ms ?? 0, 1);
  const scale = Math.max(LEAST_SCALE, (width - NAMES - 1) / longest);
  const spots = pauses?.pauses ?? [];

  return (
    <main ref={page}>
      {problem && <p className="problem" role="alert">{problem}</p>}
      {!call && !problem && <p className="quiet">Getting the call…</p>}
      {call && (
        <>
          <header className="page-head">
            <h1>{call.name}</h1>
            <p>{call.about || aboutOwn(call)}</p>
            {call.source !== "written" && (
              <OwnCall call={call} onChanged={onChanged} onSwapped={() => setVersion(version + 1)} />
            )}
          </header>

          <section>
            <h2>{beforeTitle(call)}</h2>
            <Numbers score={call.before.score} />
            <Timeline
              data={call.before} name="before" pauses={spots} scale={scale} focus={focus}
            />
          </section>

          <Controls
            call={call} pauses={pauses} settings={settings} line={line}
            after={busy ? null : after} onSettings={onSettings} onLine={setLine}
          />

          <section aria-live="polite" aria-busy={busy}>
            <h2>With your settings</h2>
            {after ? (
              <>
                <Numbers score={after.score} before={call.before.score} busy={busy} />
                <Timeline
                  data={after} name="with your settings" pauses={spots} scale={scale} focus={focus}
                  busy={busy}
                />
              </>
            ) : (
              <p className="quiet">Making the call again…</p>
            )}
            <Legend />
          </section>

          {after && (
            <Turns call={call} before={call.before} after={after} busy={busy} onFocus={setFocus} />
          )}
        </>
      )}
    </main>
  );
}

const beforeTitle = (call: Call) =>
  ({
    written: "With a common setup, a 500 ms timer",
    recording: "What happened",
    live: "What happened",
  })[call.source];

const aboutOwn = (call: Call) =>
  call.source === "live"
    ? "A call to the app's own agent. Its log is kept, so replaying it is exact."
    : "A recording. The caller's side is their real voice; when the agent speaks is worked out again.";
