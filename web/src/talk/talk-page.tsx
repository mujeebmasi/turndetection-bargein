// Talking to the agent yourself, from this browser or over a phone.
import { useEffect, useRef, useState } from "react";
import { api, type Ready, type Settings } from "../api";
import { CopyButton } from "../parts/copy-button";
import { player } from "../parts/player";
import { describe } from "../parts/words";
import { openBrowserLine, whyNot, type BrowserLine } from "./browser-line";
import { addTo, nowDoing, type Said } from "./conversation";

type State = "idle" | "starting" | "loading" | "on" | "over";

interface Props {
  settings: Settings;
  onCalled: () => void;
}

export function TalkPage({ settings, onCalled }: Props) {
  const [ready, setReady] = useState<Ready | null>(null);
  const [state, setState] = useState<State>("idle");
  const [doing, setDoing] = useState("");
  const [said, setSaid] = useState<Said[]>([]);
  const [problem, setProblem] = useState("");
  const [saved, setSaved] = useState<string | null>(null);
  const line = useRef<BrowserLine | null>(null);

  useEffect(() => {
    api.ready().then(setReady, (error) => setProblem(error.message));
    return () => line.current?.drop();
  }, []);

  const start = async () => {
    player.stop();
    setProblem("");
    setSaid([]);
    setSaved(null);
    setState("starting");
    try {
      line.current = await openBrowserLine(settings, {
        loading: () => setState("loading"),
        ready: () => setState("on"),
        event: (event) => {
          setDoing((now) => nowDoing(event, now));
          setSaid((so_far) => addTo(so_far, event));
        },
        over: (call) => {
          setState("over");
          setSaved(call);
          onCalled();
        },
        problem: (text) => {
          setState("idle");
          setProblem(text);
        },
      });
    } catch (error) {
      setState("idle");
      setProblem(whyNot(error));
    }
  };

  const busy = state === "starting" || state === "loading" || state === "on";
  return (
    <main>
      <header className="page-head">
        <h1>Talk to the agent</h1>
        <p>
          Maya answers the phone at Swift Parcel. The speech-to-text, the voice and the turn-taking
          all run on this computer. When you hang up, the call is saved, and you can hear what other
          settings would have done to it.
        </p>
      </header>

      <section>
        {ready && !ready.speech ? (
          <p className="problem">
            The speech models aren't here yet. Run <code>{ready.command} setup</code> once (about 180 MB), then
            reload this page.
          </p>
        ) : (
          <div className="talk">
            <button
              className={busy ? "primary hang-up" : "primary"} disabled={!ready}
              onClick={() => (busy ? line.current?.hangUp() : void start())}
            >
              {busy ? "Hang up" : state === "over" ? "Call again" : "Call Maya"}
            </button>
            <p role="status">
              {state === "idle" && "Your browser will ask for the microphone. Headphones help."}
              {state === "starting" && "Ringing…"}
              {state === "loading" && "Loading the voice. The first call takes a few seconds."}
              {state === "on" && doing}
              {state === "over" && (saved ? "The call is saved." : "Nothing was said, so nothing was saved.")}{" "}
              {saved && <a href={`#/calls/${saved}`}>Replay it with other settings</a>}
            </p>
          </div>
        )}
        {problem && <p className="problem" role="alert">{problem}</p>}
        {said.length === 0 ? (
          <ul className="try">
            <li>"Where's my parcel? The number is, um, four eight one."</li>
            <li>"Can you move my delivery to Friday?" Then change your mind.</li>
            <li>"How do refunds work?" Say "mm-hm" while she explains, then say "wait".</li>
          </ul>
        ) : (
          <ol className="conversation">
            {said.map((one, index) => (
              <li key={index} className={one.who}>
                <b>{one.who === "caller" ? "You" : "Maya"}</b>
                <span>{one.text || "…"}</span>
                {one.note && <small className={one.wrong ? "is-wrong" : undefined}>{one.note}</small>}
              </li>
            ))}
          </ol>
        )}
        <p className="quiet">
          {describe(settings)} These are your settings from the <a href="#/calls">Calls</a> page.
          {ready && <> The answers come from {ready.brain}.</>}
        </p>
      </section>

      {ready && <OnAPhone ready={ready} settings={settings} />}
    </main>
  );
}

function OnAPhone({ ready, settings }: { ready: Ready; settings: Settings }) {
  const sliders = [
    `--wait ${settings.wait_ms}`,
    settings.smart_turn ? `--max-wait ${settings.max_wait_ms}` : "--timer",
    `--interrupt ${settings.interrupt_ms}`,
  ].join(" ");
  const command = `${ready.command} phone --call +91XXXXXXXXXX ${sliders}`;
  return (
    <section>
      <h2>On a real phone</h2>
      <p className="lead">
        The same agent can ring you through Twilio. Run this in a terminal, with your own number:
      </p>
      <div className="command">
        <code>{command}</code>
        <CopyButton className="text-button" text={command} />
      </div>
      <ul className="ready">
        <li className={ready.twilio_missing ? "no" : "yes"}>
          {ready.twilio_missing ? `${ready.twilio_missing}. See .env.example.` : "Your Twilio keys are in place."}
        </li>
        <li className={ready.tunnel ? "yes" : "no"}>
          {ready.tunnel
            ? "There's a tunnel program here, so Twilio can reach this computer."
            : "Twilio needs a way to reach this computer: install cloudflared or ngrok."}
        </li>
      </ul>
    </section>
  );
}
