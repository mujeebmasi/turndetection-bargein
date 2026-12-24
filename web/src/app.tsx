import { useCallback, useEffect, useMemo, useState } from "react";
import { CallPage } from "./call/call-page";
import { AddRecording } from "./parts/add-recording";
import { player } from "./parts/player";
import { clock } from "./parts/words";
import { TalkPage } from "./talk/talk-page";
import { TunePage } from "./tune/tune-page";
import { api, inDemo, possible, type Listed, type Settings } from "./api";

/** The best the tuner finds for its ten callers, so the first thing you see is a difference. */
const START: Settings = {
  wait_ms: 1150,
  smart_turn: false,
  max_wait_ms: 2000,
  finished_score: 0.5,
  head_start: true,
  // On the web, some callers only have this one to change. So there it starts with a change.
  interrupt_ms: inDemo ? 400 : 300,
  backchannel_ms: 700,
};

// From the ones that show the most, down.
const ORDER = [
  "thinks-aloud", "number-with-gaps", "gives-an-address", "changes-their-mind", "one-word-answers",
  "says-mm-hm", "coughs-and-doors", "cuts-in", "one-word-stop", "answers-early",
];
const place = (id: string) => (ORDER.includes(id) ? ORDER.indexOf(id) : ORDER.length);
// Somebody who opens the demo should see the settings make all the difference.
const FIRST = inDemo ? "number-with-gaps" : ORDER[0]!;
const PAGES = { calls: "Calls", tune: "Tune", talk: "Talk" };
const HERE = (["calls", "tune", "talk"] as const).filter((page) => !inDemo || page !== "talk");

export function App() {
  const route = useRoute();
  const [kept, setSettings] = useKept("turndetection-bargein settings", START);
  const settings = useMemo(() => possible(kept), [kept]);
  const [listed, setListed] = useState<{ yours: Listed[]; callers: Listed[] } | null>(null);
  const [problem, setProblem] = useState("");
  const refresh = useCallback(() => {
    api.calls().then(
      ({ yours, callers }) => {
        setListed({ yours, callers: callers.sort((a, b) => place(a.id) - place(b.id)) });
        setProblem("");
      },
      (error) => setProblem(error.message),
    );
  }, []);
  useEffect(refresh, [refresh]);
  useEffect(() => player.stop(), [route.page, route.id]);

  const open = route.id || FIRST;
  return (
    <div className="app">
      <nav className="side">
        <a className="logo" href="#/calls" aria-label="turndetection-bargein, home">
          turndetection<i aria-hidden="true" />bargein
        </a>
        {inDemo && (
          <p className="tagline">Replay a phone call with different settings, and hear what would have changed.</p>
        )}
        <ul className="pages">
          {HERE.map((page) => (
            <li key={page}>
              <a href={`#/${page}`} aria-current={route.page === page ? "page" : undefined}>
                {PAGES[page]}
              </a>
            </li>
          ))}
        </ul>
        <div className="lists">
          {!inDemo && (
            <>
              <h2>Your calls</h2>
              <AddRecording
                onAdded={(id) => {
                  refresh();
                  location.hash = `#/calls/${id}`;
                }}
              />
              {listed && <Calls calls={listed.yours} open={route.page === "calls" ? open : ""} />}
            </>
          )}
          <h2>Difficult callers</h2>
          {listed && <Calls calls={listed.callers} open={route.page === "calls" ? open : ""} />}
          {inDemo && <GetIt />}
          {problem && <p className="problem">{problem}</p>}
        </div>
      </nav>
      {route.page === "calls" && (
        <CallPage id={open} settings={settings} onSettings={setSettings} onChanged={refresh} />
      )}
      {route.page === "tune" && (
        <TunePage
          yours={listed?.yours ?? []} settings={settings}
          onUse={(best) => {
            // The tuner only decides when to answer. When to stop talking stays as it was.
            const { interrupt_ms, backchannel_ms } = settings;
            setSettings({ ...best, interrupt_ms, backchannel_ms });
            location.hash = "#/calls";
          }}
        />
      )}
      {route.page === "talk" && !inDemo && <TalkPage settings={settings} onCalled={refresh} />}
      {inDemo && <footer><GetIt /></footer>}
    </div>
  );
}

/** In the demo, in place of your own calls. On a small screen it's at the end of the page. */
const GetIt = () => (
  <div className="get-it">
    <h2>Your calls</h2>
    <p>
      On your own computer, the app does this with your recordings, and answers real phone calls.{" "}
      <a href="https://github.com/mujeebmasi/turndetection-bargein">Get it on GitHub</a>
    </p>
  </div>
);

function Calls({ calls, open }: { calls: Listed[]; open: string }) {
  return (
    <ul className="calls">
      {calls.map((call) => (
        <li key={call.id}>
          <a href={`#/calls/${call.id}`} aria-current={call.id === open ? "page" : undefined}>
            <span>{call.name}</span>
            {call.source && <small>{clock(call.length_ms)}</small>}
          </a>
        </li>
      ))}
    </ul>
  );
}

interface Route {
  page: "calls" | "tune" | "talk";
  id: string;
}

function useRoute(): Route {
  const read = (): Route => {
    const [, page = "", id = ""] = location.hash.split("/");
    return { page: HERE.find((one) => one === page) ?? "calls", id };
  };
  const [route, setRoute] = useState(read);
  useEffect(() => {
    const changed = () => {
      setRoute(read());
      window.scrollTo(0, 0);
    };
    addEventListener("hashchange", changed);
    return () => removeEventListener("hashchange", changed);
  }, []);
  return route;
}

/** State that survives closing the page. */
function useKept<T extends object>(name: string, first: T) {
  const [value, setValue] = useState<T>(() => {
    try {
      return { ...first, ...JSON.parse(localStorage.getItem(name) ?? "{}") };
    } catch {
      return first;
    }
  });
  useEffect(() => localStorage.setItem(name, JSON.stringify(value)), [name, value]);
  return [value, setValue] as const;
}
