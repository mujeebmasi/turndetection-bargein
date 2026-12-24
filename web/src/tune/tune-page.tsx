// Finding the settings that suit a whole set of calls.
import { useEffect, useMemo, useState } from "react";
import {
  api, inDemo, messageOf, type Listed, type Point, type Settings, type Tuning,
} from "../api";
import { count } from "../parts/words";
import { Best } from "./best";
import { Chart } from "./chart";
import { StopTable } from "./stop-table";

interface Props {
  yours: Listed[];
  settings: Settings;
  onUse: (settings: Settings) => void;
}

export function TunePage({ yours, settings, onUse }: Props) {
  const [own, setOwn] = useState(false);
  const [headStart, setHeadStart] = useState(settings.head_start);
  const [accept, setAccept] = useState(5);
  const [found, setFound] = useState<Tuning | null>(null);
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const mine = yours.map((call) => call.id).join(" ");
  const ids = useMemo(() => (own ? mine.split(" ") : []), [own, mine]);

  useEffect(() => {
    const stop = new AbortController();
    setBusy(true);
    setProblem("");
    api.tune(ids, headStart, stop.signal).then(
      (tuning) => {
        setFound(tuning);
        setBusy(false);
      },
      (error) => {
        if (stop.signal.aborted) return;
        setProblem(messageOf(error));
        setBusy(false);
      },
    );
    return () => stop.abort();
  }, [ids, headStart]);

  const best = found && pick(found, accept / 100);
  return (
    <main>
      <header className="page-head">
        <h1>Find the best settings</h1>
        <p>
          Waiting longer cuts fewer callers off, and makes every reply slower. Say how many cut-offs
          you'd put up with, and this finds the quickest settings that stay under it, by trying
          hundreds on every pause in these calls.
        </p>
      </header>
      <div className="filters">
        {!inDemo && (
          <label>
            Calls to learn from
            <select value={own ? "own" : "built-in"} onChange={(event) => setOwn(event.target.value === "own")}>
              <option value="built-in">Ten difficult callers</option>
              <option value="own" disabled={!yours.length}>
                {yours.length ? `Your ${count(yours.length, "call")}` : "Your calls (none yet)"}
              </option>
            </select>
          </label>
        )}
        <label className="accept">
          Turns you'd let it cut off
          <span>
            <input
              type="range" min={0} max={30} value={accept}
              onChange={(event) => setAccept(Number(event.target.value))}
            />
            <output>{accept}%</output>
          </span>
        </label>
        {!inDemo && (
          <label className="check">
            <input type="checkbox" checked={headStart} onChange={(event) => setHeadStart(event.target.checked)} />
            <span>The agent starts thinking during the pause</span>
          </label>
        )}
      </div>
      {problem && <p className="problem" role="alert">{problem}</p>}
      {!found && !problem && <p className="quiet">Listening to every pause…</p>}
      {found && best && (
        <div className={busy ? "is-busy" : undefined}>
          <section>
            <h2>What waiting costs, and what it buys</h2>
            <Chart found={found} accept={accept / 100} best={best} />
            <p className="quiet">
              {count(found.turns, "turn")} with {count(found.pauses, "pause")} halfway, from{" "}
              {count(found.calls, "call")}.
              {found.pauses < 30 && " That's not many. Add more calls before you trust this."}
            </p>
          </section>
          <Best best={best} found={found} ids={ids} accept={accept / 100} onUse={onUse} />
          {found.stops.length > 0 && <StopTable found={found} now={settings.interrupt_ms} />}
        </div>
      )}
    </main>
  );
}

export interface Choice {
  point: Point;
  smart: boolean;
}

/** The quickest under the limit. Smart Turn has to earn its place: a timer wins a tie. */
function pick(found: Tuning, accept: number): Choice {
  const options = [
    { point: quickest(found.timer, accept), smart: false },
    { point: quickest(found.smart, accept), smart: true },
  ];
  const rank = ({ point }: Choice) =>
    (point.cut_off_share > accept + 1e-9 ? 1e6 : 0) + Math.round(point.gap_ms / 25);
  return rank(options[1]!) < rank(options[0]!) ? options[1]! : options[0]!;
}

function quickest(points: Point[], accept: number): Point {
  const fine = points.filter((point) => point.cut_off_share <= accept + 1e-9);
  return fine[0] ?? points[points.length - 1]!; // from quick to slow, so the last is the safest
}
