// The answer: the best settings, how sure that is, and how to set them on other platforms.
import { useEffect, useState } from "react";
import { api, type Checked, type Settings, type Snippet, type Tuning } from "../api";
import { CopyButton } from "../parts/copy-button";
import { describe, percent, seconds } from "../parts/words";
import type { Choice } from "./tune-page";

interface BestProps {
  best: Choice;
  found: Tuning;
  ids: string[];
  accept: number;
  onUse: (settings: Settings) => void;
}

export function Best({ best, found, ids, accept, onUse }: BestProps) {
  const [checked, setChecked] = useState<Checked | null>(null);
  const [snippets, setSnippets] = useState<Snippet[]>([]);
  const { point } = best;
  const key = JSON.stringify(point.settings);
  useEffect(() => {
    const stop = new AbortController();
    setChecked(null);
    const wait = setTimeout(() => {
      api.check(ids, point.settings, accept, stop.signal).then(setChecked, () => {});
      api.snippets(point.settings).then(setSnippets, () => {});
    }, 300);
    return () => {
      clearTimeout(wait);
      stop.abort();
    };
  }, [key, ids, accept]);

  const over = point.cut_off_share > accept + 1e-9;
  let unseen = "…";
  let replayed = "…";
  if (checked) {
    unseen = checked.unseen ? percent(checked.unseen.cut_off_share) : "Too few calls";
    replayed = `${checked.replayed.cut_offs} of ${checked.replayed.turns}`;
  }
  return (
    <section>
      <h2>{over ? "Nothing gets that low. The safest is this" : "The best for you"}</h2>
      <p className="answer">{describe(point.settings)}</p>
      <dl className="numbers">
        <Fact
          value={percent(point.cut_off_share)} label="of turns cut off "
          note={`${percent(found.common.cut_off_share)} with a 500 ms timer`}
        />
        <Fact
          value={seconds(point.gap_ms, 2)} label="until the agent replies "
          note={`${seconds(found.common.gap_ms, 2)} with a 500 ms timer`}
        />
        <Fact value={unseen} label="on calls it wasn't chosen on " note="the number to believe" />
        <Fact value={replayed} label="cut off when every call is replayed in full" />
      </dl>
      <button className="primary" onClick={() => onUse(point.settings)}>Use these settings</button>
      {snippets.length > 0 && <Snippets snippets={snippets} />}
    </section>
  );
}

function Fact({ value, label, note }: { value: string; label: string; note?: string }) {
  return (
    <div>
      <dd>{value}</dd>
      <dt>{label}{note && <span className="change">{note}</span>}</dt>
    </div>
  );
}

/** The same settings, written the way Pipecat, Vapi and the others want them. */
function Snippets({ snippets }: { snippets: Snippet[] }) {
  const [shown, setShown] = useState(snippets[0]!.platform);
  const snippet = snippets.find((s) => s.platform === shown) ?? snippets[0]!;
  return (
    <div className="snippets">
      <div className="snippet-tabs" role="tablist" aria-label="Platform">
        {snippets.map((s) => (
          <button key={s.platform} role="tab" aria-selected={s === snippet} onClick={() => setShown(s.platform)}>
            {s.platform}
          </button>
        ))}
        <CopyButton className="text-button copy" text={snippet.code} />
      </div>
      <pre role="tabpanel"><code>{snippet.code}</code></pre>
      <p className="quiet">{snippet.note}</p>
    </div>
  );
}
