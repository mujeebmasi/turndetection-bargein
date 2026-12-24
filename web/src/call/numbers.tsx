// The numbers above a timeline: turns cut off, how long replies took, and so on.
import type { Score } from "../api";
import { seconds } from "../parts/words";

export function Numbers({ score, before, busy }: { score: Score; before?: Score; busy?: boolean }) {
  const facts: { label: string; value: string; bad?: boolean; change?: string }[] = [
    {
      label: "turns cut off",
      value: `${score.cut_offs} of ${score.turns}`,
      bad: score.cut_offs > 0,
      change: before && fewer(score.cut_offs - before.cut_offs),
    },
  ];
  if (score.gap_ms !== null) {
    const change = before?.gap_ms != null ? Math.round((score.gap_ms - before.gap_ms) / 10) * 10 : 0;
    facts.push({
      label: "until the agent replies",
      value: seconds(score.gap_ms, 2),
      change: before && slower(change),
    });
  }
  if (score.stop_ms !== null)
    facts.push({ label: "to stop when interrupted", value: seconds(score.stop_ms, 2) });
  if (score.murmurs > 0)
    facts.push({
      label: "murmurs and noises that stopped it",
      value: `${score.false_stops} of ${score.murmurs}`,
      bad: score.false_stops > 0,
    });
  if (score.missed > 0)
    facts.push({ label: "interruptions it talked over", value: `${score.missed}`, bad: true });
  if (score.repeats > 0)
    facts.push({ label: "times nobody answered", value: `${score.repeats}`, bad: true });
  return (
    <dl className={busy ? "numbers is-busy" : "numbers"}>
      {facts.map((fact) => (
        <div key={fact.label} className={fact.bad ? "is-bad" : undefined}>
          <dd>{fact.value}</dd>
          <dt>
            {fact.label}
            {fact.change && <span className="change">{fact.change}</span>}
          </dt>
        </div>
      ))}
    </dl>
  );
}

const slower = (change: number) =>
  change === 0 ? "the same" : `${seconds(Math.abs(change), 2)} ${change > 0 ? "slower" : "quicker"}`;

const fewer = (change: number) =>
  change === 0 ? "the same" : `${Math.abs(change)} ${change < 0 ? "fewer" : "more"}`;
