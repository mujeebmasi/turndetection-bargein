// How much speech should stop the agent: what each choice does to murmurs and interruptions.
import type { Tuning } from "../api";
import { count, seconds } from "../parts/words";

export function StopTable({ found, now }: { found: Tuning; now: number }) {
  const some = found.stops[0]!;
  return (
    <section>
      <h2>How much speech should stop the agent</h2>
      <p className="lead">
        Callers in these calls make {count(some.murmurs, "sound")} that shouldn't stop it, like
        "mm-hm" or a cough, and interrupt it for real {count(some.interruptions, "time")}. A short
        "No!" is as long as an "mm-hm", so no number here is right for both.
      </p>
      <table>
        <thead>
          <tr><th>Speech needed</th><th>Hesitates at a murmur</th><th>Misses an interruption</th><th>Goes quiet after</th></tr>
        </thead>
        <tbody>
          {found.stops.map((stop) => (
            <tr key={stop.interrupt_ms} className={stop.interrupt_ms === now ? "now" : undefined}>
              <td>{stop.interrupt_ms} ms{stop.interrupt_ms === now && " (now)"}</td>
              <td>{stop.paused} of {stop.murmurs}</td>
              <td>{stop.missed} of {stop.interruptions}</td>
              <td>{stop.stop_ms === null ? "Never" : seconds(stop.stop_ms, 2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
