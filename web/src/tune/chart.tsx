// The chart: how many turns are cut off, against how long the caller waits for a reply.
import { useState } from "react";
import type { Point, Settings, Tuning } from "../api";
import { useWidth } from "../parts/width";
import { percent, seconds } from "../parts/words";
import type { Choice } from "./tune-page";

const HEIGHT = 330;
const LEFT = 46;
const RIGHT = 22;
const TOP = 22;
const BOTTOM = 46;

export function Chart({ found, accept, best }: { found: Tuning; accept: number; best: Choice }) {
  const [hover, setHover] = useState<number | null>(null);
  const [figure, width] = useWidth<HTMLElement>(860);
  const all = [...found.timer, ...found.smart, found.common];
  const low = Math.floor(Math.min(...all.map((p) => p.gap_ms)) / 250) * 250;
  const high = Math.ceil((Math.max(...found.timer.map((p) => p.gap_ms), low + 1000) + 100) / 250) * 250;
  const top = Math.max(0.1, Math.ceil(Math.max(...all.map((p) => p.cut_off_share)) * 10) / 10);
  const x = (ms: number) => LEFT + ((Math.min(ms, high) - low) / (high - low)) * (width - LEFT - RIGHT);
  const y = (share: number) => TOP + (1 - share / top) * (HEIGHT - TOP - BOTTOM);
  const lines = [
    { name: "Plain timer", points: found.timer, className: "timer" },
    { name: "Smart Turn", points: found.smart, className: "smart" },
  ];
  // Between two settings you can only have the quicker one, so the line goes in steps.
  const path = (points: Point[]) => {
    const steps = points.map((point, index) => {
      const across = x(point.gap_ms).toFixed(1);
      const down = y(point.cut_off_share).toFixed(1);
      return index === 0 ? `M${across} ${down}` : `H${across}V${down}`;
    });
    return `${steps.join("")}H${x(high)}`;
  };
  const at = (event: React.PointerEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const left = event.clientX - box.left;
    const ms = low + ((left - LEFT) / (width - LEFT - RIGHT)) * (high - low);
    setHover(ms >= low && ms <= high ? ms : null);
  };
  const reachable = (points: Point[]) => points.filter((p) => p.gap_ms <= (hover ?? 0)).at(-1);
  const ticks = Array.from({ length: Math.round((high - low) / 250) + 1 }, (_, i) => low + i * 250);
  const every = Math.ceil(ticks.length / Math.max(2, width / 75));
  const { common } = found;
  const same = common.gap_ms === best.point.gap_ms && common.cut_off_share === best.point.cut_off_share;
  // The best point's name goes above its dot, or above the timer's line if that runs just over
  // it, or above the dashed one: the first of these where it doesn't meet another name.
  const name = same ? "The best for you, a 500 ms timer" : "The best for you";
  const from = x(best.point.gap_ms) + 12;
  const names = [{ from: width - RIGHT - 108, to: width, at: y(accept) - 6 }];
  if (!same) names.push({ from: x(common.gap_ms) + 10, to: x(common.gap_ms) + 106, at: y(common.cut_off_share) - 8 });
  const free = (at: number) =>
    names.every((other) => from > other.to || from + name.length * 7 < other.from || Math.abs(at - other.at) > 16);
  const level = y(best.point.cut_off_share);
  const timer = found.timer.filter((p) => p.gap_ms <= best.point.gap_ms).at(-1);
  const over = timer ? y(timer.cut_off_share) : level;
  const places = [level - 10, y(accept) - 24];
  if (over < level && over > level - 26) places.unshift(over - 8);
  const nameAt = places.find(free) ?? level - 10;
  const shares = Array.from({ length: Math.round(top * 10) + 1 }, (_, i) => i / 10);

  return (
    <>
      <ul className="legend">
        <li><i className="stroke timer" /> A plain timer</li>
        <li><i className="stroke smart" /> Smart Turn, which listens for whether they sound finished</li>
      </ul>
      <figure className="chart" ref={figure}>
        <svg
          width={width} height={HEIGHT} onPointerMove={at} onPointerLeave={() => setHover(null)}
          role="img" aria-label="Turns cut off against the time until the agent replies"
        >
          {shares.map((share) => (
            <g key={share}>
              <line className="grid" x1={LEFT} x2={width - RIGHT} y1={y(share)} y2={y(share)} />
              <text className="axis" x={LEFT - 8} y={y(share) + 4} textAnchor="end">{percent(share)}</text>
            </g>
          ))}
          {ticks.map((ms, index) =>
            index % every ? null : (
              <text key={ms} className="axis" x={x(ms)} y={HEIGHT - BOTTOM + 18} textAnchor="middle">
                {(ms / 1000).toFixed(ms % 500 ? 2 : 1)} s
              </text>
            ),
          )}
          <text className="axis" x={(LEFT + width - RIGHT) / 2} y={HEIGHT - 6} textAnchor="middle">
            Until the agent replies
          </text>
          <line className="limit" x1={LEFT} x2={width - RIGHT} y1={y(accept)} y2={y(accept)} />
          {lines.map((line) => (
            <path key={line.name} className={`line ${line.className}`} d={path(line.points)} />
          ))}
          <text className="limit-name" x={width - RIGHT - 4} y={y(accept) - 6} textAnchor="end">
            You accept {percent(accept)}
          </text>
          {!same && (
            <>
              <circle className="dot common" cx={x(common.gap_ms)} cy={y(common.cut_off_share)} r={5} />
              <text className="point-name" x={x(common.gap_ms) + 10} y={y(common.cut_off_share) - 8}>
                A 500 ms timer
              </text>
            </>
          )}
          <circle
            className={`dot ${best.smart ? "smart" : "timer"}`}
            cx={x(best.point.gap_ms)} cy={level} r={7}
          />
          <text className="point-name" x={from} y={nameAt}>{name}</text>
          {hover !== null && <line className="cross" x1={x(hover)} x2={x(hover)} y1={TOP} y2={HEIGHT - BOTTOM} />}
        </svg>
        {hover !== null && (
          <div className="tip" style={{ left: Math.min(Math.max(x(hover), 150), width - 150) }}>
            <strong>Replies within {seconds(hover, 2)}</strong>
            {lines.map((line) => {
              const point = reachable(line.points);
              return (
                <p key={line.name}>
                  <i className={`stroke ${line.className}`} />{" "}
                  {point ? <><b>{percent(point.cut_off_share)}</b> cut off, waiting {waits(point.settings)}</> : "Not this quick"}
                </p>
              );
            })}
          </div>
        )}
      </figure>
      <details>
        <summary>The numbers behind the chart</summary>
        <div className="tables">
          {lines.map((line) => (
            <table key={line.name}>
              <caption>{line.name}</caption>
              <thead><tr><th>Wait</th><th>Turns cut off</th><th>Until it replies</th></tr></thead>
              <tbody>
                {line.points.map((point) => (
                  <tr key={point.gap_ms}>
                    <td>{waits(point.settings)}</td>
                    <td>{percent(point.cut_off_share)}</td>
                    <td>{seconds(point.gap_ms, 2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ))}
        </div>
      </details>
    </>
  );
}

export const waits = (settings: Settings) =>
  settings.smart_turn && settings.max_wait_ms !== settings.wait_ms
    ? `${settings.wait_ms} or ${settings.max_wait_ms} ms`
    : `${settings.wait_ms} ms`;
