// A call, drawn: the caller above, the agent below, and the silence between them.
import { memo, useEffect, useMemo, useRef, useState } from "react";
import type { Block, CallTimeline, Pauses } from "../api";
import { player, usePlaying } from "../parts/player";
import { clock, seconds } from "../parts/words";

const TOP = 24;
const LANE = 42;
const BETWEEN = 2;
const AXIS = 20;
const HEIGHT = TOP + LANE * 2 + BETWEEN + AXIS;
const LANES = LANE * 2 + BETWEEN;
const PEAK_MS = 40;

const WRONG = new Set(["cut-off", "false-stop", "ignored", "asked-again"]);

interface Props {
  data: CallTimeline;
  name: string;
  pauses: Pauses["pauses"];
  scale: number; // pixels per millisecond
  focus: number | null; // one of the caller's lines, to be looked at alone
  busy?: boolean;
}

export function Timeline({ data, name, pauses, scale, focus, busy }: Props) {
  const box = useRef<HTMLDivElement>(null);
  const [hover, setHover] = useState<Pointed | null>(null);
  const [rest, setRest] = useState(0); // where to start playing
  const playing = usePlaying(data.sound);
  const width = Math.ceil(data.length_ms * scale);

  const at = (event: React.PointerEvent | React.MouseEvent) => {
    const left = event.clientX - box.current!.getBoundingClientRect().left;
    return Math.min(data.length_ms, Math.max(0, left / scale));
  };
  const start = (from: number) => {
    setRest(from);
    void player.play(data.sound, from);
  };
  const toggle = () => {
    if (playing) {
      setRest(player.position(data.sound) ?? 0);
      player.stop();
    } else {
      start(rest >= data.length_ms - 200 ? 0 : rest);
    }
  };
  const onKey = (event: React.KeyboardEvent) => {
    const by = { ArrowLeft: -1000, ArrowRight: 1000 }[event.key];
    if (by) {
      const now = player.position(data.sound) ?? rest;
      const next = Math.min(data.length_ms, Math.max(0, now + by));
      if (playing) start(next);
      else setRest(next);
    } else if (event.key === " " || event.key === "Enter") {
      toggle();
    } else {
      return;
    }
    event.preventDefault();
  };

  return (
    <div className={busy ? "call-strip is-busy" : "call-strip"}>
      <button className="play" onClick={toggle} aria-label={`${playing ? "Stop" : "Play"}: ${name}`}>
        <svg viewBox="0 0 20 20" aria-hidden="true">
          {playing ? <path d="M5 4h10v12H5z" /> : <path d="M5 3v14l12-7z" />}
        </svg>
      </button>
      <div className="lane-names" aria-hidden="true">
        <span>Caller</span>
        <span>Agent</span>
      </div>
      <div className="strip-scroll">
        <div
          ref={box}
          className="strip"
          style={{ width, height: HEIGHT }}
          role="slider"
          tabIndex={0}
          aria-label={`Position in the call: ${name}`}
          aria-valuemin={0}
          aria-valuemax={Math.round(data.length_ms / 1000)}
          aria-valuenow={Math.round(rest / 1000)}
          aria-valuetext={clock(rest)}
          onPointerMove={(event) => {
            const { top } = event.currentTarget.getBoundingClientRect();
            setHover({ ms: at(event), left: event.clientX, top });
          }}
          onPointerLeave={() => setHover(null)}
          onClick={(event) => start(at(event))}
          onKeyDown={onKey}
        >
          <Drawing data={data} pauses={pauses} scale={scale} width={width} focus={focus} />
          <Playhead sound={data.sound} scale={scale} rest={rest} />
          {hover && <Hover data={data} pointed={hover} scale={scale} />}
        </div>
      </div>
    </div>
  );
}

const Drawing = memo(function Drawing({
  data, pauses, scale, width, focus,
}: Omit<Props, "name" | "busy"> & { width: number }) {
  const caller = useMemo(() => wave(data.peaks.caller, data.caller, scale, TOP), [data, scale]);
  const agent = useMemo(
    () => wave(data.peaks.agent, data.agent, scale, TOP + LANE + BETWEEN),
    [data, scale],
  );
  const answered = data.marks.filter((mark) => mark.kind === "answered" || mark.kind === "dead-air");
  const wrong = data.marks.filter((mark) => WRONG.has(mark.kind));
  const [from, to] = focus === null ? [0, data.length_ms] : around(data, focus);
  const seconds10 = Array.from({ length: Math.floor(data.length_ms / 10000) + 1 }, (_, i) => i * 10000);

  return (
    <svg width={width} height={HEIGHT} aria-hidden="true">
      <rect className="lane" y={TOP} width={width} height={LANE} />
      <rect className="lane" y={TOP + LANE + BETWEEN} width={width} height={LANE} />
      {data.caller.flatMap((block, index) =>
        block.kind === "noise" || block.kind === "backchannel"
          ? []
          : pauses
              .filter((pause) => pause.line === block.line && pause.ms >= 200)
              .map((pause) => (
                <rect
                  key={`${index} ${pause.at_ms}`}
                  className="own-pause"
                  x={(block.start_ms + pause.at_ms) * scale}
                  y={TOP}
                  width={Math.max(1, pause.ms * scale)}
                  height={LANE}
                />
              )),
      )}
      {answered.map((mark) => {
        const left = (mark.at_ms - mark.ms) * scale;
        const wide = Math.max(1.5, mark.ms * scale);
        return (
          <g key={`${mark.kind} ${mark.at_ms}`}>
            <rect className="silence" x={left} y={TOP} width={wide} height={LANES} />
            <text className="gap" x={left + wide / 2} y={TOP - 7} textAnchor="middle">
              {(mark.ms / 1000).toFixed(1)}
            </text>
          </g>
        );
      })}
      {caller.map((part) => (
        <path key={part.key} className={`caller ${part.kind}`} d={part.path} />
      ))}
      {agent.map((part) => (
        <path key={part.key} className={`agent ${part.kind}`} d={part.path} />
      ))}
      {wrong.map((mark) => (
        <g key={`${mark.kind} ${mark.at_ms}`} transform={`translate(${mark.at_ms * scale} 0)`}>
          <line className="wrong-line" y1={TOP - 6} y2={TOP + LANES} />
          <circle className="wrong-dot" cy={11} r={8} />
          <path className="wrong-cross" d="M-3 8l6 6M3 8l-6 6" />
        </g>
      ))}
      {focus !== null && (
        <>
          <rect className="shade" width={Math.max(0, from * scale)} height={TOP + LANES} />
          <rect className="shade" x={to * scale} width={Math.max(0, width - to * scale)} height={TOP + LANES} />
        </>
      )}
      {seconds10.map((ms) => (
        <text
          key={ms}
          className="time"
          x={ms * scale}
          y={HEIGHT - 5}
          textAnchor={ms === 0 ? "start" : "middle"}
        >
          {ms * scale > width - 14 && ms > 0 ? "" : clock(ms)}
        </text>
      ))}
    </svg>
  );
});

/** The waveform, one piece per stretch of speech so that each can have its colour. */
function wave(peaks: number[], blocks: Block[], scale: number, top: number) {
  const middle = top + LANE / 2;
  return blocks.map((block, index) => {
    const first = Math.floor(block.start_ms / PEAK_MS);
    const last = Math.min(peaks.length, Math.ceil(block.end_ms / PEAK_MS));
    // Never more than one bar for every pixel and a half.
    const step = Math.max(1, Math.round(1.5 / (PEAK_MS * scale)));
    const above: string[] = [];
    const below: string[] = [];
    for (let i = first; i < last; i += step) {
      const loud = Math.max(...peaks.slice(i, i + step), 0) / 100;
      const tall = Math.max(0.6, Math.pow(loud, 0.6) * (LANE / 2 - 3));
      const x1 = (i * PEAK_MS * scale).toFixed(1);
      const x2 = ((i + step) * PEAK_MS * scale).toFixed(1);
      above.push(`${x1} ${(middle - tall).toFixed(1)}L${x2} ${(middle - tall).toFixed(1)}`);
      below.push(`${x2} ${(middle + tall).toFixed(1)}L${x1} ${(middle + tall).toFixed(1)}`);
    }
    const path = above.length ? `M${above.join("L")}L${below.reverse().join("L")}Z` : "";
    return { key: `${index} ${block.start_ms}`, kind: block.kind, path };
  });
}

/** From a little before one of the caller's lines until the next one that matters. */
export function around(data: CallTimeline, line: number): [number, number] {
  const own = data.caller.find((block) => block.line === line);
  if (!own) return [0, 0];
  const next = data.caller.find((block) => block.start_ms > own.start_ms && block.line !== line);
  const answer = data.agent.find((b) => b.kind !== "cut-in" && b.start_ms >= own.start_ms);
  const enough = Math.min(answer ? answer.end_ms : own.end_ms, own.end_ms + 6000);
  const until = Math.max(own.end_ms + 300, Math.min(next?.start_ms ?? data.length_ms, enough));
  return [Math.max(0, own.start_ms - 400), Math.min(data.length_ms, until)];
}

function Playhead({ sound, scale, rest }: { sound: string; scale: number; rest: number }) {
  const line = useRef<HTMLDivElement>(null);
  const playing = usePlaying(sound);
  useEffect(() => {
    let request = 0;
    const move = () => {
      const now = player.position(sound) ?? rest;
      const element = line.current;
      if (element) {
        element.style.transform = `translateX(${now * scale}px)`;
        if (playing) follow(element, now * scale);
      }
      if (playing) request = requestAnimationFrame(move);
    };
    move();
    return () => cancelAnimationFrame(request);
  }, [playing, sound, scale, rest]);
  return <div ref={line} className="playhead" hidden={!playing && rest === 0} />;
}

/** Long calls are wider than the window: keep the playhead in sight. */
function follow(element: HTMLElement, x: number) {
  const view = element.closest(".strip-scroll");
  if (!view) return;
  if (x > view.scrollLeft + view.clientWidth - 40 || x < view.scrollLeft) {
    view.scrollLeft = Math.max(0, x - 80);
  }
}

interface Pointed {
  ms: number;
  left: number; // on the screen, because the strip itself may be scrolled and cut off
  top: number;
}

function Hover({ data, pointed, scale }: { data: CallTimeline; pointed: Pointed; scale: number }) {
  const at = pointed.ms;
  const said = data.caller.filter((b) => b.start_ms <= at && at <= b.end_ms);
  const replied = data.agent.filter((b) => b.start_ms <= at && at <= b.end_ms);
  const reach = 9 / scale;
  const marks = data.marks.filter((mark) =>
    mark.kind === "answered" || mark.kind === "dead-air"
      ? mark.at_ms - mark.ms <= at && at < mark.at_ms
      : Math.abs(mark.at_ms - at) < reach,
  );
  const left = Math.min(Math.max(pointed.left, 150), window.innerWidth - 150);
  return (
    <>
      <div className="crosshair" style={{ transform: `translateX(${at * scale}px)` }} />
      <div className="tip" style={{ position: "fixed", left, top: pointed.top }}>
        <strong>{seconds(at)}</strong>
        {marks.map((mark) => (
          <p key={mark.kind + mark.at_ms} className={WRONG.has(mark.kind) ? "tip-wrong" : undefined}>
            {mark.text}
          </p>
        ))}
        {said.map((block) => (
          <p key={`c${block.start_ms}`}>
            <i className="key caller-key" /> {block.text || callerDid(block.kind)}
          </p>
        ))}
        {replied.map((block) => (
          <p key={`a${block.start_ms}`}>
            <i className={block.kind === "cut-in" ? "key wrong-key" : "key agent-key"} />{" "}
            {block.text || "The agent is talking"}
          </p>
        ))}
      </div>
    </>
  );
}

const callerDid = (kind: string) =>
  kind === "noise" ? "A noise" : kind === "backchannel" ? "A murmur" : "The caller is talking";

export const Legend = () => (
  <ul className="legend">
    <li><i className="key caller-key" /> Caller</li>
    <li><i className="key agent-key" /> Agent</li>
    <li><i className="key silence-key" /> Silence before a reply, in seconds</li>
    <li><i className="key own-key" /> The caller pauses, but isn't done</li>
    <li><i className="key wrong-key" /> The agent gets it wrong</li>
  </ul>
);
