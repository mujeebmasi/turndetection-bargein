// What the server sends, and how it's asked.
import { demo, nearest } from "./demo";

export interface Settings {
  wait_ms: number;
  smart_turn: boolean;
  max_wait_ms: number;
  finished_score: number;
  head_start: boolean;
  interrupt_ms: number;
  backchannel_ms: number;
}

export interface Block {
  start_ms: number;
  end_ms: number;
  text: string;
  kind: string;
  line: number;
}

export interface Mark {
  kind: string;
  at_ms: number;
  text: string;
  ms: number;
}

export interface Score {
  cut_offs: number;
  turns: number;
  gap_ms: number | null;
  false_stops: number;
  murmurs: number;
  stop_ms: number | null;
  missed: number;
  repeats: number;
}

export interface CallTimeline {
  length_ms: number;
  caller: Block[];
  agent: Block[];
  marks: Mark[];
  peaks: { caller: number[]; agent: number[] };
  score: Score;
  sound: string;
}

export interface Line {
  kind: string;
  parts: { text: string; pause_ms: number }[];
}

export interface Call {
  id: string;
  name: string;
  about: string;
  source: "written" | "recording" | "live";
  think_ms: number;
  lines: Line[];
  before: CallTimeline;
  start: Settings;
  their_wait_ms?: number;
  words?: boolean;
  exact?: boolean;
}

export interface Listed {
  id: string;
  name: string;
  length_ms: number;
  source?: string;
}

export interface Pauses {
  listen_ms: number; // quiet before the agent can start thinking
  blind_ms: number; // speech before it notices that the caller has carried on
  think_ms: number;
  pauses: { line: number; at_ms: number; ms: number; score: number }[];
  ends: number[];
  over: { line: number; kind: string; text: string; ms: number; length_ms: number }[];
}

export interface PhoneLine {
  think_ms: number | null;
  delay_ms: number;
  loss: number;
  echo: number;
}

export interface Point {
  gap_ms: number;
  slow_gap_ms: number;
  cut_offs: number;
  cut_off_share: number;
  settings: Settings;
}

export interface Stops {
  interrupt_ms: number;
  paused: number;
  murmurs: number;
  stop_ms: number | null;
  missed: number;
  interruptions: number;
}

export interface Tuning {
  calls: number;
  turns: number;
  pauses: number;
  think_ms: number;
  common: Point; // what a 500 ms timer would do
  timer: Point[]; // from quick to slow
  smart: Point[];
  stops: Stops[];
}

export interface Checked {
  unseen: { cut_off_share: number; gap_ms: number } | null;
  replayed: { cut_offs: number; turns: number };
}

export interface Snippet {
  platform: string;
  code: string;
  note: string;
}

export interface Ready {
  speech: boolean;
  brain: string;
  twilio_missing: string;
  tunnel: boolean;
  /** How to run the app in a terminal: "uv run turndetection-bargein" from a project folder. */
  command: string;
}

/** Something went wrong, in words meant for the person at the screen. */
export class Problem extends Error {}

export const messageOf = (error: unknown) => (error instanceof Problem ? error.message : `${error}`);

async function ask<T>(method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const form = body instanceof FormData;
  const headers: Record<string, string> = { "x-from-our-page": "1" };
  if (body !== undefined && !form) headers["content-type"] = "application/json";
  let answer: Response;
  try {
    answer = await fetch(`/api${path}`, {
      method,
      headers,
      signal,
      body: form ? body : body === undefined ? undefined : JSON.stringify(body),
    });
  } catch (error) {
    if (signal?.aborted) throw error;
    throw new Problem("The app isn't answering. Is `turndetection-bargein serve` still running?");
  }
  if (answer.ok) return answer.json();
  const detail = await answer.json().then(
    (content) => content.detail,
    () => null,
  );
  throw new Problem(typeof detail === "string" ? detail : `Something went wrong (${answer.status}).`);
}

const live = {
  calls: () => ask<{ yours: Listed[]; callers: Listed[] }>("GET", "/calls"),
  call: (id: string, signal?: AbortSignal) => ask<Call>("GET", `/calls/${id}`, undefined, signal),
  pauses: (id: string, signal?: AbortSignal) =>
    ask<Pauses>("GET", `/calls/${id}/pauses`, undefined, signal),
  replay: (id: string, settings: Settings, line: PhoneLine, signal?: AbortSignal) =>
    ask<CallTimeline>("POST", `/calls/${id}/replay`, { settings, ...line }, signal),
  add: (form: FormData) => ask<{ id: string }>("POST", "/calls", form),
  change: (id: string, changes: { name?: string; swap?: boolean }) =>
    ask<{ id: string }>("PATCH", `/calls/${id}`, changes),
  remove: (id: string) => ask<{ id: string }>("DELETE", `/calls/${id}`),
  tune: (calls: string[], head_start: boolean, signal?: AbortSignal) =>
    ask<Tuning>("POST", "/tune", { calls, head_start }, signal),
  check: (calls: string[], settings: Settings, accept: number, signal?: AbortSignal) =>
    ask<Checked>("POST", "/tune/check", { calls, settings, accept, head_start: settings.head_start }, signal),
  snippets: (settings: Settings) => ask<Snippet[]>("POST", "/export", settings),
  ready: () => ask<Ready>("GET", "/talk"),
  /** A call's sound, ready to play. */
  sound: async (sound: string, context: AudioContext): Promise<AudioBuffer> =>
    context.decodeAudioData(await (await fetch(sound)).arrayBuffer()),
};

declare global {
  interface Window {
    DEMO?: { tuned: string[] }; // set by web/demo.py
  }
}

/** On the web, the page works from answers written down in advance. */
export const inDemo = window.DEMO !== undefined;
export const api: typeof live = inDemo ? { ...live, ...demo } : live;

/** The settings the page can show: any at all, but on the web only those with a replay. */
export const possible = (settings: Settings) =>
  window.DEMO ? nearest(settings, window.DEMO.tuned) : settings;
