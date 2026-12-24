// The demo on the web. It has no server, so every answer was written down in advance by
// demo.py, and the sound of a call is put together here from its pieces.
import type {
  Call, CallTimeline, Checked, Listed, Pauses, Settings, Snippet, Tuning,
} from "./api";

const RATE = 8000;
const PIECE = 160; // samples: 20 ms
const BAR = 320; // 40 ms

type Runs = [first: number, count: number][]; // pieces in a row; those from 0 are silence
type Kept = Omit<CallTimeline, "peaks" | "sound"> & { runs: { caller: Runs; agent: Runs } };

interface Pack {
  call: Omit<Call, "before">;
  pauses: Pauses;
  where: Record<string, number>; // which replay belongs to these settings
  replays: Kept[];
  voices: Float32Array;
}

interface Answers {
  calls: { yours: Listed[]; callers: Listed[] };
  tuning: Tuning;
  checks: Checked[]; // for every percentage of cut-offs somebody may accept
  best: { settings: Settings; snippets: Snippet[] }[];
}

const packs = new Map<string, Promise<Pack>>();
let answers: Promise<Answers> | null = null;

async function get(path: string): Promise<Response> {
  const answer = await fetch(path);
  if (!answer.ok) throw new Error(`The demo is missing a file: ${path}`);
  return answer;
}

const general = (): Promise<Answers> =>
  (answers ??= get("tune.json").then((answer) => answer.json()));

function packOf(id: string): Promise<Pack> {
  let pack = packs.get(id);
  if (!pack) {
    pack = Promise.all([
      get(`calls/${id}.json`).then((answer) => answer.json()),
      get(`calls/${id}.ulaw`).then((answer) => answer.arrayBuffer()),
    ]).then(([content, bytes]) => ({ ...content, voices: decode(new Uint8Array(bytes)) }));
    pack.catch(() => packs.delete(id));
    packs.set(id, pack);
  }
  return pack;
}

/** Mu-law, the way sound travels over the phone: one byte is one sample. */
const LOUDNESS = Float32Array.from({ length: 256 }, (_, byte) => {
  const bits = ~byte & 0xff;
  const size = ((((bits & 0x0f) << 3) + 0x84) << ((bits & 0x70) >> 4)) - 0x84;
  return (bits & 0x80 ? -size : size) / 32768;
});
const decode = (bytes: Uint8Array) => Float32Array.from(bytes, (byte) => LOUDNESS[byte]!);

function put(runs: Runs, voices: Float32Array): Float32Array<ArrayBuffer> {
  const pieces = runs.reduce((sum, [, count]) => sum + count, 0);
  const whole = new Float32Array(pieces * PIECE);
  let at = 0;
  for (const [first, count] of runs) {
    if (first) whole.set(voices.subarray(first * PIECE, (first + count) * PIECE), at);
    at += count * PIECE;
  }
  return whole;
}

function peaks(sound: Float32Array): number[] {
  const bars = [];
  for (let from = 0; from < sound.length; from += BAR) {
    let loudest = 0;
    for (const sample of sound.subarray(from, from + BAR)) loudest = Math.max(loudest, Math.abs(sample));
    bars.push(Math.floor(loudest * 100));
  }
  return bars;
}

function timeline(id: string, pack: Pack, name: string): CallTimeline {
  const { runs, ...kept } = pack.replays[pack.where[name]!]!;
  return {
    ...kept,
    peaks: { caller: peaks(put(runs.caller, pack.voices)), agent: peaks(put(runs.agent, pack.voices)) },
    sound: `${id} ${pack.where[name]}`,
  };
}

const smart = (s: Settings) => `smart ${s.wait_ms} ${s.max_wait_ms}`;

export const demo = {
  calls: async () => (await general()).calls,
  call: async (id: string): Promise<Call> => {
    const pack = await packOf(id);
    return { ...pack.call, before: timeline(id, pack, "before") };
  },
  pauses: async (id: string) => (await packOf(id)).pauses,
  replay: async (id: string, settings: Settings) => {
    const pack = await packOf(id);
    const wanted = pack.pauses.over.length
      ? `stop ${settings.interrupt_ms} ${settings.backchannel_ms}`
      : settings.smart_turn
        ? smart(settings)
        : `timer ${settings.wait_ms}`;
    return timeline(id, pack, wanted);
  },
  tune: async () => (await general()).tuning,
  check: async (_calls: string[], _settings: Settings, accept: number) =>
    (await general()).checks[Math.round(accept * 100)]!,
  snippets: async (settings: Settings) => {
    const wanted = JSON.stringify(settings);
    return (await general()).best.find((one) => JSON.stringify(one.settings) === wanted)!.snippets;
  },
  sound: async (sound: string, context: AudioContext) => {
    const [id, index] = sound.split(" ") as [string, string];
    const pack = await packOf(id);
    const { caller, agent } = pack.replays[Number(index)]!.runs;
    const sides = [put(caller, pack.voices), put(agent, pack.voices)];
    const buffer = context.createBuffer(2, Math.max(...sides.map((side) => side.length)), RATE);
    sides.forEach((side, channel) => buffer.copyToChannel(side, channel));
    return buffer;
  },
};

const step = (value: number, size: number, least: number, most: number) =>
  Math.min(most, Math.max(least, Math.round(value / size) * size));

/** The closest settings that the demo has a replay for. `wanted` in demo.py has to agree. */
export function nearest(settings: Settings, tuned: string[]): Settings {
  const near: Settings = {
    ...settings,
    head_start: true,
    finished_score: 0.5,
    interrupt_ms: step(settings.interrupt_ms, 100, 100, 1000),
    backchannel_ms: step(settings.backchannel_ms, 100, 100, 1500),
  };
  if (!near.smart_turn) return { ...near, wait_ms: step(near.wait_ms, 50, 200, 2000) };
  if (tuned.includes(smart(near))) return near; // a setting that the Tune page came up with
  const wait_ms = step(near.wait_ms, 100, 200, 2000);
  const max_wait_ms = Math.max(wait_ms, step(near.max_wait_ms, 100, 200, 2000));
  return { ...near, wait_ms, max_wait_ms };
}
