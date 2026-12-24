// Is there a replay behind every position of the demo's sliders, and does its sound add up?
//
//     node web/check-demo.mjs        # after: uv run python web/demo.py
import { readFile } from "node:fs/promises";

const file = (name) => readFile(new URL(`demo/${name}`, import.meta.url));
globalThis.fetch = async (name) => new Response(await file(name));
const { demo, nearest } = await import("./src/demo.ts");

const steps = (from, to, by) => Array.from({ length: (to - from) / by + 1 }, (_, i) => from + i * by);
const { tuned } = JSON.parse(String(await file("index.html")).match(/DEMO = (.*?);</)[1]);
const { best } = JSON.parse(String(await file("tune.json")));
const usual = { finished_score: 0.5, head_start: true, interrupt_ms: 300, backchannel_ms: 700 };

const wanted = new Map(); // the settings the page would really ask for
const want = (settings) => {
  const near = nearest(settings, tuned);
  wanted.set(JSON.stringify(near), near);
};
for (const { settings } of best) want(settings);
for (const wait_ms of steps(0, 3000, 50)) {
  want({ ...usual, wait_ms, smart_turn: false, max_wait_ms: 2000 });
  for (const max_wait_ms of steps(0, 3000, 50)) want({ ...usual, wait_ms, smart_turn: true, max_wait_ms });
}
for (const interrupt_ms of steps(0, 1500, 50))
  for (const backchannel_ms of steps(0, 1500, 50))
    want({ ...usual, wait_ms: 500, smart_turn: false, max_wait_ms: 2000, interrupt_ms, backchannel_ms });

const context = { createBuffer: (_, samples) => ({ samples, copyToChannel() {} }) };
let replays = 0;
for (const { id } of (await demo.calls()).callers) {
  const seen = new Set();
  await demo.call(id);
  for (const settings of wanted.values()) {
    const { sound, length_ms } = await demo.replay(id, settings);
    if (seen.has(sound)) continue;
    seen.add(sound);
    const { samples } = await demo.sound(sound, context);
    if (samples !== length_ms * 8) throw new Error(`${id}: ${samples} samples for ${length_ms} ms`);
  }
  replays += seen.size;
}
for (let percent = 0; percent <= 30; percent++)
  if (!(await demo.check([], best[0].settings, percent / 100))) throw new Error(`Nothing for ${percent}%`);
for (const { settings } of best) await demo.snippets(settings);
console.log(`${wanted.size} settings for each caller, ${replays} different replays, all there`);
