// Numbers and settings, the way a person would say them.
import type { Settings } from "../api";

export const seconds = (ms: number, places = 1) => `${(ms / 1000).toFixed(places)} s`;

/** As exact as it needs to be: 1.15 s, but 0.8 s. */
export const exactly = (ms: number) => `${Number((ms / 1000).toFixed(2))} s`;

export const clock = (ms: number) => {
  const whole = Math.floor(ms / 1000);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
};

export const percent = (share: number) => `${Math.round(share * 100)}%`;

export const count = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

export const times = (n: number) => (n === 1 ? "once" : n === 2 ? "twice" : `${n} times`);

export function describe(settings: Settings): string {
  const wait = settings.smart_turn && settings.max_wait_ms > settings.wait_ms
    ? `Wait ${settings.wait_ms} ms if they sound finished, ${settings.max_wait_ms} ms if they don't`
    : `Wait ${settings.wait_ms} ms`;
  return `${wait}. Stop talking after ${settings.interrupt_ms} ms of speech.`;
}
