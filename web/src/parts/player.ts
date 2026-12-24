// Plays calls. One at a time, from anywhere, and it knows where it is.
import { useSyncExternalStore } from "react";
import { api } from "../api";

const RATE = 8000; // what a phone line carries

class Player {
  private context: AudioContext | null = null;
  private node: AudioBufferSourceNode | null = null;
  private loaded = new Map<string, Promise<AudioBuffer>>();
  private listeners = new Set<() => void>();
  private began = 0; // the context's clock when the audio would have been at 0
  private asked = 0;
  sound: string | null = null; // what's playing now

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  /** Where the playing call is, or null if this isn't the one. */
  position(sound: string): number | null {
    return this.sound === sound && this.context
      ? Math.max(0, (this.context.currentTime - this.began) * 1000)
      : null;
  }

  async play(sound: string, from_ms = 0, until_ms = Infinity): Promise<void> {
    this.stop();
    const asked = ++this.asked;
    this.context ??= new AudioContext({ sampleRate: RATE });
    await this.context.resume();
    const buffer = await this.load(sound);
    if (asked !== this.asked) return; // something else was started meanwhile
    const from = Math.min(Math.max(0, from_ms / 1000), buffer.duration);
    const node = this.context.createBufferSource();
    node.buffer = buffer;
    this.inTheRoom(node);
    node.onended = () => this.node === node && this.stop();
    node.start(0, from, Math.max(0.05, Math.min(until_ms / 1000, buffer.duration) - from));
    this.node = node;
    this.began = this.context.currentTime - from;
    this.sound = sound;
    this.tell();
  }

  stop(): void {
    this.asked++;
    const node = this.node;
    this.node = null;
    this.sound = null;
    node?.stop();
    this.tell();
  }

  /** The caller is left and the agent right. Fully apart, that's tiring on headphones. */
  private inTheRoom(node: AudioBufferSourceNode): void {
    const context = this.context!;
    const split = context.createChannelSplitter(2);
    const merge = context.createChannelMerger(2);
    node.connect(split);
    for (const from of [0, 1]) {
      for (const to of [0, 1]) {
        const gain = context.createGain();
        gain.gain.value = from === to ? 0.85 : 0.45;
        split.connect(gain, from);
        gain.connect(merge, 0, to);
      }
    }
    merge.connect(context.destination);
  }

  private load(sound: string): Promise<AudioBuffer> {
    let found = this.loaded.get(sound);
    if (!found) {
      found = api.sound(sound, this.context!);
      found.catch(() => this.loaded.delete(sound));
      this.loaded.set(sound, found);
      for (const old of [...this.loaded.keys()].slice(0, -6)) this.loaded.delete(old);
    }
    return found;
  }

  private tell(): void {
    for (const listener of this.listeners) listener();
  }
}

export const player = new Player();

/** Is this call playing? */
export const usePlaying = (sound: string) =>
  useSyncExternalStore(player.subscribe, () => player.sound === sound);
