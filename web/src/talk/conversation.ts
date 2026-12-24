// Turns the engine's notes into what you read during a call: what's going on, and who said what.
import { seconds } from "../parts/words";

export interface Said {
  who: "caller" | "agent";
  text: string;
  note?: string;
  wrong?: boolean;
}

export interface Event {
  what: string;
  why?: string;
  caller?: string;
  agent?: string;
  heard?: string;
  gap_ms?: number | null;
}

export function nowDoing(event: Event, before: string): string {
  switch (event.what) {
    case "turn_started": return "You're talking";
    case "thinking": return event.why === "turn" ? "Thinking of an answer" : before;
    case "agent_started": return "Maya is talking";
    case "agent_held": return "Maya stops. Was that an interruption?";
    case "agent_resumed": return "Only a murmur. Maya carries on";
    case "agent_finished": return "Maya is listening";
    case "interrupted": return "Maya gives way";
    case "cut_in": return "Maya cut in on you. She takes it back";
    default: return before;
  }
}

export function addTo(said: Said[], event: Event): Said[] {
  const last = said.findLastIndex((one) => one.who === "agent");
  const change = (changes: Partial<Said>) =>
    said.map((one, index) => (index === last ? { ...one, ...changes } : one));
  switch (event.what) {
    case "agent_started": {
      const next = event.caller ? [...said, { who: "caller" as const, text: event.caller }] : [...said];
      const note = event.gap_ms ? `after ${seconds(event.gap_ms)}` : undefined;
      return [...next, { who: "agent", text: event.agent ?? "", note }];
    }
    case "agent_finished": return change({ text: event.agent ?? "" });
    case "interrupted": return change({ text: event.agent ?? "", note: "you interrupted" });
    case "agent_resumed": return change({ note: "carried on after a murmur" });
    case "cut_in": {
      // The caller wasn't done, so what they had said so far will come again with the rest.
      const kept = said.filter((one, index) => !(index === last - 1 && one.who === "caller"));
      return kept.map((one, index) =>
        index === kept.length - 1 ? { ...one, text: event.heard || one.text, note: "cut in on you", wrong: true } : one,
      );
    }
    default: return said;
  }
}
