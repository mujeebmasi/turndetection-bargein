// The line between this browser and the agent: the microphone goes out, the agent's voice comes in.
import type { Settings } from "../api";
import type { Event } from "./conversation";

const RATE = 8000;

interface Handlers {
  loading: () => void;
  ready: () => void;
  event: (event: Event) => void;
  over: (call: string | null) => void;
  problem: (text: string) => void;
}

export interface BrowserLine {
  hangUp: () => void;
  drop: () => void;
}

/** Ask for the microphone, and connect it to the agent. */
export async function openBrowserLine(settings: Settings, on: Handlers): Promise<BrowserLine> {
  const microphone = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  const context = new AudioContext({ sampleRate: RATE });
  let ended = false;
  const drop = () => {
    ended = true;
    for (const track of microphone.getTracks()) track.stop();
    void context.close().catch(() => {});
    if (socket && socket.readyState <= WebSocket.OPEN) socket.close();
  };
  let socket: WebSocket | null = null;
  try {
    await context.audioWorklet.addModule("/microphone.js");
    const ear = new AudioWorkletNode(context, "microphone", { numberOfOutputs: 0 });
    const voice = new AudioWorkletNode(context, "speaker", { numberOfInputs: 0, outputChannelCount: [1] });
    context.createMediaStreamSource(microphone).connect(ear);
    voice.connect(context.destination);

    socket = new WebSocket(`${location.origin.replace("http", "ws")}/api/talk`);
    socket.binaryType = "arraybuffer";
    let live = false;
    socket.onopen = () => socket!.send(JSON.stringify(settings));
    ear.port.onmessage = ({ data }: MessageEvent<Int16Array>) => {
      if (live && socket!.readyState === WebSocket.OPEN) socket!.send(data.buffer as ArrayBuffer);
    };
    socket.onmessage = ({ data }) => {
      if (data instanceof ArrayBuffer) {
        voice.port.postMessage(new Int16Array(data));
        return;
      }
      const message = JSON.parse(data);
      if (message.type === "loading") on.loading();
      if (message.type === "ready") {
        live = true;
        on.ready();
      }
      if (message.type === "clear") voice.port.postMessage("clear");
      if (message.type === "event") on.event(message);
      if (message.type === "problem") {
        on.problem(message.text);
        drop();
      }
      if (message.type === "over") {
        on.over(message.call);
        drop();
      }
      // Let the last words be heard before the line goes.
      if (message.type === "hang_up") setTimeout(() => socket?.send("bye"), 400);
    };
    socket.onclose = () => {
      if (ended) return;
      on.problem("The line dropped. Is the app still running?");
      drop();
    };
  } catch (error) {
    drop();
    throw error;
  }
  const wire = socket;
  return {
    hangUp: () => {
      if (wire.readyState === WebSocket.OPEN) wire.send("bye");
      else drop();
    },
    drop,
  };
}

/** What went wrong, in words that say what to do about it. */
export function whyNot(error: unknown): string {
  const name = error instanceof DOMException ? error.name : "";
  if (name === "NotAllowedError") return "The microphone is blocked for this page. Allow it in the address bar, then try again.";
  if (name === "NotFoundError") return "There's no microphone on this computer.";
  if (name === "NotSupportedError") return "This browser can't use the microphone at a phone's sample rate. Chrome and Edge can.";
  return `The call couldn't start: ${error instanceof Error ? error.message : error}`;
}
