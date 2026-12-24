"""The `rehearse` command: one of the built-in callers rings the live agent, without a phone.

It talks to the same socket Twilio would, in Twilio's own messages and in real time, and it
knows nothing but what it hears. So everything a phone call needs is tried out: the models
keeping up, the interruptions, the timing.
"""

import asyncio
import base64
import contextlib
import json
import secrets
from collections import deque
from dataclasses import dataclass, replace

import numpy as np
import websockets

from turndetection_bargein.audio import (
    FRAME,
    FRAME_MS,
    SILENCE,
    mulaw_decode,
    mulaw_encode,
    over_the_phone,
    write_wav,
)
from turndetection_bargein.calls import library
from turndetection_bargein.calls.call_plan import CallPlan
from turndetection_bargein.live.call_handler import CallHandler
from turndetection_bargein.live.live_call import LiveCall
from turndetection_bargein.live.phone import conversation, phone_app, summary
from turndetection_bargein.live.speech_worker import SpeechWorker
from turndetection_bargein.live.tunnel import public_address, serving
from turndetection_bargein.live.twilio_stream import TwilioConnection
from turndetection_bargein.replays.simulated_caller import SimulatedCaller, SpokenLine
from turndetection_bargein.settings import Settings

ENDED_MS = 300  # nothing to play for this long: the agent has finished
GAVE_UP_MS = 1500  # it stopped for a sound and didn't carry on: it's listening


@dataclass
class RobotHeard:
    """What the call was like at the caller's end."""

    caller: np.ndarray
    agent: np.ndarray
    spoken: list[SpokenLine]
    late_ms: float  # the worst the robot itself fell behind real time


class RobotCaller:
    def __init__(self, plan: CallPlan) -> None:
        # Its cue is the end of what the agent says, whenever that is, so it can't answer early.
        lines = [
            replace(line, delay_ms=max(line.delay_ms, 100)) if line.kind == "turn" else line
            for line in plan.lines
        ]
        self.caller = SimulatedCaller(replace(plan, lines=lines))
        self._ear: deque[np.ndarray | str] = deque()  # audio to play, and marks in between
        self._speaking = self._stopped = False
        self._silent_ms = 0.0

    async def ring(self, address: str, longest_s: float = 150) -> RobotHeard:
        said, heard = [], []
        late = 0.0
        async with websockets.connect(address, max_size=None) as socket:
            await self._introduce(socket)
            listening = asyncio.create_task(self._listen(socket))
            clock = asyncio.get_running_loop().time
            began = clock()
            try:
                while not self.caller.finished and len(said) * FRAME_MS < longest_s * 1000:
                    due = began + (len(said) + 1) * FRAME_MS / 1000
                    await asyncio.sleep(max(0.0, due - clock()))
                    late = max(late, (clock() - due) * 1000)
                    now = len(said) * FRAME_MS
                    audio, marks = self._play(now)
                    frame = over_the_phone(self.caller.step(now, audio is None))
                    heard.append(SILENCE if audio is None else audio)
                    said.append(frame)
                    for name in marks:
                        await self._send(socket, "mark", mark={"name": name})
                    await self._send(socket, "media", media=_media(frame, now, len(said)))
                await self._send(socket, "stop", stop={"callSid": "CArobot"})
            except websockets.ConnectionClosed:
                pass  # the agent hung up
            listening.cancel()
        return RobotHeard(np.concatenate(said), np.concatenate(heard), self.caller.spoken, late)

    async def _introduce(self, socket) -> None:
        await socket.send(json.dumps({"event": "connected", "protocol": "Call"}))
        start = {"streamSid": "MZrobot", "callSid": "CArobot", "tracks": ["inbound"]}
        await self._send(socket, "start", start=start)

    async def _listen(self, socket) -> None:
        with contextlib.suppress(websockets.ConnectionClosed):
            async for message in socket:
                content = json.loads(message)
                if content["event"] == "media":
                    audio = mulaw_decode(base64.b64decode(content["media"]["payload"]))
                    self._ear.extend(audio.reshape(-1, FRAME))
                elif content["event"] == "mark":
                    self._ear.append(content["mark"]["name"])
                elif content["event"] == "clear":
                    self._ear.clear()
                    self._stopped = True

    def _play(self, now: float) -> tuple[np.ndarray | None, list[str]]:
        """The next 20 ms from the agent, or None. Tells the caller when it starts and stops."""
        marks = []
        while self._ear and isinstance(self._ear[0], str):
            marks.append(self._ear.popleft())
        audio = self._ear.popleft() if self._ear else None
        if audio is not None:
            if not self._speaking:
                self.caller.agent_started(now)
            self._speaking, self._stopped, self._silent_ms = True, False, 0.0
        elif self._speaking:
            self._silent_ms += FRAME_MS
            if self._silent_ms >= (GAVE_UP_MS if self._stopped else ENDED_MS):
                self.caller.agent_stopped(now, finished=not self._stopped)
                self._speaking = False
        return audio, marks

    async def _send(self, socket, event: str, **content: object) -> None:
        await socket.send(json.dumps({"event": event, "streamSid": "MZrobot", **content}))


def _media(frame: np.ndarray, now: float, chunk: int) -> dict:
    payload = base64.b64encode(mulaw_encode(frame)).decode()
    return {"track": "inbound", "chunk": f"{chunk}", "timestamp": f"{now:.0f}", "payload": payload}


# ------------------------------------------------------------------ the command


def rehearse(names: list[str], port: int, settings: Settings, tunnel: bool, out: str) -> None:
    asyncio.run(_rehearse(names, port, settings, tunnel, out))


async def _rehearse(
    names: list[str], port: int, settings: Settings, tunnel: bool, out: str
) -> None:
    print("Loading the voice and the speech-to-text...")
    handler = CallHandler(SpeechWorker())
    await handler.speech.warm_up()

    def on_done(call: LiveCall, line: TwilioConnection, saved: library.SavedCall | None) -> None:
        print(f"\n{conversation(call)}\n{summary(call, line, saved)}")
        done.put_nowait(None)

    done: asyncio.Queue[None] = asyncio.Queue()
    secret = secrets.token_urlsafe(24)
    app = phone_app(handler, settings, secret, on_done)
    async with serving(app, port):
        way_in = public_address(port, app.state.proof) if tunnel else _here(port)
        async with way_in as address:
            socket = f"ws{address.removeprefix('http')}/call/{secret}"
            robots = [RobotCaller(library.load_call(name)) for name in names]
            print(f"{len(robots)} calling, in real time...")
            heard = await asyncio.gather(*[robot.ring(socket) for robot in robots])
            for _ in robots:
                await asyncio.wait_for(done.get(), timeout=60)
    for name, call in zip(names, heard, strict=True):
        print(f"{name}: the robot was never more than {call.late_ms:.0f} ms late")
        if out:
            write_wav(f"{out}/{name}.wav", call.caller, call.agent)


@contextlib.asynccontextmanager
async def _here(port: int):
    yield f"http://127.0.0.1:{port}"
