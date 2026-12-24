"""The sound of a phone call on Twilio, in both directions.

Twilio connects to our WebSocket and sends the caller's audio as JSON messages, 20 ms at a
time. We send audio back the same way. "clear" throws away what hasn't been played yet, and a
"mark" comes back once the audio sent before it has been played.

https://www.twilio.com/docs/voice/media-streams/websocket-messages
"""

import asyncio
import base64
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import numpy as np

from turndetection_bargein.audio import FRAME, FRAME_MS, SILENCE, frames, mulaw_decode, mulaw_encode

Send = Callable[[str], Awaitable[None]]

CUSHION_MS = 200  # the way to Twilio and back is less steady than a browser next door
LOST_MS = 2000  # a gap in the audio longer than this isn't filled in
HANG_UP_S = 0.8


class TwilioConnection:
    """What the agent does to the call: talk, stop talking, hang up."""

    def __init__(self, stream: str, send: Send, close: Callable[[], Awaitable[None]]) -> None:
        self.stream = stream
        self._send, self._close = send, close
        self._marks: dict[str, float] = {}
        self._count = 0
        self.round_trips_ms: list[float] = []  # there and back, for the first audio of a reply
        self._quiet = True

    async def play(self, audio: list[np.ndarray]) -> None:
        payload = base64.b64encode(mulaw_encode(np.concatenate(audio))).decode()
        await self._message("media", media={"payload": payload})
        if self._quiet:
            # Asks to be told when the first sound of this reply has been played.
            self._quiet = False
            self._count += 1
            name = f"reply-{self._count}"
            self._marks[name] = time.perf_counter() + len(audio) * FRAME_MS / 1000
            await self._message("mark", mark={"name": name})

    async def clear(self) -> None:
        self._quiet = True
        self._marks.clear()  # Twilio sends these back at once, so they'd tell us nothing
        await self._message("clear")

    async def hang_up(self) -> None:
        # The goodbye is still on its way. Closing the socket ends the call.
        await asyncio.sleep(HANG_UP_S)
        await self._close()

    def finished_speaking(self) -> None:
        self._quiet = True

    def mark_came_back(self, name: str) -> None:
        sent = self._marks.pop(name, None)
        if sent is not None:
            self.round_trips_ms.append((time.perf_counter() - sent) * 1000)

    async def _message(self, event: str, **content: object) -> None:
        await self._send(json.dumps({"event": event, "streamSid": self.stream, **content}))


@dataclass
class TwilioReader:
    """Reads Twilio's messages and gives back the caller's audio, without gaps.

    The audio is the engine's clock, so a lost message would make the clock run late. Twilio
    says when each piece belongs, and silence takes the place of whatever is missing.
    """

    stream: str = ""
    call: str = ""
    ended: bool = False
    marks: list[str] = field(default_factory=list)
    _first_ms: float | None = None
    _given: int = 0
    _rest: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int16))

    def read(self, message: str) -> list[np.ndarray]:
        content = json.loads(message)
        event = content.get("event")
        if event == "start":
            self.stream = content["start"]["streamSid"]
            self.call = content["start"].get("callSid", "")
        elif event == "stop":
            self.ended = True
        elif event == "mark":
            self.marks.append(content["mark"]["name"])
        elif event == "media" and content["media"].get("track", "inbound") == "inbound":
            return self._audio(content["media"])
        return []

    def _audio(self, media: dict) -> list[np.ndarray]:
        at_ms = float(media.get("timestamp", 0))
        if self._first_ms is None:
            self._first_ms = at_ms
        due_ms = self._given * FRAME_MS + len(self._rest) / 8
        missing = round((at_ms - self._first_ms - due_ms) / FRAME_MS)
        found = [SILENCE] * missing if 0 < missing <= LOST_MS / FRAME_MS else []
        audio = np.concatenate([self._rest, mulaw_decode(base64.b64decode(media["payload"]))])
        whole = len(audio) // FRAME * FRAME
        self._rest = audio[whole:]
        found += frames(audio[:whole])
        self._given += len(found)
        return found
