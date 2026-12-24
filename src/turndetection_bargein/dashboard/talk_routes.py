"""What the Talk page asks: is everything here for a live call, and then the call itself.

The call runs over a WebSocket: the browser sends what the microphone hears, and gets back the
agent's voice and the engine's notes about what's going on.
"""

import asyncio
import json
import os
import shutil

import numpy as np
from fastapi import FastAPI, WebSocket
from starlette.websockets import WebSocketDisconnect, WebSocketState

from turndetection_bargein import how_to, speech
from turndetection_bargein.audio import FRAME
from turndetection_bargein.dashboard.requests import SettingsRequest, is_local
from turndetection_bargein.live.call_handler import CallHandler, brain_from_environment
from turndetection_bargein.live.live_call import LiveCall
from turndetection_bargein.live.speech_worker import SpeechWorker
from turndetection_bargein.live.twilio_account import PhoneProblem, TwilioAccount
from turndetection_bargein.settings import Settings, SettingsError
from turndetection_bargein.turn_taking.messages import Event


def add_talk_routes(app: FastAPI) -> None:
    app.state.speech = None  # the speech models, loaded by the first call

    @app.get("/api/talk")
    def ready() -> dict:
        """What's there for live calls, and what's missing."""
        try:
            TwilioAccount.from_environment()
            twilio = ""
        except PhoneProblem as problem:
            twilio = str(problem)
        return {
            "speech": speech.installed(speech.TRANSCRIBER) and speech.installed(speech.KRISTIN),
            "brain": brain_from_environment().name,
            "command": how_to("").strip(),
            "twilio_missing": twilio,
            "tunnel": bool(
                os.environ.get("TURNDETECTION_PUBLIC_URL")
                or shutil.which("cloudflared")
                or shutil.which("ngrok")
            ),
        }

    @app.websocket("/api/talk")
    async def talk(socket: WebSocket) -> None:
        origin = socket.headers.get("origin", "")
        if not is_local(socket.headers.get("host", "")) or not is_local(origin.split("//")[-1]):
            await socket.close(code=4403)
            return
        await socket.accept()
        try:
            knobs = SettingsRequest(**json.loads(await socket.receive_text()))
            settings = knobs.settings()
            if app.state.speech is None:
                await socket.send_json({"type": "loading"})
                app.state.speech = await load_speech()
            await run_call(socket, CallHandler(app.state.speech), settings)
        except (SettingsError, speech.ModelMissing) as problem:
            await socket.send_json({"type": "problem", "text": str(problem)})
            await socket.close()
        except WebSocketDisconnect:
            pass


# ------------------------------------------------------------------ the call


class BrowserConnection:
    def __init__(self, socket: WebSocket) -> None:
        self.socket = socket

    async def play(self, frames: list[np.ndarray]) -> None:
        await self.socket.send_bytes(np.concatenate(frames).tobytes())

    async def clear(self) -> None:
        await self.socket.send_json({"type": "clear"})

    async def hang_up(self) -> None:
        await self.socket.send_json({"type": "hang_up"})


async def load_speech() -> SpeechWorker:
    loaded = await asyncio.to_thread(SpeechWorker)
    await loaded.warm_up()
    return loaded


async def run_call(socket: WebSocket, handler: CallHandler, settings: Settings) -> None:
    call: LiveCall

    async def on_event(event: Event) -> None:
        shown = {"type": "event", "at_ms": event.at_ms, "what": event.what, **event.detail}
        said = call.engine.history
        if event.what == "agent_started":
            if event.detail["why"] == "turn":
                shown["caller"] = said[-1].text
            if call.engine.reply:
                shown["agent"] = " ".join(piece.text for piece in call.engine.reply.playback.pieces)
        elif event.what in ("agent_finished", "interrupted"):
            shown["agent"] = next((s.text for s in reversed(said) if s.who == "agent"), "")
        await socket.send_json(shown)

    call = handler.pick_up(BrowserConnection(socket), settings, on_event=on_event)
    await socket.send_json({"type": "ready"})
    rest = np.zeros(0, dtype=np.int16)
    try:
        while not call.over.is_set():
            message = await socket.receive()
            if message["type"] == "websocket.disconnect" or message.get("text"):
                break  # the page was closed, or its "Hang up" was pressed
            audio = np.concatenate([rest, np.frombuffer(message["bytes"], dtype="<i2")])
            whole = len(audio) // FRAME * FRAME
            rest = audio[whole:]
            for frame in audio[:whole].reshape(-1, FRAME):
                await call.hear(frame)
    except (WebSocketDisconnect, RuntimeError):
        pass
    saved = await handler.put_down(call)
    if socket.client_state is WebSocketState.CONNECTED:
        await socket.send_json({"type": "over", "call": saved.id if saved else None})
        await socket.close()
