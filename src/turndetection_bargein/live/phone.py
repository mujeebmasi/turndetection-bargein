"""The `phone` command: the agent on a real phone line.

    your phone  <->  Twilio  <->  a tunnel  <->  this computer

Twilio needs an address it can reach, so a tunnel lends this computer one for as long as the
command runs. Behind it is only the small server below, never the dashboard, and its address
has a long random part that only Twilio is told.
"""

import asyncio
import contextlib
import secrets
from collections.abc import Callable

from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect

from turndetection_bargein import how_to, speech
from turndetection_bargein.calls import library
from turndetection_bargein.live.call_handler import CallHandler, brain_from_environment
from turndetection_bargein.live.live_call import LiveCall
from turndetection_bargein.live.save_call import as_replay
from turndetection_bargein.live.speech_worker import SpeechWorker
from turndetection_bargein.live.tunnel import how_twilio_gets_here, public_address, serving
from turndetection_bargein.live.twilio_account import (
    PhoneProblem,
    TwilioAccount,
    TwilioApi,
    phone_number,
)
from turndetection_bargein.live.twilio_stream import CUSHION_MS, TwilioConnection, TwilioReader
from turndetection_bargein.replays.timeline import transcript
from turndetection_bargein.settings import Settings
from turndetection_bargein.turn_taking.messages import Event

Done = Callable[[LiveCall, TwilioConnection, library.SavedCall | None], None]


def phone_app(handler: CallHandler, settings: Settings, secret: str, on_done: Done) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.proof = secrets.token_hex(8)
    app.state.connected = asyncio.Event()

    @app.get("/")
    async def open_for_calls() -> dict:
        return {"app": f"the line is open ({app.state.proof})"}

    @app.post(f"/answer/{secret}")
    async def answer() -> Response:
        """For calls coming in: tells Twilio to connect them to the socket below."""
        stream = f'<Stream url="{_socket(app.state.address, secret)}"/>'
        return Response(f"<Response><Connect>{stream}</Connect></Response>", media_type="text/xml")

    @app.websocket(f"/call/{secret}")
    async def call(socket: WebSocket) -> None:
        await socket.accept()
        await _answer_call(socket, handler, settings, on_done)

    return app


def _socket(address: str, secret: str) -> str:
    return f"ws{address.removeprefix('http')}/call/{secret}"


async def _answer_call(
    socket: WebSocket, handler: CallHandler, settings: Settings, on_done: Done
) -> None:
    incoming = TwilioReader()
    call: LiveCall | None = None
    line: TwilioConnection | None = None

    async def on_event(event: Event) -> None:
        if event.what in ("agent_finished", "interrupted", "cut_in"):
            line.finished_speaking()

    try:
        while not incoming.ended and not (call and call.over.is_set()):
            audio = incoming.read(await socket.receive_text())
            if incoming.stream and call is None:
                socket.app.state.connected.set()
                line = TwilioConnection(incoming.stream, socket.send_text, socket.close)
                call = handler.pick_up(line, settings, cushion_ms=CUSHION_MS, on_event=on_event)
            for frame in audio:
                await call.hear(frame)
            while incoming.marks:
                line.mark_came_back(incoming.marks.pop(0))
    except (WebSocketDisconnect, RuntimeError):
        pass  # they hung up
    if call and line:
        on_done(call, line, await handler.put_down(call))


# ------------------------------------------------------------------ the command


# How Twilio says that a call never got anywhere.
_NO_CALL = {
    "busy": "The line was busy, or the call was turned down.",
    "no-answer": "Nobody picked up.",
    "canceled": "The call was canceled.",
    "failed": "Twilio couldn't connect the call. Its console says why: Monitor > Logs > Calls.",
}
_NO_SOUND = (
    "Somebody picked up, but Twilio never connected the sound to this app. If a voice said that "
    "something isn't available on trial accounts, the account has to be upgraded first. If not, "
    "Twilio's console says why: Monitor > Logs > Errors."
)


def check(call: str | None, port: int) -> None:
    asyncio.run(_check(call, port))


async def _check(to: str | None, port: int) -> None:
    """Everything a call needs, looked at one by one. Rings nobody and costs nothing."""
    account = TwilioAccount.from_environment()
    warnings = await _warnings(account, phone_number(to, "The number to ring") if to else None)
    print(f"Twilio accepts the keys. The agent will ring from {account.number}.")
    print(*warnings, sep="\n", end="\n" if warnings else "")
    print(await how_twilio_gets_here(port))
    here = speech.installed(speech.TRANSCRIBER) and speech.installed(speech.KRISTIN)
    print("The speech models are here." if here else f"No speech models. Run: {how_to('setup')}")
    print(f"The agent thinks with: {brain_from_environment().name}")
    print(f"\nTo be rung:  {how_to('phone --call')} {to or '+91XXXXXXXXXX'}")


async def _warnings(account: TwilioAccount, to: str | None) -> list[str]:
    phone = TwilioApi(account)
    try:
        return await phone.check(to)
    finally:
        await phone.close()


def answer_calls(call: str | None, port: int, settings: Settings) -> None:
    asyncio.run(_answer_calls(call, port, settings))


async def _answer_calls(to: str | None, port: int, settings: Settings) -> None:
    account = None
    if to:
        # Before anything slow, so that a wrong key is known at once.
        account, to = TwilioAccount.from_environment(), phone_number(to, "The number to ring")
        for warning in await _warnings(account, to):
            print(warning)
    print("Loading the voice and the speech-to-text...")
    handler = CallHandler(SpeechWorker())
    await handler.speech.warm_up()
    over = asyncio.Event()

    def on_done(call: LiveCall, line: TwilioConnection, saved: library.SavedCall | None) -> None:
        print(f"\n{conversation(call)}\n{summary(call, line, saved)}")
        over.set()

    secret = secrets.token_urlsafe(24)
    app = phone_app(handler, settings, secret, on_done)
    print(f"The agent thinks with: {handler.brain.name}")
    print("Opening a way in for Twilio...")
    async with serving(app, port), public_address(port, app.state.proof) as address:
        app.state.address = address
        if account and to:
            stream = _socket(address, secret)
            await _ring(account, to, stream, app.state.connected, over)
            return
        print("\nIn Twilio's console, open your number, and under 'A call comes in' choose")
        print(f"Webhook, POST, and this address:\n\n  {address}/answer/{secret}\n")
        print("Then ring the number. Ctrl+C stops. Put the old address back afterwards.")
        while True:
            await over.wait()
            over.clear()


async def _ring(
    account: TwilioAccount, to: str, stream: str, connected: asyncio.Event, over: asyncio.Event
) -> None:
    phone = TwilioApi(account)
    try:
        call = await phone.call(to, stream)
        print(f"Ringing {to}. Ctrl+C hangs up.")
        try:
            print(await _follow(phone, call, connected, over))
        except asyncio.CancelledError:
            await phone.end(call)
            raise
    finally:
        await phone.close()


async def _follow(
    phone: TwilioApi, call: str, connected: asyncio.Event, over: asyncio.Event
) -> str:
    """Waits until the call is over, and says how it ended if there's nothing else to show."""
    while not over.is_set():
        status = ""
        with contextlib.suppress(PhoneProblem):  # one failed question doesn't end a call
            status = await phone.status(call)
        if status in _NO_CALL:
            return _NO_CALL[status]
        if status == "completed" and not connected.is_set():
            return _NO_SOUND
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(over.wait(), timeout=2)
    return ""


def conversation(call: LiveCall) -> str:
    return transcript(as_replay(call.call_log, call.engine, call.caller_ear.heard(), ""))


def summary(call: LiveCall, line: TwilioConnection | None, saved: library.SavedCall | None) -> str:
    gaps = as_replay(call.call_log, call.engine, call.caller_ear.heard(), "").score.gaps_ms
    parts = [f"\nThe call lasted {call.length_ms / 1000:.0f} s."]
    if gaps:
        parts.append(f"{len(gaps)} replies, {sum(gaps) / len(gaps):.0f} ms after the caller.")
    if line and line.round_trips_ms:
        trips = sorted(line.round_trips_ms)
        parts.append(f"The way to the phone and back adds {trips[len(trips) // 2]:.0f} ms.")
    if saved:
        same = "gave exactly the same call" if saved.exact else "DID NOT give the same call"
        parts.append(f"Running it again from its log {same}.")
        parts.append(f"\nSaved as {saved.id}\nHear it with other settings:  {how_to('serve')}")
    return " ".join(parts)
