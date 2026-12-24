"""The `phone` command from beginning to end, with a stand-in for Twilio on this computer."""

import asyncio
import base64
import json
from contextlib import asynccontextmanager
from xml.etree import ElementTree

import numpy as np
import pytest

pytest.importorskip("fastapi")

import websockets
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from helpers import quiet
from test_live import QUESTION, FakeSpeech
from test_tunnel import free_port

from turndetection_bargein.audio import frames, mulaw_encode
from turndetection_bargein.calls import library
from turndetection_bargein.live import phone, tunnel
from turndetection_bargein.live.phone import _answer_calls, _check
from turndetection_bargein.live.tunnel import serving
from turndetection_bargein.live.twilio_account import PhoneProblem, TwilioApi
from turndetection_bargein.settings import Settings

SETTINGS = Settings(smart_turn=False, wait_ms=500)
OURS, THEIRS = "+15550001111", "+12025550123"


class StandIn:
    """Answers the way Twilio's documentation says it does, and plays one short call."""

    def __init__(self, trial: bool = False, outcome: str = "completed", streams: bool = True):
        self.trial, self.outcome, self.streams = trial, outcome, streams
        self.status, self.asked, self.calls = "queued", 0, []
        self.app = FastAPI()
        self.app.middleware("http")(self._keys)
        root = "/2010-04-01/Accounts/AC1"
        self.app.get(f"{root}.json")(self._account)
        self.app.get(f"{root}/IncomingPhoneNumbers.json")(self._numbers)
        self.app.get(f"{root}/OutgoingCallerIds.json")(self._verified)
        self.app.post(f"{root}/Calls.json")(self._call)
        self.app.get(f"{root}/Calls/CA1.json")(self._status)

    async def _keys(self, request: Request, go_on):
        right = "Basic " + base64.b64encode(b"AC1:token").decode()
        if request.headers.get("authorization") != right:
            return JSONResponse({"code": 20003, "message": "Authenticate"}, 401)
        return await go_on(request)

    async def _account(self) -> dict:
        return {"status": "active", "type": "Trial" if self.trial else "Full"}

    async def _numbers(self, PhoneNumber: str) -> dict:
        found = [{"phone_number": OURS}] if PhoneNumber == OURS else []
        return {"incoming_phone_numbers": found}

    async def _verified(self, PhoneNumber: str) -> dict:
        return {"outgoing_caller_ids": []}

    async def _call(self, request: Request) -> dict:
        form = await request.form()
        self.calls.append(dict(form))
        stream = ElementTree.fromstring(form["Twiml"]).find("./Connect/Stream")
        if self.streams:
            self.status = "in-progress"
            self.talking = asyncio.create_task(self._talk(stream.get("url")))
        else:
            self.status = self.outcome
        return {"sid": "CA1"}

    async def _status(self):
        self.asked += 1
        if self.asked == 1:
            return JSONResponse({"message": "try later"}, 503)
        return {"status": self.status}

    async def _talk(self, url: str) -> None:
        async with websockets.connect(url) as socket:
            start = {"streamSid": "MZ1", "callSid": "CA1"}
            await socket.send(json.dumps({"event": "connected"}))
            await socket.send(json.dumps({"event": "start", "start": start}))
            said = frames(np.concatenate([quiet(3000), QUESTION, quiet(3000)]))
            for n, frame in enumerate(said):
                payload = base64.b64encode(mulaw_encode(frame)).decode()
                media = {"track": "inbound", "timestamp": f"{n * 20}", "payload": payload}
                await socket.send(json.dumps({"event": "media", "media": media}))
                await asyncio.sleep(0)
            await socket.send(json.dumps({"event": "stop"}))
        self.status = self.outcome


@pytest.fixture
def ring(monkeypatch, tmp_path):
    """Runs the command against a stand-in."""
    port, theirs = free_port(), free_port()
    monkeypatch.setenv("TURNDETECTION_DATA", str(tmp_path))
    monkeypatch.setenv("TURNDETECTION_PUBLIC_URL", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC1")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "token")
    monkeypatch.setenv("TWILIO_NUMBER", OURS)
    monkeypatch.delenv("TWILIO_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.setattr(TwilioApi, "API", f"http://127.0.0.1:{theirs}/2010-04-01")

    class ReadySpeech(FakeSpeech):
        def __init__(self) -> None:
            super().__init__("where is my parcel")

        async def warm_up(self) -> None:
            pass

    monkeypatch.setattr(phone, "SpeechWorker", ReadySpeech)

    @asynccontextmanager
    async def run(twilio: StandIn):
        async with serving(twilio.app, theirs):
            yield lambda to=THEIRS: _answer_calls(to, port, SETTINGS)

    return run


async def test_a_call_from_beginning_to_end(ring, capsys):
    twilio = StandIn()
    async with ring(twilio) as call:
        await asyncio.wait_for(call("+1 202 555 0123"), timeout=30)
    said = capsys.readouterr().out
    assert [twilio.calls[0][name] for name in ("To", "From")] == [THEIRS, OURS]
    assert "where is my parcel" in said
    assert "exactly the same call" in said
    saved = library.saved_calls()
    assert len(saved) == 1 and saved[0].exact


async def test_a_trial_account_is_warned_and_silence_explained(ring, capsys):
    async with ring(StandIn(trial=True, streams=False)) as call:
        await asyncio.wait_for(call(), timeout=30)
    said = capsys.readouterr().out
    assert "The Stream verb is not available" in said
    assert f"{THEIRS} isn't among the numbers it has verified" in said
    assert "never connected the sound" in said


async def test_nobody_picks_up(ring, capsys):
    async with ring(StandIn(outcome="no-answer", streams=False)) as call:
        await asyncio.wait_for(call(), timeout=30)
    assert "Nobody picked up" in capsys.readouterr().out


async def test_wrong_keys_are_known_before_anything_slow(ring, monkeypatch, capsys):
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "wrong")
    async with ring(StandIn()) as call:
        with pytest.raises(PhoneProblem, match="didn't accept the keys"):
            await call()
    assert "Loading" not in capsys.readouterr().out


async def test_checking_without_calling(ring, monkeypatch, capsys):
    monkeypatch.setattr(tunnel, "NGROK_STATUS", f"http://127.0.0.1:{free_port()}/")
    monkeypatch.setenv("TWILIO_NUMBER", "+15559999999")
    twilio = StandIn()
    async with ring(twilio):
        await _check("+1-202-555-0123", 8090)
    said = capsys.readouterr().out
    assert "Twilio accepts the keys" in said
    assert "+15559999999 isn't one of this account's numbers" in said
    assert "from TURNDETECTION_PUBLIC_URL" in said
    assert not twilio.calls
