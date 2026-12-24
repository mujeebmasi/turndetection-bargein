"""The dashboard's server, asked for things the way its page asks."""

import json
import math

import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from helpers import quiet, voice
from starlette.websockets import WebSocketDisconnect

from turndetection_bargein.audio import read_wav, write_wav
from turndetection_bargein.calls import library
from turndetection_bargein.calls.caller_script import CALLERS_FOLDER, load_caller
from turndetection_bargein.dashboard import talk_routes
from turndetection_bargein.dashboard.requests import SettingsRequest
from turndetection_bargein.dashboard.server import create_app
from turndetection_bargein.replays.replay import replay
from turndetection_bargein.replays.workers import _fingerprint
from turndetection_bargein.settings import COMMON_SETTINGS, Settings
from turndetection_bargein.turn_taking.models import KEPT_SCORES

OURS = {"x-from-our-page": "1"}
TALK = "ws://localhost:8080/api/talk"


@pytest.fixture
def page(tmp_path, monkeypatch):
    monkeypatch.setenv("TURNDETECTION_DATA", str(tmp_path))
    with TestClient(create_app(), "http://localhost:8080", headers=OURS) as client:
        yield client


def recording(tmp_path):
    result = replay(load_caller(CALLERS_FOLDER / "cuts-in.yaml"), Settings(smart_turn=False))
    path = tmp_path / "from vapi.wav"
    write_wav(path, result.caller, result.agent)
    return path


def test_a_built_in_caller_before_and_after(page):
    callers = page.get("/api/calls").json()["callers"]
    assert len(callers) == 10
    before = page.get("/api/calls/thinks-aloud").json()["before"]
    patient = {"smart_turn": False, "wait_ms": 1600}
    after = page.post("/api/calls/thinks-aloud/replay", json={"settings": patient}).json()
    assert before["score"]["cut_offs"] > after["score"]["cut_offs"] == 0
    assert after["score"]["gap_ms"] > before["score"]["gap_ms"]
    caller, _ = read_wav(page.get(after["sound"]).content)
    assert len(caller) == after["length_ms"] * 8
    assert len(after["peaks"]["agent"]) == math.ceil(after["length_ms"] / 40)


def test_what_the_slider_promises_is_what_the_replay_does(page):
    """The red ticks are pauses the agent would cut into. The replay has to agree."""
    call = page.get("/api/calls/thinks-aloud").json()
    found = page.get("/api/calls/thinks-aloud/pauses").json()
    written = [part["pause_ms"] for line in call["lines"] for part in line["parts"]]
    assert len(found["pauses"]) == sum(ms > 0 for ms in written) == 7
    assert len(found["ends"]) == len(call["lines"]) == 5
    assert call["lines"][0]["parts"][0] == {"text": "Hello, I was, um,", "pause_ms": 900}
    for wait in (500, 1100, 1700):  # not within blind_ms of a pause, where it may be too careful
        starts = max(wait, found["listen_ms"] + found["think_ms"])
        cut = {p["line"] for p in found["pauses"] if p["ms"] + found["blind_ms"] > starts}
        timer = {"smart_turn": False, "wait_ms": wait}
        after = page.post("/api/calls/thinks-aloud/replay", json={"settings": timer}).json()
        assert after["score"]["cut_offs"] == len(cut), wait


@pytest.mark.parametrize("id", ["thinks-aloud", "number-with-gaps", "gives-an-address"])
def test_every_cut_in_belongs_to_a_pause(page, id):
    """Once the replay is back, the page colours the ticks by what happened, not by forecast."""
    found = page.get(f"/api/calls/{id}/pauses").json()
    timer = {"smart_turn": False, "wait_ms": 800}
    after = page.post(f"/api/calls/{id}/replay", json={"settings": timer}).json()
    cut_ins = [block["start_ms"] for block in after["agent"] if block["kind"] == "cut-in"]
    said = {block["line"]: block["start_ms"] for block in after["caller"] if block["line"] >= 0}
    matched = []
    for pause in found["pauses"]:
        begins = said[pause["line"]] + pause["at_ms"]
        ends = begins + pause["ms"] + 2 * found["blind_ms"]
        matched += [at for at in cut_ins if begins < at < ends]
    assert cut_ins and matched == cut_ins, "each one once, and none left over"


def test_sounds_over_the_agent_are_told_apart(page):
    murmurs = page.get("/api/calls/says-mm-hm/pauses").json()["over"]
    assert [sound["kind"] for sound in murmurs] == ["backchannel"] * 5
    interruptions = page.get("/api/calls/cuts-in/pauses").json()["over"]
    assert [sound["kind"] for sound in interruptions] == ["interruption"] * 2
    longest = max(sound["length_ms"] for sound in murmurs)
    assert longest < min(sound["length_ms"] for sound in interruptions)


def test_a_recording_goes_in_is_changed_and_goes_away(page, tmp_path):
    with recording(tmp_path).open("rb") as file:
        found = page.post("/api/calls", files={"file": file}, data={"their_wait_ms": "700"})
    id = found.json()["id"]
    call = page.get(f"/api/calls/{id}").json()
    assert (call["name"], call["source"]) == ("from vapi", "recording")
    assert call["start"]["wait_ms"] == call["their_wait_ms"] == 700
    assert call["before"]["score"]["stop_ms"] is not None
    assert page.get(call["before"]["sound"]).content[:4] == b"RIFF"
    page.patch(f"/api/calls/{id}", json={"name": "Tuesday"})
    assert page.get("/api/calls").json()["yours"][0]["name"] == "Tuesday"
    page.delete(f"/api/calls/{id}")
    assert page.get("/api/calls").json()["yours"] == []
    assert page.get(f"/api/calls/{id}").status_code == 404


def test_what_cannot_be_used_is_refused_with_a_reason(page, tmp_path):
    write_wav(tmp_path / "mono.wav", voice(2000))
    with (tmp_path / "mono.wav").open("rb") as file:
        answer = page.post("/api/calls", files={"file": file})
    assert answer.status_code == 422 and "separate" in answer.json()["detail"]
    bad = {"settings": {"wait_ms": 50}}
    answer = page.post("/api/calls/thinks-aloud/replay", json=bad)
    assert answer.status_code == 422 and "between 200" in answer.json()["detail"]
    assert page.get("/api/calls/..%2F..%2Fsecret").status_code == 404


def test_other_websites_are_kept_out(page):
    assert page.get("/api/calls", headers={"host": "evil.example"}).status_code == 403
    page.headers.pop("x-from-our-page")
    assert page.post("/api/export", json={}).status_code == 403
    elsewhere = {"origin": "https://evil.example"}
    with pytest.raises(WebSocketDisconnect), page.websocket_connect(TALK, headers=elsewhere):
        pass


def test_tuning_and_checking(page):
    found = page.post("/api/tune", json={}).json()
    assert (found["calls"], found["turns"]) == (10, 46)
    assert found["common"]["settings"]["wait_ms"] == COMMON_SETTINGS.wait_ms == 500
    gaps = [point["gap_ms"] for point in found["timer"]]
    shares = [point["cut_off_share"] for point in found["timer"]]
    assert gaps == sorted(gaps) and shares == sorted(shares, reverse=True)
    chosen = found["timer"][-1]["settings"]
    settings = {key: chosen[key] for key in SettingsRequest.model_fields}
    some = ["thinks-aloud", "one-word-answers", "cuts-in"]
    checked = page.post(
        "/api/tune/check", json={"calls": some, "settings": settings, "accept": 0.05}
    ).json()
    assert checked["replayed"] == {"cut_offs": 0, "turns": 15}
    assert checked["unseen"]["gap_ms"] > 0


def test_the_shipped_listening_is_up_to_date():

    folder = CALLERS_FOLDER / "heard"
    wanted = {f"{_fingerprint(library.load_call(id))}.json" for id in library.built_in_ids()}
    assert {path.name for path in folder.glob("*.json")} == wanted | {KEPT_SCORES.name}


def test_talking_from_a_browser(page, monkeypatch):
    from test_live import QUESTION, FakeSpeech

    async def fake() -> FakeSpeech:
        return FakeSpeech("where is my parcel")

    monkeypatch.setattr(talk_routes, "load_speech", fake)
    with page.websocket_connect(TALK, headers={"origin": "http://localhost:8080"}) as socket:
        socket.send_text(json.dumps({"smart_turn": False, "wait_ms": 500}))
        assert socket.receive_json()["type"] == "loading"
        assert socket.receive_json()["type"] == "ready"
        audio = np.concatenate([quiet(4000), QUESTION, quiet(4000)])
        for at in range(0, len(audio), 333):  # a browser's pieces don't match our frames
            socket.send_bytes(audio[at : at + 333].astype("<i2").tobytes())
        socket.send_text("hang up")
        events, heard = [], 0
        while True:
            message = socket.receive()
            if message.get("bytes"):
                heard += len(message["bytes"])
                continue
            content = json.loads(message["text"])
            if content["type"] == "over":
                break
            events.append(content)
    said = [event["caller"] for event in events if "caller" in event]
    assert said == ["where is my parcel"] and heard > 16_000
    call = page.get(f"/api/calls/{content['call']}").json()
    assert call["exact"] and call["source"] == "live"
    assert [block["text"] for block in call["before"]["caller"]] == ["where is my parcel"]
