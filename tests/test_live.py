"""Live calls, with made-up speech in place of the models. The clock is real only where a
test is about time; everywhere else frames go in as fast as they can."""

import asyncio
import base64
import json

import numpy as np
import pytest

pytest.importorskip("fastapi")

from helpers import quiet, voice

from turndetection_bargein.audio import FRAME, SILENCE, frames, mulaw_encode
from turndetection_bargein.calls import library
from turndetection_bargein.calls.caller_script import CALLERS_FOLDER, load_caller
from turndetection_bargein.live.brain import EndCall
from turndetection_bargein.live.live_call import LiveCall
from turndetection_bargein.live.rule_brain import RuleBrain, digits_in
from turndetection_bargein.live.save_call import as_replay
from turndetection_bargein.live.twilio_account import PhoneProblem, TwilioAccount, TwilioApi
from turndetection_bargein.live.twilio_stream import TwilioConnection, TwilioReader
from turndetection_bargein.replays.replay import replay
from turndetection_bargein.settings import Settings
from turndetection_bargein.turn_taking.messages import Said

TIMER = Settings(smart_turn=False, wait_ms=500)


def real_voice(caller: str, line: int) -> np.ndarray:
    return load_caller(CALLERS_FOLDER / f"{caller}.yaml").lines[line].audio


HELLO, QUESTION = real_voice("one-word-answers", 1), real_voice("number-with-gaps", 0)


class FakeSpeech:
    """Speech-to-text that says what it's told to, and a voice that hums."""

    def __init__(self, *words: str) -> None:
        self.words = list(words)
        self.heard: list[np.ndarray] = []

    async def hear(self, audio: np.ndarray) -> str:
        self.heard.append(audio)
        await asyncio.sleep(0)
        return self.words[min(len(self.heard), len(self.words)) - 1] if self.words else "hello"

    async def say(self, text: str) -> np.ndarray:
        await asyncio.sleep(0)
        return voice(60 * len(text), seed=len(text))


class FakeLine:
    def __init__(self) -> None:
        self.played: list[np.ndarray] = []
        self.cleared = 0
        self.closed = False

    async def play(self, frames: list[np.ndarray]) -> None:
        self.played += frames

    async def clear(self) -> None:
        self.cleared += 1

    async def hang_up(self) -> None:
        self.closed = True


class Parrot:
    name = "parrot"

    def __init__(self, *replies) -> None:
        self.replies = list(replies)
        self.asked: list[tuple[list[Said], str]] = []

    async def reply(self, history, caller):
        self.asked.append((list(history), caller))
        for part in self.replies.pop(0) if self.replies else ["I see."]:
            if isinstance(part, Exception):
                raise part
            yield part


async def run(call: LiveCall, *audio: np.ndarray) -> LiveCall:
    for frame in frames(np.concatenate(audio)):
        await call.hear(frame)
        for _ in range(4):  # let the work beside the call get on
            await asyncio.sleep(0)
    return call


def names(call: LiveCall) -> list[str]:
    return [event.what for event in call.engine.events]


async def talk(*audio, settings=TIMER, speech=None, brain=None) -> LiveCall:
    call = LiveCall(settings, brain or Parrot(), speech or FakeSpeech(), FakeLine())
    return await run(call, *audio)


# ------------------------------------------------------------------ a whole call


async def test_a_question_is_heard_answered_and_remembered():
    brain = Parrot(["It's on its way.", "Anything else?"])
    call = await talk(quiet(4000), QUESTION, quiet(4000), brain=brain, speech=FakeSpeech("Where?"))
    said = [(line.who, line.text) for line in call.engine.history]
    assert said == [
        ("agent", "Swift Parcel, this is Maya. How can I help?"),
        ("caller", "Where?"),
        ("agent", "It's on its way. Anything else?"),
    ]
    history, words = brain.asked[-1]
    assert words == "Where?" and [line.who for line in history] == ["agent"]


async def test_running_it_again_gives_the_very_same_call():
    brain = Parrot(["One moment, let me look that up for you, it won't take long."], ["Sure."])
    speech = FakeSpeech("where is it", "no wait")
    call = await talk(
        quiet(4000), QUESTION, quiet(1500), QUESTION, quiet(3000), HELLO, quiet(3000),
        brain=brain, speech=speech,
    )  # fmt: skip
    assert "interrupted" in names(call)
    assert call.repeats_exactly()
    call.call_log.messages.pop()
    assert not call.repeats_exactly(), "and it notices when something is different"


async def test_interrupting_empties_the_line():
    call = await talk(quiet(1000), QUESTION, quiet(500))
    assert call.line.cleared == 1
    heard = call.caller_ear.heard()
    played = np.concatenate(call.line.played)
    assert len(played) >= np.count_nonzero(heard) and "interrupted" in names(call)


async def test_a_brain_that_breaks_does_not_break_the_call():
    brain = Parrot([RuntimeError("no network")], ["Better now."])
    call = await talk(quiet(4000), QUESTION, quiet(2000), QUESTION, quiet(3000), brain=brain)
    assert "no_answer" in names(call)
    assert call.engine.history[-1].text == "Better now."


async def test_a_cough_is_not_answered():
    call = await talk(quiet(4000), HELLO, quiet(3000), speech=FakeSpeech(""))
    assert [line.who for line in call.engine.history] == ["agent", "caller"]
    assert "nothing_to_say" in names(call)


async def test_saying_goodbye_ends_the_call():
    brain = Parrot(["Goodbye!", EndCall()])
    call = await talk(quiet(4000), HELLO, quiet(3000), brain=brain)
    assert call.over.is_set() and call.line.closed


async def test_silence_gets_a_question_and_then_the_end():
    call = await talk(quiet(45_000))
    asked = [line.text for line in call.engine.history]
    assert asked[1:] == ["Are you still there?"] * 2 and call.line.closed


# ------------------------------------------------------------------ keeping it


async def test_a_live_call_becomes_a_plan_that_gives_the_same_call_again(tmp_path, monkeypatch):
    monkeypatch.setenv("TURNDETECTION_DATA", str(tmp_path))
    brain = Parrot(["It should reach you tomorrow morning."], ["All right then."])
    speech = FakeSpeech("where is it", "thanks")
    call = await talk(
        quiet(4000), QUESTION, quiet(5000), HELLO, quiet(3000), brain=brain, speech=speech
    )
    was = as_replay(call.call_log, call.engine, call.caller_ear.heard(), "mine")
    assert [line.kind for line in was.plan.lines] == ["turn", "turn"]
    assert was.plan.lines[0].text == "where is it"
    again = replay(was.plan, TIMER)
    assert [said.text for said in again.history] == [said.text for said in was.history]
    for before, after in zip(was.score.gaps_ms, again.score.gaps_ms, strict=True):
        assert abs(before - after) <= 40

    saved = library.add_live_call("Mine", was, exact=True)
    kept = library.load_call(saved.id)
    assert kept.name == "Mine" and kept.lines[1].reply[0].text == "All right then."
    assert library.original_timeline(saved.id)["score"]["turns"] == 2
    assert library.details(saved.id).settings["wait_ms"] == 500


async def test_an_interruption_is_kept_as_one_with_the_words_nobody_heard(tmp_path):
    long = "I can tell you all about our opening hours, which are quite long, on most days."
    call = await talk(
        quiet(4000), HELLO, quiet(2800), QUESTION, quiet(4000),
        brain=Parrot([long], ["Of course."]), speech=FakeSpeech("hours", "no my parcel"),
    )  # fmt: skip
    was = as_replay(call.call_log, call.engine, call.caller_ear.heard(), "mine")
    first, second = was.plan.lines
    assert (first.kind, second.kind) == ("turn", "interruption")
    assert first.reply[0].text == long, "the whole reply, though it was cut short"
    assert 500 < second.delay_ms < 3000


# ------------------------------------------------------------------ Twilio


def media(at_ms: int, pcm: np.ndarray) -> str:
    payload = base64.b64encode(mulaw_encode(pcm)).decode()
    return json.dumps({"event": "media", "media": {"timestamp": f"{at_ms}", "payload": payload}})


def test_twilios_audio_becomes_frames_and_gaps_become_silence():
    incoming = TwilioReader()
    assert incoming.read(json.dumps({"event": "connected"})) == []
    start = {"event": "start", "start": {"streamSid": "MZ1", "callSid": "CA1"}}
    assert incoming.read(json.dumps(start)) == [] and incoming.stream == "MZ1"
    loud = voice(20)
    assert len(incoming.read(media(500, loud))) == 1
    assert len(incoming.read(media(520, loud))) == 1
    found = incoming.read(media(600, loud))  # 540, 560 and 580 never came
    assert len(found) == 4 and not np.concatenate(found[:3]).any() and found[3].any()
    assert len(incoming.read(media(620, loud))) == 1
    assert len(incoming.read(media(90_000, loud))) == 1, "a huge gap isn't worth filling"


async def test_what_the_agent_says_reaches_twilio():
    sent = []

    async def send(message: str) -> None:
        sent.append(json.loads(message))

    line = TwilioConnection("MZ1", send, close=lambda: None)
    await line.play([SILENCE, SILENCE])
    await line.play([SILENCE])
    await line.clear()
    await line.play([SILENCE])
    assert [message["event"] for message in sent] == [
        "media", "mark", "media", "clear", "media", "mark",
    ]  # fmt: skip
    assert len(base64.b64decode(sent[0]["media"]["payload"])) == 2 * FRAME
    assert all(message["streamSid"] == "MZ1" for message in sent)
    line.mark_came_back("reply-2")
    assert len(line.round_trips_ms) == 1


async def test_placing_a_call(monkeypatch):
    import httpx

    seen = {}

    def twilio(request: httpx.Request) -> httpx.Response:
        seen.update(url=str(request.url), form=dict(httpx.QueryParams(request.content.decode())))
        if "+999" in seen["form"]["To"]:
            return httpx.Response(400, json={"code": 21219, "message": "not verified"})
        return httpx.Response(201, json={"sid": "CA1"})

    account = TwilioAccount("AC1", "AC1", "token", "+15550001111")
    phone = TwilioApi(account, httpx.MockTransport(twilio))
    assert await phone.call("+15552223333", "wss://x.example/call/s") == "CA1"
    assert seen["url"].endswith("/Accounts/AC1/Calls.json")
    assert 'url="wss://x.example/call/s"' in seen["form"]["Twiml"]
    with pytest.raises(PhoneProblem, match="trial account"):
        await phone.call("+999", "wss://x.example/call/s")
    assert "token" not in repr(account)


def test_missing_keys_are_named(monkeypatch):
    for name in ("ACCOUNT_SID", "AUTH_TOKEN", "NUMBER", "API_KEY", "API_SECRET"):
        monkeypatch.delenv(f"TWILIO_{name}", raising=False)
    with pytest.raises(PhoneProblem, match="TWILIO_NUMBER"):
        TwilioAccount.from_environment()
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC1")
    monkeypatch.setenv("TWILIO_NUMBER", "+1 (555) 000-1111")
    monkeypatch.setenv("TWILIO_API_KEY", "SK1")
    monkeypatch.setenv("TWILIO_API_SECRET", "secret")
    assert TwilioAccount.from_environment().user == "SK1"
    assert TwilioAccount.from_environment().number == "+15550001111"
    monkeypatch.setenv("TWILIO_NUMBER", "202 555 0123")
    with pytest.raises(PhoneProblem, match="country code"):
        TwilioAccount.from_environment()


# ------------------------------------------------------------------ the desk


@pytest.mark.parametrize(
    ("said", "digits"),
    [("four eight one", "481"), ("It's 481", "481"), ("double seven oh", "770"), ("hello", "")],
)
def test_reading_out_numbers(said, digits):
    assert digits_in(said) == digits


@pytest.mark.parametrize(
    ("said", "answer"),
    [
        ("Can it come on Friday? Actually, no, make that Saturday.", "on Saturday"),
        ("What time do you close today?", "open from eight"),
        ("Can you ask them to come after five?", "after five"),
        ("Tomorrow, in the evening", "tomorrow, in the evening"),
        ("Could you text me when it's close?", "a text"),
        ("And what if it never arrives at all?", "look for it"),
    ],
)
def test_the_rule_brain_hears_what_was_meant(said, answer):
    history = [Said("agent", "Could you read me the parcel number?", 0)]
    assert answer in " ".join(RuleBrain().answer(history, said))


def test_the_desk_holds_a_conversation():
    handler, history = RuleBrain(), []

    def ask(words: str) -> str:
        parts = handler.answer(history, words)
        reply = " ".join(part for part in parts if isinstance(part, str))
        history.extend([Said("caller", words, 0), Said("agent", reply, 0)])
        return reply if not isinstance(parts[-1], EndCall) else f"{reply} [ends]"

    assert "parcel number" in ask("Hello, where is my parcel?")
    assert "tomorrow" in ask("It's four eight one, two two")
    assert "Friday" in ask("Can you move it to Friday?")
    assert ask("No, that's all, thanks") == "Thanks for calling. Goodbye! [ends]"
