"""Real calls in, programs out. The best check is a round trip: a replay is a recording like
any other, and importing it has to give the same call back."""

import numpy as np
import pytest

from turndetection_bargein.audio import resample, write_wav
from turndetection_bargein.calls.caller_script import CALLERS_FOLDER, load_caller
from turndetection_bargein.calls.importer import (
    ImportProblem,
    guess_agent,
    two_sides,
    understand,
    vapi_think_ms,
)
from turndetection_bargein.replays.replay import replay
from turndetection_bargein.settings import Settings

TIMER = Settings(smart_turn=False, wait_ms=1700)


def plan_from(caller, agent, **options):
    return understand(caller, agent, **options).plan


def recorded(name: str):
    original = load_caller(CALLERS_FOLDER / f"{name}.yaml")
    return original, replay(original, TIMER)


@pytest.mark.parametrize("name", ["number-with-gaps", "one-word-answers", "gives-an-address"])
def test_a_round_trip_gives_the_same_call_back(name):
    original, result = recorded(name)
    found = plan_from(result.caller, result.agent, name="again", their_wait_ms=1700)
    assert [line.kind for line in found.lines] == [line.kind for line in original.lines]
    for before, after in zip(original.lines, found.lines, strict=True):
        assert abs(len(before.audio) - len(after.audio)) / 8 < 300
        assert abs(before.delay_ms - after.delay_ms) < 350
        spoken = sum(len(piece.audio) for piece in before.reply)
        assert abs(spoken - len(after.reply[0].audio)) / 8 < 400
    again = replay(found, TIMER).score
    assert (again.cut_offs, again.turns) == (result.score.cut_offs, result.score.turns)


def test_interruptions_and_murmurs_are_told_apart():
    for name, kind, count in [("cuts-in", "interruption", 2), ("says-mm-hm", "backchannel", 5)]:
        _, result = recorded(name)
        found = plan_from(result.caller, result.agent, name=name)
        assert [line.kind for line in found.lines].count(kind) == count, name


def test_a_caller_who_was_cut_off_gets_their_turn_put_back_together():
    original = load_caller(CALLERS_FOLDER / "thinks-aloud.yaml")
    rude = replay(original, Settings(smart_turn=False, wait_ms=400))
    assert rude.score.cut_offs > 0
    found = understand(rude.caller, rude.agent, name="again")
    assert len(found.plan.lines) == len(original.lines)
    cut_ins = [block for block in found.replies if block.kind == "cut-in"]
    assert len(cut_ins) == len(rude.score.cut_offs_at), "drawn, though they answer nothing"


def test_thinking_time_is_what_is_left_after_their_wait():
    _, result = recorded("one-word-answers")
    found = plan_from(result.caller, result.agent, name="again", their_wait_ms=700)
    assert abs(found.think_ms - 1000) < 100  # it answered after 1700 in all


def test_reading_a_recording_at_another_rate_with_the_channels_either_way(tmp_path):
    _, result = recorded("one-word-answers")
    rng = np.random.default_rng(2)
    caller = np.clip(result.caller + rng.normal(0, 25, len(result.caller)), -32768, 32767)
    caller, agent = (resample(x.astype(np.int16), 8000, 24000) for x in (caller, result.agent))
    write_wav(tmp_path / "vapi.wav", caller, agent, rate=24000)
    write_wav(tmp_path / "other.wav", agent, caller, rate=24000)
    one = plan_from(*two_sides(tmp_path / "vapi.wav"), name="one")
    other = plan_from(*two_sides(tmp_path / "other.wav"), name="other")
    assert len(one.lines) == len(other.lines) == 6
    assert one.room is not None and 10 < np.abs(one.room).mean() < 40, "the hiss is kept"


def test_a_mono_recording_is_refused_with_advice(tmp_path):
    write_wav(tmp_path / "mono.wav", np.ones(8000, dtype=np.int16))
    with pytest.raises(ImportProblem, match="separate"):
        two_sides(tmp_path / "mono.wav")


def test_silence_is_refused(tmp_path):
    quiet = np.zeros(16000, dtype=np.int16)
    write_wav(tmp_path / "quiet.wav", quiet, quiet)
    with pytest.raises(ImportProblem, match="no voice"):
        plan_from(*two_sides(tmp_path / "quiet.wav"), name="quiet")


def test_the_agent_is_the_channel_with_perfect_silence():
    _, result = recorded("one-word-answers")
    hiss = np.random.default_rng(3).normal(0, 30, len(result.caller))
    noisy = (result.caller * 0.9 + hiss).astype(np.int16)
    assert guess_agent([noisy, result.agent]) == 1
    assert guess_agent([result.agent, noisy]) == 0


def test_vapis_own_numbers_are_used_when_it_has_them():
    turns = [{"modelLatency": m, "voiceLatency": v} for m, v in [(100, 300), (120, 280), (90, 0)]]
    call = {"artifact": {"performanceMetrics": {"turnLatencies": turns}}}
    assert vapi_think_ms(call) == 400
    assert vapi_think_ms({}) is None
    with pytest.raises(ImportProblem, match="JSON"):
        vapi_think_ms("{not json")
