"""An agent on a loudspeaker hears itself. It mustn't mistake that for the caller."""

import numpy as np
import pytest
from helpers import quiet, voice

from turndetection_bargein.audio import FRAME, SILENCE, frames
from turndetection_bargein.calls.caller_script import CALLERS_FOLDER, load_caller
from turndetection_bargein.replays.replay import PhoneLine, replay
from turndetection_bargein.settings import Settings
from turndetection_bargein.turn_taking.echo import EchoFilter

TIMER = Settings(smart_turn=False, wait_ms=500)
AGENT = voice(2000, seed=1)


def after_guard(heard: np.ndarray, playing: np.ndarray) -> np.ndarray:
    guard = EchoFilter()
    pairs = zip(frames(heard), frames(playing), strict=True)
    return np.concatenate([guard.clean(frame, said) for frame, said in pairs])


def later(audio: np.ndarray, ms: int) -> np.ndarray:
    return np.concatenate([quiet(ms), audio])[: len(audio)]


@pytest.mark.parametrize("delay_ms", [20, 130, 400, 1500])
def test_the_agents_own_voice_is_taken_out(delay_ms):
    echo = (0.5 * later(AGENT, delay_ms)).astype(np.int16)
    left = after_guard(echo, AGENT)
    # It takes a moment before there's enough to compare.
    assert not left[(delay_ms + 200) * 8 :].any()


def test_a_person_talking_over_the_agent_is_let_through():
    person = voice(2000, seed=2)
    assert np.array_equal(after_guard(person, AGENT), person)


def test_a_person_talking_over_an_echo_is_let_through():
    both = (0.3 * later(AGENT, 100)).astype(np.int16) + voice(2000, seed=2)
    assert np.array_equal(after_guard(both, AGENT), both)


def test_one_chance_match_is_not_an_echo(monkeypatch):
    """The start of a "Yes" was taken out this way, and the caller was noticed 380 ms later."""
    looks = iter([0.6, 0.1, 0.6, 0.7, 0.8])
    monkeypatch.setattr(EchoFilter, "_alike", lambda self: next(looks))
    guard, person = EchoFilter(), frames(voice(100, seed=2))
    let_through = [guard.clean(frame, AGENT[:FRAME]) is frame for frame in person]
    assert let_through == [True, True, True, False, False]


def test_nothing_is_touched_while_the_agent_is_quiet():
    guard, faint = EchoFilter(), voice(1000, level=100)
    for frame in frames(faint):
        assert guard.clean(frame, None) is frame


def test_a_faint_sound_right_after_the_agent_stops_is_not_the_caller():
    guard = EchoFilter()
    for frame in frames(AGENT):
        guard.clean(frame, frame)
    hum = np.full(FRAME, 40, dtype=np.int16)
    assert guard.clean(hum, None) is SILENCE


@pytest.mark.parametrize("name", ["cuts-in", "says-mm-hm", "one-word-stop"])
def test_a_call_on_a_loudspeaker_goes_like_one_on_a_handset(name):
    plan = load_caller(CALLERS_FOLDER / f"{name}.yaml")
    handset = replay(plan, TIMER).score
    loudspeaker = replay(plan, TIMER, PhoneLine(echo=0.12)).score
    for what in ("cut_offs", "turns", "false_stops", "backchannels", "missed", "repeats"):
        assert getattr(loudspeaker, what) == getattr(handset, what), what
    # Making sure it's a person takes a moment longer.
    for slower, usual in zip(loudspeaker.stops_ms, handset.stops_ms, strict=True):
        assert usual <= slower <= usual + 80


def test_an_echo_that_comes_back_late_does_not_end_the_conversation():
    """It did: with a second's delay the agent kept hearing itself, stopped, and started over."""
    plan = load_caller(CALLERS_FOLDER / "number-with-gaps.yaml")
    ocean = replay(plan, TIMER.but(wait_ms=1100), PhoneLine(delay_ms=500, echo=0.3)).score
    assert (ocean.turns, ocean.cut_offs, ocean.repeats) == (5, 0, 0)
