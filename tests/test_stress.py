"""The rules hold in made-up calls, and they do notice when the engine is broken."""

import numpy as np
import pytest
from helpers import Scores, quiet, voice

from turndetection_bargein.calls.call_plan import CallerLine, CallPlan
from turndetection_bargein.replays.replay import PhoneLine, replay
from turndetection_bargein.settings import Settings
from turndetection_bargein.stress_test.made_up_calls import LoudnessDetector, make_call
from turndetection_bargein.stress_test.rules import broken_rules
from turndetection_bargein.stress_test.run import check_call, shrink, stress
from turndetection_bargein.turn_taking.engine import Engine
from turndetection_bargein.turn_taking.messages import ClearAudio
from turndetection_bargein.turn_taking.playback import Playback, SpeechPiece


@pytest.mark.parametrize("first_seed", range(0, 400, 50))
def test_no_rule_is_broken(first_seed):
    report = stress(50, first_seed, workers=1)
    assert report.failures == []


# Two calls in which the engine was right and a rule was wrong. In both, the agent answers in
# the middle of a turn, the caller carries on, and the answer to all of it comes late.


def test_an_answer_to_a_turn_that_was_cut_in_two_may_come_after_the_rest_of_it():
    said = speech((0, 1040), (1120, 2460), (3640, 4160), (4800, 4960))
    result = replay(
        CallPlan(
            "cut in two",
            [CallerLine(said, delay_ms=880, reply=words(2220))],
            think_ms=180,
            piece_ms=140,
        ),
        Settings(
            wait_ms=380, max_wait_ms=1180, head_start=False, interrupt_ms=300, backchannel_ms=260
        ),
        PhoneLine(delay_ms=200),
        detector=LoudnessDetector(),
        scorer=Scores(0.51, 0.11, 0.19),
    )
    assert result.score.cut_offs == 1
    assert broken_rules(result) == []


def test_somebody_who_goes_on_talking_over_a_cut_in_is_answered_at_the_end():
    lines = [
        CallerLine(speech((0, 360), (1580, 2440)), delay_ms=1220, reply=words(1180)),
        CallerLine(voice(1140, seed=3), "interruption", delay_ms=960, reply=words(280)),
    ]
    result = replay(
        CallPlan("talks over a cut-in", lines, think_ms=480, piece_ms=700),
        Settings(smart_turn=False, wait_ms=480, interrupt_ms=580, backchannel_ms=240),
        PhoneLine(delay_ms=200),
        detector=LoudnessDetector(),
    )
    assert result.score.cut_offs == 1
    assert broken_rules(result) == []


def speech(*spans: tuple[int, int]) -> np.ndarray:
    """A voice from here to there, in milliseconds, and silence in between."""
    parts, at = [], 0
    for start, end in spans:
        parts += [quiet(start - at), voice(end - start, seed=end)]
        at = end
    return np.concatenate(parts)


def words(ms: float) -> tuple[SpeechPiece, ...]:
    return (SpeechPiece(voice(ms, seed=int(ms)), "one two three"),)


def problems(seeds: range) -> set[str]:
    found = [check_call(seed)[1] for seed in seeds]
    return {problem.split(":")[0] for failure in found if failure for problem in failure.problems}


def test_a_reply_that_keeps_playing_after_an_interruption_is_noticed(monkeypatch):
    step = Engine.step

    def never_clears(self, frame):
        return [command for command in step(self, frame) if not isinstance(command, ClearAudio)]

    monkeypatch.setattr(Engine, "step", never_clears)
    assert "no_sound_while_held_or_after_stopping" in problems(range(20))


def test_remembering_words_nobody_heard_is_noticed(monkeypatch):
    def everything(self):
        return " ".join(piece.text for piece in self.pieces)

    monkeypatch.setattr(Playback, "heard_text", everything)
    assert "memory_is_what_was_heard" in problems(range(30))


def test_answering_only_half_of_what_was_said_is_noticed(monkeypatch):
    monkeypatch.setattr(Engine, "_cancel_reply", lambda self: None)
    assert "answers_are_to_everything_said" in problems(range(20))


def test_a_failing_call_is_shrunk_to_something_you_can_read(monkeypatch):
    monkeypatch.setattr(Engine, "_cancel_reply", lambda self: None)
    seed = next(seed for seed in range(100) if check_call(seed)[1])
    before = make_call(seed)
    after = shrink(before)
    assert broken_rules(after.run())
    assert len(after.plan.lines) <= len(before.plan.lines)
    assert len(after.plan.lines) <= 2
