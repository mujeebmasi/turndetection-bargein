"""Measuring a call from its two channels: first by hand, then against replays where the
truth is known."""

import numpy as np
import pytest

from turndetection_bargein.calls.caller_script import CALLERS_FOLDER, load_caller
from turndetection_bargein.calls.measure import Span, measure, measure_spans, without_echo
from turndetection_bargein.replays.replay import replay
from turndetection_bargein.settings import Settings


def call(caller: list[tuple], agent: list[tuple], length: float = 30_000):
    return measure_spans([Span(*s) for s in caller], [Span(*s) for s in agent], length)


def test_reply_gaps():
    found = call([(2000, 3000), (6000, 7000)], [(0, 1500), (3800, 5500), (7500, 9000)])
    assert [gap.ms for gap in found.gaps] == [800, 500]
    assert found.gap() == 650
    assert found.cut_offs == () and found.stops == ()


def test_a_pause_inside_a_reply_is_not_a_second_reply():
    found = call([(2000, 3000)], [(0, 1500), (3800, 5500), (6200, 8000)])
    assert len(found.gaps) == 1


def test_an_agent_that_answers_in_the_middle_of_a_turn():
    found = call([(2000, 3000), (4000, 5500)], [(0, 1500), (3700, 4300), (6500, 8000)])
    assert [moment.at_ms for moment in found.cut_offs] == [3700]
    assert [gap.ms for gap in found.gaps] == [1000], "the answer to the whole turn still counts"


def test_an_agent_that_starts_while_the_caller_is_talking():
    found = call([(2000, 5000)], [(0, 1500), (4000, 8000)])
    assert len(found.cut_offs) == 1 and found.both_ms == 1000


def test_an_interruption_and_how_long_the_agent_kept_going():
    found = call([(4000, 6000)], [(0, 4450), (7000, 9000)])
    assert [stop.ms for stop in found.stops] == [450]


def test_an_agent_that_does_not_stop():
    found = call([(4000, 6000)], [(0, 9000)])
    assert len(found.ignored) == 1 and found.stops == ()


def test_a_murmur_is_fine_unless_the_agent_gives_up():
    fine = call([(4000, 4400)], [(0, 9000)])
    assert len(fine.murmurs) == 1 and fine.false_stops == ()
    paused = call([(4000, 4400)], [(0, 4320), (4900, 9000)])
    assert len(paused.murmurs) == 1 and paused.cut_offs == ()
    gave_up = call([(4000, 4400)], [(0, 4320)])
    assert len(gave_up.false_stops) == 1


def test_dead_air():
    found = call([(2000, 3000)], [(0, 1500), (6500, 8000)])
    assert [(quiet.at_ms, quiet.ms) for quiet in found.dead_air] == [(3000, 3500)]


def test_being_cut_off_twice_in_one_turn_is_one_bad_turn():
    # They start, the agent cuts in and backs off, twice, and then it answers properly.
    found = call(
        [(0, 1000), (1900, 3000), (3900, 5000)], [(1700, 2300), (3700, 4300), (6000, 9000)]
    )
    assert (len(found.cut_offs), found.cut_turns, found.turns) == (2, 1, 1)


def test_backing_off_and_then_answering_is_one_turn_of_its_own():
    # From a real call. The agent cut in on their last words, stopped, and answered a second
    # later. This turn used to be counted together with the next one.
    found = call(
        [(1000, 1330), (2290, 2640), (12900, 15900)], [(2350, 2860), (3980, 10700), (16700, 19000)]
    )
    assert (found.cut_turns, found.turns) == (1, 2)
    assert [gap.ms for gap in found.gaps] == [1340, 800]


def test_two_cut_ins_in_a_row_are_not_one_reply_with_a_murmur_in_it():
    # The caller's words between them are as short as "mm-hm", but come too soon to be one.
    found = call(
        [(10_800, 12_800), (13_800, 14_450), (15_400, 16_500)],
        [(13_600, 14_200), (15_300, 15_750), (17_400, 22_900)],
    )
    assert (len(found.cut_offs), found.cut_turns, found.turns) == (2, 1, 1)


def test_an_agent_that_pushes_through_has_ended_the_turn():
    found = call([(0, 2000), (6000, 7000)], [(1500, 5000), (8000, 9000)])
    assert (found.cut_turns, found.turns, len(found.gaps)) == (1, 2, 1)


def test_the_agents_echo_is_not_the_caller():
    rng = np.random.default_rng(1)
    caller = rng.integers(-20, 20, 80_000).astype(np.int16)
    caller[8000:16000] = rng.integers(-3000, 3000, 8000)
    caller[40000:48000] = rng.integers(-200, 200, 8000)  # faint, under the agent
    spans = [Span(1000, 2000), Span(5000, 6000)]
    assert without_echo(caller, spans, [Span(4000, 7000)]) == spans[:1]
    assert without_echo(caller, spans, [Span(8000, 9000)]) == spans, "faint, but not an echo"


@pytest.mark.parametrize(
    ("name", "wait_ms"),
    [("number-with-gaps", 1000), ("thinks-aloud", 500), ("one-word-answers", 500)],
)
def test_measuring_a_replay_finds_what_really_happened(name, wait_ms):
    settings = Settings(smart_turn=False, wait_ms=wait_ms)
    result = replay(load_caller(CALLERS_FOLDER / f"{name}.yaml"), settings)
    truth, found = result.score, measure(result.caller, result.agent)
    assert (found.cut_turns, found.turns) == (truth.cut_offs, truth.turns)
    assert len(found.gaps) == len(truth.gaps_ms)
    for moment, gap in zip(found.gaps, truth.gaps_ms, strict=True):
        assert abs(moment.ms - gap) < 150


def test_an_interrupted_agent_as_measured_from_the_audio():
    result = replay(load_caller(CALLERS_FOLDER / "cuts-in.yaml"), Settings(smart_turn=False))
    found = measure(result.caller, result.agent)
    assert len(found.stops) == len(result.score.stops_ms) == 2
    for moment, took in zip(found.stops, result.score.stops_ms, strict=True):
        assert abs(moment.ms - took) < 100
