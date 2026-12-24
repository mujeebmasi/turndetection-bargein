"""What gets drawn: every silence once, every mistake where it happened."""

from turndetection_bargein.calls.caller_script import CALLERS_FOLDER, load_caller
from turndetection_bargein.calls.measure import Span, measure_spans
from turndetection_bargein.replays import timeline
from turndetection_bargein.replays.replay import replay
from turndetection_bargein.settings import Settings


def marks_of(caller: list[tuple], agent: list[tuple]) -> list[tuple[str, float, float]]:
    found = measure_spans([Span(*s) for s in caller], [Span(*s) for s in agent], 30_000)
    marks = timeline._measured_marks(found)
    return [(mark.kind, mark.at_ms, mark.ms) for mark in marks]


def test_a_slow_answer_is_one_silence_not_two():
    assert marks_of([(2000, 3000)], [(0, 1500), (6500, 8000)]) == [("answered", 6500, 3500)]


def test_silence_that_the_caller_ends_is_marked_where_it_ends():
    # Nobody answers "2000 to 3000", so the caller speaks up again.
    marks = marks_of([(2000, 3000), (7000, 8000)], [(0, 1500), (8800, 9900)])
    assert ("dead-air", 7000, 4000) in marks
    assert ("answered", 8800, 800) in marks


def test_every_murmur_that_makes_the_agent_hesitate_is_marked():
    plan = load_caller(CALLERS_FOLDER / "says-mm-hm.yaml")
    drawn = timeline.of_replay(replay(plan, Settings(smart_turn=False, wait_ms=500)))
    murmurs = [block for block in drawn["caller"] if block["kind"] == "backchannel"]
    paused = [mark["at_ms"] for mark in drawn["marks"] if mark["kind"] == "paused"]
    assert len(murmurs) == 5
    for murmur in murmurs:
        after = [at for at in paused if murmur["start_ms"] < at < murmur["end_ms"] + 600]
        assert after, murmur["text"]


def test_blocks_say_which_line_they_are():
    plan = load_caller(CALLERS_FOLDER / "cuts-in.yaml")
    drawn = timeline.of_replay(replay(plan, Settings(smart_turn=False, wait_ms=500)))
    said = [(block["line"], block["text"]) for block in drawn["caller"]]
    assert said and all(plan.lines[line].text == text for line, text in said)
