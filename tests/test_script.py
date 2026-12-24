import pytest

from turndetection_bargein.calls.call_plan import LINE_KINDS
from turndetection_bargein.calls.caller_script import (
    ScriptError,
    load_built_in,
    load_caller,
    read_script,
)
from turndetection_bargein.calls.record_caller import word_starts


def write(tmp_path, lines: str):
    path = tmp_path / "caller.yaml"
    path.write_text(f"name: Test\nlines:\n{lines}", encoding="utf-8")
    return path


def test_the_built_in_callers_all_load():
    plans = load_built_in()
    assert len(plans) == 10
    assert {line.kind for plan in plans for line in plan.lines} == set(LINE_KINDS)
    for plan in plans:
        assert plan.opening and plan.about
        assert all(line.reply for line in plan.lines if line.wants_reply)


def test_pauses_are_read_out_of_the_words(tmp_path):
    path = write(tmp_path, "  - {say: 'Four eight, [700] one, [900] two.', reply: Thanks}")
    (line,) = read_script(path).lines
    assert line.text == "Four eight, one, two."
    assert line.pauses == ((2, 700), (3, 900))


@pytest.mark.parametrize(
    ("lines", "advice"),
    [
        ("  - {shout: Hey}", "needs one of"),
        ("  - {say: Hey}", "needs a reply"),
        ("  - {say: Hey, after: 5, reply: Hi}", "takes `delay`"),
        ("  - {murmur: mm}", "`after`"),
        ("  - {murmur: mm, after: 9, reply: Hi}", "can't have a reply"),
        ("  - {noise: trumpet, after: 9}", "cough and door"),
        ("  - {say: Hey, reply: Hi, dealy: 9}", "dealy"),
    ],
)
def test_mistakes_are_explained(tmp_path, lines, advice):
    with pytest.raises(ScriptError, match=advice):
        read_script(write(tmp_path, lines))


def test_a_script_without_audio_says_what_to_do(tmp_path):
    with pytest.raises(ScriptError, match="turndetection-bargein record"):
        load_caller(write(tmp_path, "  - {say: Hey, reply: Hi}"))


def test_words_that_were_misheard_get_a_time_in_between():
    heard = [("it's", 100.0), ("u", 300.0), ("four", 700.0), ("ate", 1000.0), ("one", 1300.0)]
    starts = word_starts("It's um four eight one.", heard, 1600)
    assert starts[0] == 100 and starts[2] == 700 and starts[4] == 1300
    assert 100 < starts[1] < 700 < starts[3] < 1300
