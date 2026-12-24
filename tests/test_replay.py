import numpy as np
from helpers import Scores, quiet, voice

from turndetection_bargein.calls.call_plan import CallerLine, CallPlan
from turndetection_bargein.replays.replay import PhoneLine, replay
from turndetection_bargein.settings import Settings
from turndetection_bargein.stress_test.made_up_calls import LoudnessDetector
from turndetection_bargein.turn_taking.playback import SpeechPiece

TIMER = Settings(smart_turn=False, wait_ms=500, head_start=False)
HELLO = SpeechPiece(voice(800, seed=11), "Hello, how can I help?")
ANSWER = SpeechPiece(
    voice(2500, seed=12), "Your parcel is on its way and it should arrive tomorrow"
)
BYE = SpeechPiece(voice(700, seed=13), "Glad to help, goodbye")
NUMBER = np.concatenate([voice(900, seed=21), quiet(800), voice(800, seed=22)])


def plan(*lines: CallerLine, **options) -> CallPlan:
    return CallPlan("test", list(lines), opening=(HELLO,), think_ms=300, **options)


def run(prog: CallPlan, settings: Settings = TIMER, line: PhoneLine | None = None, scorer=None):
    return replay(prog, settings, line, detector=LoudnessDetector(), scorer=scorer)


ASK = CallerLine(voice(1000, seed=20), text="Where is my parcel?", reply=(ANSWER,))
THANKS = CallerLine(voice(500, seed=23), text="Thanks, bye", reply=(BYE,))


def test_an_ordinary_call_goes_back_and_forth():
    result = run(plan(ASK, THANKS))
    assert [said.index for said in result.spoken] == [0, 1]
    assert [said.text for said in result.history] == [
        HELLO.text, ASK.text, ANSWER.text, THANKS.text, BYE.text,
    ]  # fmt: skip
    score = result.score
    assert (score.cut_offs, score.false_stops, score.missed, score.repeats) == (0, 0, 0, 0)
    assert score.gaps_ms == (820.0, 820.0)  # 500 waiting, 300 thinking, and the frame between


def test_the_same_call_twice_is_the_same_to_the_last_sample():
    noisy = PhoneLine(delay_ms=80, loss=0.02, noise=60, seed=5)
    first, second = (run(plan(ASK, THANKS), line=noisy) for _ in range(2))
    assert np.array_equal(first.caller, second.caller)
    assert np.array_equal(first.agent, second.agent)
    assert first.events == second.events
    other = run(plan(ASK, THANKS), line=PhoneLine(delay_ms=80, loss=0.02, noise=60, seed=6))
    assert not np.array_equal(first.caller, other.caller)


def test_a_short_wait_cuts_the_caller_off_and_a_longer_one_does_not():
    call = plan(CallerLine(NUMBER, text="four eight one five two", reply=(ANSWER,)), THANKS)
    eager, patient = run(call, TIMER.but(wait_ms=400)), run(call, TIMER.but(wait_ms=900))
    assert eager.score.cut_offs == 1
    assert patient.score.cut_offs == 0
    assert patient.score.gaps_ms[0] - eager.score.gaps_ms[0] == 500  # the price of waiting
    assert eager.history[1].text == "four eight one five two"
    assert [said.text for said in eager.history] == [said.text for said in patient.history]


def test_time_spent_thinking_hides_a_short_pause():
    """The agent decides during the pause, but the caller is back before it can speak."""
    call = plan(CallerLine(NUMBER, text="four eight one five two", reply=(ANSWER,)))
    slow = CallPlan("slow", call.lines, opening=(HELLO,), think_ms=500)
    assert run(call, TIMER.but(wait_ms=400)).score.cut_offs == 1
    assert run(slow, TIMER.but(wait_ms=400)).score.cut_offs == 0


def test_smart_turn_gets_both_right():
    call = plan(CallerLine(NUMBER, text="four eight one five two", reply=(ANSWER,)))
    result = run(call, Settings(wait_ms=300, max_wait_ms=1500), scorer=Scores(0.1, 0.9))
    assert result.score.cut_offs == 0
    assert result.score.gaps_ms == (520.0,)  # 300 of thinking, begun 200 ms into the quiet


def test_an_interruption_is_answered():
    cut = CallerLine(
        voice(1200, seed=24), kind="interruption", delay_ms=1500, text="No, stop", reply=(BYE,)
    )
    result = run(plan(ASK, cut))
    assert result.score.stops_ms == (300.0,)
    assert result.score.missed == 0
    assert result.history[-1].text == BYE.text
    assert result.history[2].cut and ANSWER.text.startswith(result.history[2].text)


def test_an_agent_that_never_stops_is_caught():
    cut = CallerLine(
        voice(700, seed=24), kind="interruption", delay_ms=1500, text="No, stop", reply=(BYE,)
    )
    result = run(plan(ASK, cut), TIMER.but(interrupt_ms=3000))
    assert result.score.missed == 1


def test_mm_hm_does_not_derail_the_call():
    hm = CallerLine(voice(350, seed=25), kind="backchannel", delay_ms=1200, text="mm-hm")
    result = run(plan(ASK, hm, THANKS))
    assert result.score.false_stops == 0 and result.score.backchannels == 1
    touchy = run(plan(ASK, hm, THANKS), TIMER.but(backchannel_ms=0))
    assert touchy.score.false_stops == 1
    assert touchy.history[-1].text == BYE.text, "it still gets to the end"


def test_the_moment_for_a_backchannel_can_pass():
    late = CallerLine(voice(350, seed=25), kind="backchannel", delay_ms=9000, text="mm-hm")
    result = run(plan(ASK, late, THANKS))
    assert [said.index for said in result.spoken] == [0, 2]


def test_a_caller_who_gets_no_reply_asks_again_and_then_hangs_up():
    result = run(plan(CallerLine(voice(1000, seed=20), text="Hello?", reply=())))
    assert [said.again for said in result.spoken] == [False, True, True]
    assert result.score.repeats == 2


def test_the_network_adds_its_delay_both_ways():
    near, far = run(plan(ASK)), run(plan(ASK), line=PhoneLine(delay_ms=100))
    assert far.score.gaps_ms[0] - near.score.gaps_ms[0] == 200


def test_the_recording_has_the_callers_audio_exactly_as_the_phone_carried_it():
    result = run(plan(ASK))
    said = result.spoken[0]
    start = int(said.start_ms * 8)
    recorded = result.caller[start : start + len(ASK.audio)]
    assert np.abs(recorded.astype(int) - ASK.audio).max() <= 200  # mu-law rounding, no more
