import numpy as np
import pytest
from helpers import Call, Scores, quiet, voice

from turndetection_bargein.settings import Settings, SettingsError
from turndetection_bargein.turn_taking.engine import asks_to_stop
from turndetection_bargein.turn_taking.messages import (
    CancelReply,
    HangUp,
    ReplyFailed,
    ReplyPart,
    SoundText,
    TranscribeSound,
)
from turndetection_bargein.turn_taking.playback import SpeechPiece

TIMER = Settings(smart_turn=False, wait_ms=500, head_start=False)
REPLY = SpeechPiece(voice(2000, seed=7), "I can bring it on Friday between nine and twelve instead")


def talking_agent(settings: Settings = TIMER, reply: SpeechPiece = REPLY, **options) -> Call:
    """A call where the caller has asked something and the agent has just started to answer."""
    call = Call(settings, **options)
    call.will_say(reply)
    call.hear(voice(1000), quiet(520))
    assert call.times("agent_started") == [1520]
    call.answers.clear()
    return call


# ------------------------------------------------------------------ when to answer


def test_a_timer_ends_the_turn_after_exactly_that_much_quiet():
    call = Call(TIMER).hear(voice(1000), quiet(480))
    assert call.times("turn_ended") == []
    call.hear(quiet(20))
    assert call.times("turn_ended") == [1500]
    assert call.details("turn_ended")[0]["spoke_until_ms"] == 1000


def test_a_pause_shorter_than_the_wait_is_part_of_the_turn():
    call = Call(TIMER).hear(voice(600), quiet(400), voice(600), quiet(600))
    assert call.times("turn_ended") == [2100]
    ((_, think),) = call.thinks
    assert len(think.audio) >= 1600 * 8  # both halves and the pause between them


def test_smart_turn_answers_soon_when_the_caller_sounds_finished():
    call = Call(Settings(wait_ms=300, max_wait_ms=1500), Scores(0.9)).hear(voice(800), quiet(1000))
    assert call.times("turn_ended") == [1100]


def test_smart_turn_waits_longer_when_they_sound_unfinished():
    call = Call(Settings(wait_ms=300, max_wait_ms=1500), Scores(0.1)).hear(voice(800), quiet(1600))
    assert call.times("turn_ended") == [2300]


def test_smart_turn_judges_every_pause_afresh():
    scorer = Scores(0.1, 0.9)
    call = Call(Settings(wait_ms=300, max_wait_ms=2000), scorer)
    call.hear(voice(800), quiet(600), voice(800), quiet(600))
    assert call.times("turn_ended") == [2500]
    assert len(scorer.heard[1]) > len(scorer.heard[0]) + 800 * 8  # it hears the whole turn


def test_a_click_is_not_a_turn():
    call = Call(TIMER).hear(voice(60), quiet(2000))
    assert call.engine.events == []


# ------------------------------------------------------------------ the head start


def test_a_head_start_hides_thinking_time_inside_the_wait():
    slow = Call(TIMER, think_ms=300)
    quick = Call(TIMER.but(head_start=True), think_ms=300)
    for call in (slow, quick):
        call.will_say(REPLY)
        call.hear(voice(1000), quiet(1500))
    assert slow.details("agent_started")[0]["gap_ms"] == 820  # 500 to decide, 300 to think
    assert quick.details("agent_started")[0]["gap_ms"] == 520  # thinking was already done


def test_a_head_start_is_thrown_away_when_the_caller_carries_on():
    call = Call(TIMER.but(head_start=True))
    call.will_say(REPLY)
    call.hear(voice(800), quiet(300), voice(800), quiet(400))
    assert [think.reply_id for _, think in call.thinks] == [1, 2]
    assert CancelReply(1) in [command for _, command in call.commands]
    assert not call.heard_voice().any(), "nothing may be said before the turn is over"
    call.hear(quiet(200))
    assert call.details("agent_started")[0]["reply_id"] == 2


def test_the_caller_can_add_something_while_the_agent_is_still_thinking():
    call = Call(TIMER, think_ms=1000)
    call.will_say(REPLY)
    call.hear(voice(800), quiet(700), voice(500), quiet(1600))
    assert len(call.times("turn_reopened")) == 1
    assert len(call.times("agent_started")) == 1, "one question, one answer"
    assert len(call.thinks[-1][1].audio) > 2000 * 8, "the answer is to all of it"


# ------------------------------------------------------------------ when to stop talking


@pytest.mark.parametrize("head_start", [True, False])
@pytest.mark.parametrize("pause_ms", range(170, 236, 5))
def test_the_answer_is_to_all_of_it_after_a_pause_of_about_200_ms(head_start, pause_ms):
    # Silero judges 32 ms at a time and the engine 20, so they don't notice at the same moment
    # that a pause has become long enough to split what the caller says in two.
    settings = Settings(smart_turn=False, wait_ms=200, head_start=head_start)
    call = Call(settings, think_ms=100, window_ms=32)
    call.will_say(SpeechPiece(voice(400, 2), "ok"))
    call.hear(voice(400), quiet(pause_ms), voice(400), quiet(1000))
    _, last = call.thinks[-1]
    assert len(last.audio) / 8 >= 800 + pause_ms


def test_a_real_interruption_stops_the_agent_and_becomes_the_next_turn():
    call = talking_agent().hear(quiet(1100), voice(1500, seed=3), quiet(600))
    held = call.times("agent_held")[0]
    assert held == 1520 + 1100 + 300  # 300 ms into the caller's speech
    after = np.concatenate(call.heard[int(held // 20) :])
    assert not after.any(), "not one more frame of the old reply may be heard"
    assert len(call.times("interrupted")) == 1
    (_, think) = call.thinks[-1]
    assert len(think.audio) >= 1500 * 8, "the caller's words are kept from their first syllable"


def test_the_agent_remembers_only_what_was_heard():
    call = talking_agent().hear(quiet(1100), voice(1500, seed=3))
    said = call.engine.history[-1]
    assert (said.who, said.cut) == ("agent", True)
    assert said.text == "I can bring it on Friday between nine"  # 1.4 s of 2 were played
    assert REPLY.text.startswith(said.text)


def test_mm_hm_only_pauses_the_agent():
    call = talking_agent().hear(quiet(1100), voice(400, seed=3), quiet(3000))
    assert len(call.times("agent_held")) == len(call.times("agent_resumed")) == 1
    assert call.times("interrupted") == []
    assert np.array_equal(call.heard_voice(), REPLY.audio), "nothing lost, nothing repeated"
    assert call.engine.history[-1].text == REPLY.text


def test_a_sound_too_short_to_interrupt_changes_nothing():
    call = talking_agent().hear(quiet(300), voice(200, seed=3), quiet(3000))
    assert call.times("agent_held") == []
    assert np.array_equal(call.heard_voice(), REPLY.audio)


def test_backchannels_can_be_turned_off():
    call = talking_agent(TIMER.but(backchannel_ms=0)).hear(quiet(1100), voice(400, seed=3))
    assert call.times("agent_held") == call.times("interrupted")


@pytest.mark.parametrize(("text", "stops"), [("No.", True), ("Mm-hmm.", False), ("Okay", False)])
def test_when_words_are_checked_a_short_no_stops_the_agent(text, stops):
    call = talking_agent(checks_words=True).hear(quiet(1100), voice(400, seed=3), quiet(260))
    asked = [command for _, command in call.commands if isinstance(command, TranscribeSound)]
    assert len(asked) == 1 and len(asked[0].audio) >= 400 * 8
    call.engine.tell(SoundText(asked[0].sound, text))
    call.hear(quiet(40))
    assert bool(call.times("interrupted")) is stops
    assert bool(call.times("agent_resumed")) is not stops


def test_the_agent_carries_on_if_nobody_can_say_what_the_sound_was():
    call = talking_agent(checks_words=True).hear(quiet(1100), voice(400, seed=3), quiet(3000))
    assert len(call.times("agent_resumed")) == 1
    assert np.array_equal(call.heard_voice(), REPLY.audio)


def test_cutting_the_caller_off_is_noticed_and_their_turn_is_put_back_together():
    """The agent answers during a pause in a number; the caller reads out the rest of it."""
    call = Call(TIMER)
    call.will_say(REPLY)
    call.hear(voice(1000), quiet(700), voice(600, seed=3), quiet(700))
    assert len(call.times("cut_in")) == 1
    assert call.times("agent_resumed") == [], "600 ms is short, but it's no mm-hm this early"
    assert call.times("interrupted") == []
    first, second = (think for _, think in call.thinks)
    assert second.turn == first.turn
    assert len(second.audio) >= 2300 * 8, "the second answer is to the whole number"
    assert [said.who for said in call.engine.history] == ["caller"], "the false start is forgotten"


def test_talking_over_the_greeting_is_an_ordinary_interruption():
    call = Call(TIMER, opens=True)
    call.will_say(REPLY)
    call.hear(quiet(300), voice(900, seed=3), quiet(600))
    assert len(call.times("interrupted")) == 1 and call.times("cut_in") == []
    assert call.details("turn_ended")[0]["turn"] == 1


def test_an_answer_given_just_before_the_agent_finishes_is_not_lost():
    call = talking_agent().hear(quiet(1700), voice(250, seed=3), quiet(1000))
    assert len(call.times("agent_finished")) == 1
    assert len(call.times("turn_ended")) == 2
    assert len(call.thinks[-1][1].audio) >= 250 * 8


def test_mm_hm_early_in_a_reply_is_not_an_answer():
    call = talking_agent().hear(quiet(300), voice(200, seed=3), quiet(3000))
    assert len(call.times("turn_ended")) == 1


# ------------------------------------------------------------------ replies


def test_the_agent_can_speak_first():
    call = Call(TIMER, opens=True)
    call.will_say(SpeechPiece(voice(500, seed=2), "Hello, how can I help?"))
    call.hear(quiet(1000))
    assert call.thinks[0][1].why == "opening"
    assert call.engine.history[-1].text == "Hello, how can I help?"


def test_a_reply_that_arrives_in_pieces_is_played_in_order_across_a_gap():
    call = Call(TIMER)
    call.hear(voice(1000), quiet(520))
    first, second = (
        SpeechPiece(voice(200, seed=2), "One moment."),
        SpeechPiece(voice(200, seed=3), "Found it."),
    )
    call.engine.tell(ReplyPart(1, first))
    call.hear(quiet(600))
    assert call.times("agent_finished") == [], "it was told more is coming"
    call.engine.tell(ReplyPart(1, second, last=True))
    call.hear(quiet(600))
    assert np.array_equal(call.heard_voice(), np.concatenate([first.audio, second.audio]))
    assert call.engine.history[-1].text == "One moment. Found it."


def test_an_answer_to_a_forgotten_question_is_ignored():
    call = Call(TIMER.but(head_start=True))
    call.hear(voice(800), quiet(300), voice(800), quiet(600))
    call.engine.tell(ReplyPart(1, REPLY, last=True))
    call.hear(quiet(500))
    assert not call.heard_voice().any()


def test_no_answer_does_not_break_the_call():
    call = Call(TIMER.but(head_start=True))
    call.hear(voice(800), quiet(300))
    call.engine.tell(ReplyFailed(1, "the language model is down"))
    call.hear(quiet(1000))
    assert len(call.thinks) == 1, "it mustn't ask again on every frame"
    call.will_say(REPLY)
    call.hear(voice(800), quiet(3000))
    assert np.array_equal(call.heard_voice(), REPLY.audio)


def test_the_agent_does_not_start_over_a_voice():
    call = Call(TIMER)
    call.hear(voice(800), quiet(500))
    call.engine.tell(ReplyPart(1, REPLY, last=True))
    call.hear(voice(60, seed=5), quiet(100))  # a click, at the very moment it's ready to speak
    assert call.times("agent_started") == [1380]


def test_silence_gets_two_nudges_and_then_a_hang_up():
    call = Call(TIMER, nudge_ms=2000)
    call.will_say(SpeechPiece(voice(400, seed=2), "Are you still there?"))
    call.will_say(SpeechPiece(voice(400, seed=2), "Hello?"))
    call.hear(quiet(9000))
    assert [think.why for _, think in call.thinks] == ["silence", "silence"]
    assert call.engine.hung_up
    assert isinstance(call.commands[-1][1], HangUp)


def test_speaking_after_a_nudge_starts_the_count_again():
    call = Call(TIMER, nudge_ms=2000)
    call.hear(quiet(2100), voice(500), quiet(600))
    call.engine.tell(ReplyPart(2, last=True))
    call.hear(quiet(2100))
    assert [think.why for _, think in call.thinks] == ["silence", "turn", "silence"]


def test_the_agent_can_end_the_call():
    call = Call(TIMER)
    call.hear(voice(800), quiet(500))
    call.engine.tell(
        ReplyPart(1, SpeechPiece(voice(300, seed=2), "Goodbye"), last=True, hang_up=True)
    )
    call.hear(quiet(1000))
    assert call.engine.hung_up
    assert np.array_equal(call.heard_voice(), voice(300, seed=2)), "after saying goodbye"


# ------------------------------------------------------------------ settings and words


@pytest.mark.parametrize(
    "bad",
    [{"wait_ms": 100}, {"wait_ms": 900, "max_wait_ms": 600}, {"finished_score": 2}, {"wait": 500}],
)
def test_impossible_settings_are_refused(bad):
    with pytest.raises(SettingsError):
        Settings().but(**bad)


@pytest.mark.parametrize("text", ["No.", "Wait", "No, the other one", "Hello?", "Don't!", "ruko"])
def test_words_that_stop_the_agent(text):
    assert asks_to_stop(text)


# The last three are what speech-to-text really made of "mm-hmm", "uh-huh" and a cough.
@pytest.mark.parametrize("text", ["Okay", "Yeah.", "haan ji", "", "And I'm home", "Oh h", "C C."])
def test_sounds_that_do_not(text):
    assert not asks_to_stop(text)
