from dataclasses import replace

import numpy as np
import pytest
from helpers import quiet, voice

from turndetection_bargein.calls import library
from turndetection_bargein.calls.call_plan import CallerLine, CallPlan
from turndetection_bargein.calls.caller_script import CALLERS_FOLDER, load_caller
from turndetection_bargein.replays.replay import replay
from turndetection_bargein.replays.workers import _find_pauses_in
from turndetection_bargein.settings import COMMON_SETTINGS, Settings
from turndetection_bargein.stress_test.made_up_calls import LoudnessDetector
from turndetection_bargein.tuning.pauses import (
    LOOKS_MS,
    Stop,
    Turn,
    find_pauses,
    find_sounds_over_agent,
)
from turndetection_bargein.tuning.tune import (
    BLIND_MS,
    check_on_unseen_calls,
    find_tradeoffs,
    settings_to_try,
    try_interrupt_settings,
    try_one_setting,
)
from turndetection_bargein.turn_taking import models
from turndetection_bargein.turn_taking.playback import SpeechPiece

TIMER = Settings(smart_turn=False, wait_ms=500)
TIMERS = settings_to_try(Settings(), smart_turn=False)
LOOKS = len(LOOKS_MS)


def turn(*pauses: tuple[float, float], end: float = 0.9, call: str = "a", think: float = 0):
    stops = [Stop(ms, (score,) * LOOKS) for ms, score in pauses]
    return Turn(call, 0, "", (*stops, Stop(np.inf, (end,) * LOOKS)), think)


def test_a_timer_cuts_off_whoever_pauses_longer():
    turns = [turn((700, 0.1)), turn((400, 0.1)), turn()]
    found = try_one_setting(turns, TIMER)
    assert (found.cut_offs, found.turns, found.gap_ms) == (1, 3, 500)


def test_smart_turn_waits_only_when_it_sounds_unfinished():
    settings = Settings(wait_ms=300, max_wait_ms=1500)
    found = try_one_setting([turn((900, 0.1)), turn(end=0.2)], settings)
    assert found.cut_offs == 0
    assert found.gaps_ms.mean(axis=1).tolist() == [300, 1500]


def test_waiting_less_than_the_thinking_takes_is_free():
    turns = [turn((700, 0.1), think=800)]
    quick, patient = (try_one_setting(turns, TIMER.but(wait_ms=wait)) for wait in (300, 1000))
    assert quick.gap_ms == patient.gap_ms == 1000
    without = try_one_setting(turns, TIMER.but(wait_ms=1000, head_start=False))
    assert without.gap_ms == 1800


def test_one_unlucky_look_counts_for_its_share():
    stop = Stop(900, (0.1, 0.1, 0.1, 0.1, 0.9))
    unlucky = Turn("a", 0, "", (stop, Stop(np.inf, (0.9,) * LOOKS)), 0)
    assert try_one_setting([unlucky], Settings(wait_ms=300)).cut_offs == pytest.approx(0.2)


def test_the_frontier_only_has_settings_worth_considering():
    rng = np.random.default_rng(4)
    turns = [turn(*[(rng.uniform(200, 2000), rng.uniform())]) for _ in range(60)]
    for smart in (False, True):
        points = find_tradeoffs(turns, settings_to_try(Settings(), smart)).points
        assert all(a.gap_ms < b.gap_ms for a, b in zip(points, points[1:], strict=False))
        assert all(a.cut_offs > b.cut_offs for a, b in zip(points, points[1:], strict=False))


def test_the_best_is_the_quickest_that_is_polite_enough():
    turns = [turn((float(ms), 0.1)) for ms in range(300, 1300, 100)]
    found = find_tradeoffs(turns, TIMERS)
    assert found.best(0).settings.wait_ms == 1300, "1200 of quiet, and a moment to notice"
    assert found.best(0.3).cut_offs == 3
    assert found.best(1).settings.wait_ms <= 300


def test_the_honest_number_is_worse_than_the_flattering_one():
    calls = [turn((float(500 + 300 * n), 0.1), call=str(n)) for n in range(4)]
    chosen = find_tradeoffs(calls, TIMERS).best(0)
    unseen = check_on_unseen_calls(calls, TIMERS, accept=0)
    assert chosen.cut_offs == 0
    assert unseen.cut_offs == 1, "the call with the longest pause is a surprise every time"
    assert check_on_unseen_calls(calls[:2], TIMERS, accept=0) is None


def test_smart_turn_is_never_worse_than_a_timer():
    """With both waits alike it is one. So if it looks worse, the comparison isn't fair."""
    rng = np.random.default_rng(5)
    for _ in range(5):
        turns = [turn((rng.uniform(200, 2000), rng.uniform()), end=rng.uniform()) for _ in range(9)]
        smart = find_tradeoffs(turns, settings_to_try(Settings(), smart_turn=True))
        for timer in find_tradeoffs(turns, TIMERS).points:
            assert smart.best(timer.cut_off_share).gap_ms <= timer.gap_ms + 0.5


def test_the_shortcut_and_a_full_replay_agree():
    """Made-up calls with exact pauses: the quick answer has to be the real one.

    Close to the length of a pause it's allowed to be too careful, but never too hopeful.
    """
    bye = (SpeechPiece(voice(600, seed=9), "bye"),)
    pauses = [260, 420, 580, 740, 900, 1060]
    lines = [
        CallerLine(
            np.concatenate([voice(500, seed=n), quiet(ms), voice(500, seed=n + 50)]), reply=bye
        )
        for n, ms in enumerate(pauses)
    ]
    plan = CallPlan("made up", lines, opening=bye, think_ms=300, id="x")

    class Never:
        def score(self, audio):
            return 0.0

    turns = find_pauses([plan], scorer=Never(), detector=LoudnessDetector)
    assert [round(t.stops[0].quiet_ms) for t in turns] == pauses
    for wait in (200, 360, 520, 680, 720, 760, 880, 1200):
        for head_start in (True, False):
            settings = TIMER.but(wait_ms=wait, head_start=head_start)
            full = replay(plan, settings, detector=LoudnessDetector()).score
            quick = try_one_setting(turns, settings)
            starts = quick.gaps_ms.max()
            close = any(ms <= starts < ms + BLIND_MS for ms in pauses)
            assert 0 <= quick.cut_offs - full.cut_offs <= close, settings
            assert np.abs(np.array(full.gaps_ms) - quick.gaps_ms.mean(axis=1)).max() <= 40


def test_the_shortcut_and_a_full_replay_agree_on_real_voices():
    ids = ["thinks-aloud", "number-with-gaps", "gives-an-address", "changes-their-mind"]
    plans = [library.load_call(id) for id in ids]
    turns = [turn for id in ids for turn in _find_pauses_in(id)[0]]
    for wait in (500, 950, 1150):
        settings = TIMER.but(wait_ms=wait)
        full = sum(replay(plan, settings).score.cut_offs for plan in plans)
        assert 0 <= try_one_setting(turns, settings).cut_offs - full <= 1, wait


def test_the_pauses_that_come_with_the_app_are_what_it_hears_today(monkeypatch):
    """If this fails, pauses are heard differently now. Raise the number in workers._fingerprint,
    run the `tune` command, move data/heard/*.json to calls/callers/heard, and run
    `web/demo.py --keep`."""
    monkeypatch.setattr(models, "kept_scores", dict)  # so that the model is really asked
    monkeypatch.setattr(models, "new_scores", {})
    plan = library.load_call("changes-their-mind")
    kept, _ = _find_pauses_in(plan.id)
    fresh = find_pauses([plan])
    assert [without_scores(turn) for turn in fresh] == [without_scores(turn) for turn in kept]
    # On another processor most scores are close, and now and then one is far off.
    assert np.median(np.abs(scores(fresh) - scores(kept))) < 0.1


def without_scores(turn: Turn) -> Turn:
    return replace(turn, stops=tuple(replace(stop, scores=()) for stop in turn.stops))


def scores(turns: list[Turn]) -> np.ndarray:
    return np.array([stop.scores for turn in turns for stop in turn.stops])


def test_the_callers_that_come_with_the_app_are_the_same_on_every_computer(monkeypatch):
    monkeypatch.setattr(models, "new_scores", {})
    settings = COMMON_SETTINGS.but(smart_turn=True, wait_ms=800, max_wait_ms=1500)
    replay(library.load_call("changes-their-mind"), settings)
    assert models.new_scores == {}, "all of Smart Turn's scores were kept"


def test_stopping_for_murmurs_against_stopping_for_people():
    plans = [load_caller(CALLERS_FOLDER / f"{n}.yaml") for n in ("says-mm-hm", "cuts-in")]
    sounds = find_sounds_over_agent(plans)
    touchy, calm = try_interrupt_settings(sounds, [100, 700])
    assert touchy.paused == touchy.murmurs == 5 and calm.paused == 0
    assert touchy.stop_ms < 250 < 700 < calm.stop_ms < 900
    assert touchy.missed == calm.missed == 0
