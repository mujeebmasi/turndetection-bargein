"""The demo on the web, which has to manage without the engine."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")

from helpers import quiet, voice

from turndetection_bargein.audio import FRAME, mulaw_decode, mulaw_encode
from turndetection_bargein.calls import library
from turndetection_bargein.replays.replay import replay

SCRIPT = Path(__file__).parent.parent / "web" / "demo.py"


@pytest.fixture(scope="module")
def demo():
    spec = importlib.util.spec_from_file_location("demo", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sound_can_be_put_together_again_from_its_pieces(demo):
    hello, bye = voice(200, seed=1), voice(100, seed=2)
    calls = [
        np.concatenate([hello, quiet(60), bye, quiet(20)]),
        np.concatenate([quiet(100), hello[: 2 * FRAME], quiet(40), hello[2 * FRAME :], bye]),
        quiet(80),
    ]
    pieces = demo.Pieces()
    runs = [pieces.runs(mulaw_encode(call)) for call in calls]
    kept = np.frombuffer(pieces.sound(), np.uint8).reshape(-1, FRAME)
    assert len(kept) == 1 + 10 + 5  # silence, hello and bye, however often they're heard
    assert runs[0] == [[1, 10], [0, 3], [11, 5], [0, 1]]
    for call, found in zip(calls, runs, strict=True):
        parts = [kept[[first + i * (first > 0) for i in range(count)]] for first, count in found]
        again = mulaw_decode(np.concatenate(parts).tobytes())
        assert np.array_equal(again, mulaw_decode(mulaw_encode(call)))


@pytest.mark.parametrize("smart_turn", [False, True])
@pytest.mark.parametrize("id", ["answers-early", "number-with-gaps"])
def test_a_wait_shorter_than_thinking_changes_nothing(demo, id, smart_turn):
    """So the demo has no replays of its own for those."""
    plan = library.load_call(id)
    usual = demo.COMMON_SETTINGS.but(smart_turn=smart_turn, max_wait_ms=1500)
    soonest = replay(plan, usual.but(wait_ms=demo.SOONEST))
    for wait_ms in (200, 500):
        sooner = replay(plan, usual.but(wait_ms=wait_ms))
        assert np.array_equal(sooner.agent, soonest.agent)
        assert np.array_equal(sooner.caller, soonest.caller)
    later = replay(plan, usual.but(wait_ms=demo.SOONEST + 100))
    assert not np.array_equal(later.agent, soonest.agent)


def test_every_slider_position_has_a_replay(demo):
    tuned = [demo.COMMON_SETTINGS.but(smart_turn=True, wait_ms=1050, max_wait_ms=1250)]
    waits = demo.wanted(talks_over=False, tuned=tuned)
    assert {"timer 200", "timer 1150", "smart 200 2000", "smart 1050 1250"} <= set(waits)
    assert "smart 1100 1000" not in waits
    assert waits["timer 1150"] == demo.COMMON_SETTINGS.but(wait_ms=1150)
    stops = demo.wanted(talks_over=True, tuned=tuned)
    assert stops["stop 400 700"] == demo.COMMON_SETTINGS.but(interrupt_ms=400)
