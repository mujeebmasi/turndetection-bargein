"""Does the heavy work on several processor cores at once: replays, and listening to pauses.

What Smart Turn thought of a pause never changes. So it's written down in `data/heard`, and the
next tuning run starts at once. For the built-in callers it comes with the package.
"""

import hashlib
import json
import os
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, replace
from functools import cached_property

from turndetection_bargein.audio import wav_bytes
from turndetection_bargein.calls import library
from turndetection_bargein.calls.call_plan import CallPlan
from turndetection_bargein.calls.caller_script import CALLERS_FOLDER
from turndetection_bargein.processes import worker_pool
from turndetection_bargein.replays import timeline
from turndetection_bargein.replays.replay import PhoneLine, replay
from turndetection_bargein.replays.score import Score
from turndetection_bargein.settings import Settings
from turndetection_bargein.tuning.pauses import (
    LOOKS_MS,
    SoundOverAgent,
    Stop,
    Turn,
    find_pauses,
    find_sounds_over_agent,
)

OUT_OF_MEMORY = (
    "A helper process was stopped, most likely because the memory ran out. Close a program or "
    "two and try again."
)


@dataclass(frozen=True)
class RenderedReplay:
    """A replay as the dashboard shows it, and as it sounds."""

    timeline: dict
    wav: bytes


class WorkerPool:
    """Keeps a few processes ready, with the models loaded."""

    def __init__(self, most: int = 5) -> None:
        self.count = max(1, min(most, (os.cpu_count() or 2) // 2))

    @cached_property
    def pool(self) -> ProcessPoolExecutor:
        return worker_pool(self.count)

    def warm_up(self) -> None:
        """Start the processes now, so the first replay doesn't have to wait for them."""
        for _ in range(self.count):
            self._submit(_load_models)

    def _submit(self, work: Callable, *details: object) -> Future:
        try:
            return self.pool.submit(work, *details)
        except BrokenProcessPool:  # one of them was stopped, and that ends them all
            del self.__dict__["pool"]
            return self.pool.submit(work, *details)

    def close(self) -> None:
        if "pool" in self.__dict__:
            self.pool.shutdown(wait=False, cancel_futures=True)
            del self.__dict__["pool"]

    def __enter__(self) -> "WorkerPool":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def make_replay(
        self,
        id: str,
        settings: Settings,
        line: PhoneLine | None = None,
        think_ms: float | None = None,
    ) -> "Future[RenderedReplay]":
        """Make a call again, to be looked at and listened to."""
        return self._submit(_make_replay, id, settings, line, think_ms)

    def score_calls(
        self,
        ids: Sequence[str],
        settings: Settings,
        line: PhoneLine | None = None,
        think_ms: float | None = None,
    ) -> dict[str, Score]:
        """Replay each call with these settings, and say how it went."""
        jobs = [self._submit(_score, id, settings, line, think_ms) for id in ids]
        return {id: job.result() for id, job in zip(ids, jobs, strict=True)}

    def find_pauses(
        self, ids: Iterable[str], think_ms: float | None = None
    ) -> tuple[list[Turn], list[SoundOverAgent]]:
        """Every turn in these calls and every sound over the agent, for the tuner."""
        turns, sounds = [], []
        for job in [self._submit(_find_pauses_in, id) for id in ids]:
            heard_turns, heard_sounds = job.result()
            turns += heard_turns
            sounds += heard_sounds
        if think_ms is not None:
            turns = [replace(turn, think_ms=think_ms) for turn in turns]
        return turns, sounds


def _load_models() -> None:
    from turndetection_bargein.turn_taking.models import SpeechDetector

    SpeechDetector()
    time.sleep(0.2)  # long enough for the next of these to need a process of its own


def _make_replay(
    id: str, settings: Settings, line: PhoneLine | None, think_ms: float | None
) -> RenderedReplay:
    plan = library.load_call(id)
    result = replay(plan.thinking_for(think_ms), settings, line)
    if plan.source == "recording":
        # The original could only be measured by its sound, so the replay is measured the
        # same way. Two rulers would show differences that aren't there.
        said, replies = timeline.caller_blocks(result), timeline.agent_blocks(result)
        drawn = timeline.of_recording(result.caller, result.agent, said, replies)
    else:
        drawn = timeline.of_replay(result)
    return RenderedReplay(drawn, wav_bytes(result.caller, result.agent))


def _score(id: str, settings: Settings, line: PhoneLine | None, think_ms: float | None) -> Score:
    return replay(library.load_call(id).thinking_for(think_ms), settings, line).score


# ------------------------------------------------------------------ listening, once


def _find_pauses_in(id: str) -> tuple[list[Turn], list[SoundOverAgent]]:
    plan = library.load_call(id)
    name = f"{_fingerprint(plan)}.json"
    path = library.data_folder() / "heard" / name
    if (shipped := CALLERS_FOLDER / "heard" / name).exists():
        path = shipped
    if path.exists():
        kept = json.loads(path.read_text("utf-8"))
        turns = [_read_turn(plan, **turn) for turn in kept["turns"]]
        return turns, [_read_sound(**sound) for sound in kept["over"]]
    turns, sounds = find_pauses([plan]), find_sounds_over_agent([plan])
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = {"turns": [asdict(turn) for turn in turns], "over": [asdict(o) for o in sounds]}
    unfinished = path.with_suffix(f".{os.getpid()}")
    unfinished.write_text(json.dumps(kept), encoding="utf-8")
    unfinished.replace(path)  # so that nobody ever reads half a file
    return turns, sounds


def _read_turn(plan: CallPlan, stops: list[dict], **rest) -> Turn:
    found = [Stop(**{**stop, "scores": tuple(stop["scores"])}) for stop in stops]
    turn = Turn(stops=tuple(found), **rest)
    think_ms = plan.lines[turn.line].think_ms
    return replace(turn, think_ms=plan.think_ms if think_ms is None else think_ms)


def _read_sound(voiced: list[list[float]], **rest) -> SoundOverAgent:
    return SoundOverAgent(voiced=tuple((at, so_far) for at, so_far in voiced), **rest)


def _fingerprint(plan: CallPlan) -> str:
    # The number in front goes up when pauses are heard differently, so nothing old gets used.
    digest = hashlib.sha256(f"4 {plan.id} {LOOKS_MS}".encode())
    for line in plan.lines:
        digest.update(f"{line.kind} {line.text}".encode())
        digest.update(line.audio.tobytes())
    return digest.hexdigest()[:24]
