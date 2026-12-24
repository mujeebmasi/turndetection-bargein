"""Step 1 of tuning: listen to every pause in the calls, once, and make a list of them.

Each pause is listened to several times, a few milliseconds apart, because Smart Turn is
jumpy: moving the same audio by 24 ms changes its mind about more than one pause in five. A
setting that only worked because of where a frame happened to start would be a bad choice.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from turndetection_bargein.audio import (
    FRAME_MS,
    SILENCE,
    frames,
    ms_to_samples,
    over_the_phone,
    samples_to_ms,
)
from turndetection_bargein.calls.call_plan import CallerLine, CallPlan
from turndetection_bargein.turn_taking.engine import LEAD_IN_MS, LISTEN_MS
from turndetection_bargein.turn_taking.speech_tracker import SpeechTracker

LOOKS_MS = (-24, -12, 0, 12, 24)  # how far the audio is moved for each look at a pause


@dataclass(frozen=True)
class Stop:
    """A place where the caller went quiet: in the middle of a turn, or at the end of it."""

    quiet_ms: float  # how long until they spoke again; infinite at the end
    scores: tuple[float, ...]  # how finished it sounded to Smart Turn (0 to 1), each look
    at_ms: float = 0.0  # when it began, from the start of the caller's line


@dataclass(frozen=True)
class Turn:
    call: str
    line: int
    text: str
    stops: tuple[Stop, ...]  # the last one is the end of the turn
    think_ms: float


def find_pauses(plans: Iterable[CallPlan], scorer=None, detector=None) -> list[Turn]:
    """Every turn in these calls, with its pauses, as the engine would hear them."""
    from turndetection_bargein.turn_taking.models import SmartTurn, SpeechDetector

    scorer = scorer or SmartTurn()
    turns = []
    for plan in plans:
        for index, line in enumerate(plan.lines):
            if line.wants_reply:
                stops = _find_stops(line, scorer, (detector or SpeechDetector)())
                think = plan.think_ms if line.think_ms is None else line.think_ms
                if stops:
                    turns.append(Turn(plan.id, index, line.text, stops, think))
    return turns


def _find_stops(line: CallerLine, scorer, detector) -> tuple[Stop, ...]:
    # What the engine does with this audio, with quiet before and after it.
    quiet = [SILENCE] * 25
    heard = [*quiet, *frames(over_the_phone(line.audio)), *quiet]
    tracker = SpeechTracker(detector)
    sounds = [sound for frame in heard if (sound := tracker.push(frame))]
    if not sounds:
        return ()
    audio = np.concatenate(heard)
    first = sounds[0].start_ms - LEAD_IN_MS
    stops = []
    for sound, following in zip(sounds, [*sounds[1:], None], strict=True):
        last = sound.end_ms + LISTEN_MS
        looks = [
            audio[ms_to_samples(max(0, first + shift)) : ms_to_samples(last + shift)]
            for shift in LOOKS_MS
        ]
        until = following.start_ms - sound.end_ms if following else np.inf
        scores = tuple(scorer.score(look) for look in looks)
        stops.append(Stop(until, scores, sound.end_ms - len(quiet) * FRAME_MS))
    return tuple(stops)


# ------------------------------------------------------------------ when to stop talking


@dataclass(frozen=True)
class SoundOverAgent:
    """Something the caller did while the agent was talking."""

    call: str
    line: int
    kind: str
    text: str
    voiced: tuple[tuple[float, float], ...]  # (when, voice so far), as the detector sees it
    length_ms: float


def find_sounds_over_agent(plans: Iterable[CallPlan], detector=None) -> list[SoundOverAgent]:
    from turndetection_bargein.turn_taking.models import SpeechDetector

    found = []
    for plan in plans:
        for index, line in enumerate(plan.lines):
            if line.kind == "turn":
                continue
            tracker = SpeechTracker((detector or SpeechDetector)())
            voiced, length = [], 0.0
            for frame in [*frames(over_the_phone(line.audio)), *[SILENCE] * 25]:
                tracker.push(frame)
                if tracker.sound and (not voiced or voiced[-1][1] < tracker.sound.voiced_ms):
                    voiced.append((tracker.now_ms, tracker.sound.voiced_ms))
                    length = tracker.sound.length_ms
            found.append(
                SoundOverAgent(plan.id, index, line.kind, line.text, tuple(voiced), length)
            )
    return found


def call_length_ms(plan: CallPlan) -> float:
    """Roughly how long a call is: everything both sides say, end to end."""
    said = sum(len(line.audio) for line in plan.lines)
    replies = [plan.opening, *(line.reply for line in plan.lines)]
    return samples_to_ms(said + sum(len(piece.audio) for reply in replies for piece in reply))
