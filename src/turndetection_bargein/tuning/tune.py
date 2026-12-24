"""Step 2 of tuning: try hundreds of settings on the list of pauses, and pick the best.

Waiting longer cuts fewer callers off, and makes every reply slower. There's no way around
that. So the best setting is the shortest wait that stays under the share of cut-offs you're
willing to accept.

Replaying every call for every setting would take hours, and isn't needed. Whether a wait of
600 ms cuts someone off depends only on how long their pauses are, and how finished each one
sounds. So the settings are tried on the list from `pauses.py`. The winner is replayed in full,
to check that this shortcut told the truth.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from turndetection_bargein.settings import Settings
from turndetection_bargein.tuning.pauses import SoundOverAgent, Turn
from turndetection_bargein.turn_taking.engine import LISTEN_MS

# When the caller carries on, it takes a moment before that can be told from a click. An agent
# that starts within it still cuts in. In full replays it was 84 ms at most, and mostly 20.
BLIND_MS = 60


@dataclass(frozen=True)
class SettingsResult:
    """What a setting would have done to these turns, on average over the looks."""

    settings: Settings
    cut_offs: float
    turns: int
    gaps_ms: np.ndarray  # from the caller's last word to the agent's first: turns by looks

    @property
    def cut_off_share(self) -> float:
        return self.cut_offs / self.turns if self.turns else 0.0

    @property
    def gap_ms(self) -> float:
        return float(self.gaps_ms.mean())

    @property
    def slow_gap_ms(self) -> float:
        """Nine replies out of ten are quicker than this."""
        return float(np.percentile(self.gaps_ms, 90))


def starts_after(settings: Settings, scores: np.ndarray, think_ms: np.ndarray) -> np.ndarray:
    """How long after the caller goes quiet the agent's voice begins, if they stay quiet."""
    unsure = settings.smart_turn & (scores < settings.finished_score)
    wait = np.where(unsure, settings.max_wait_ms, settings.wait_ms)
    if settings.head_start:
        return np.maximum(wait, LISTEN_MS + think_ms)
    return wait + think_ms


def try_settings(turns: Sequence[Turn], settings: Iterable[Settings]) -> list[SettingsResult]:
    """What each of these settings would have done."""
    pauses = [(index, pause) for index, turn in enumerate(turns) for pause in turn.stops[:-1]]
    owner = np.array([index for index, _ in pauses], dtype=int)
    quiet = np.array([pause.quiet_ms for _, pause in pauses])[:, None]
    pause_scores = np.array([pause.scores for _, pause in pauses])
    end_scores = np.array([turn.stops[-1].scores for turn in turns])
    think = np.array([turn.think_ms for turn in turns], dtype=float)[:, None]
    found = []
    for chosen in settings:
        cut = np.zeros(end_scores.shape, dtype=bool)
        if len(pauses):
            starts = starts_after(chosen, pause_scores, think[owner])
            np.logical_or.at(cut, owner, starts < quiet + BLIND_MS)
        gaps = starts_after(chosen, end_scores, think)
        found.append(SettingsResult(chosen, float(cut.mean(axis=1).sum()), len(turns), gaps))
    return found


def try_one_setting(turns: Sequence[Turn], settings: Settings) -> SettingsResult:
    return try_settings(turns, [settings])[0]


# ------------------------------------------------------------------ trying everything

# The same for a timer and for Smart Turn. With coarser steps for one, the other looks better.
WAITS = (*range(200, 2001, 50), 2500, 3000)


def settings_to_try(base: Settings, smart_turn: bool) -> list[Settings]:
    """Everything worth trying. How sure Smart Turn has to be stays as it is in `base`: moving
    it helps on the calls it was moved for, and hardly on others."""
    if not smart_turn:
        return [base.but(smart_turn=False, wait_ms=wait, max_wait_ms=3000) for wait in WAITS]
    return [
        base.but(smart_turn=True, wait_ms=wait, max_wait_ms=longest)
        for wait in WAITS
        for longest in WAITS
        if longest >= wait
    ]


@dataclass(frozen=True)
class Tradeoffs:
    """The settings worth considering: nothing else is both quicker and safer."""

    points: tuple[SettingsResult, ...]  # from quick and rude to slow and polite

    def best(self, accept: float) -> SettingsResult:
        """The quickest that cuts off at most this share of turns (0 to 1), or the safest."""
        fine = [point for point in self.points if point.cut_off_share <= accept + 1e-9]
        if fine:
            return min(fine, key=lambda point: point.gap_ms)
        return min(self.points, key=lambda point: (point.cut_off_share, point.gap_ms))


def find_tradeoffs(turns: Sequence[Turn], settings: Iterable[Settings]) -> Tradeoffs:
    if not turns:
        raise ValueError("There are no turns to learn from")
    tried = try_settings(turns, settings)
    points: list[SettingsResult] = []
    # Of equals, prefer the setting that waits longest: it's safer with calls not seen yet.
    for point in sorted(tried, key=lambda p: (round(p.gap_ms), p.cut_offs, -p.settings.wait_ms)):
        if not points or point.cut_offs < points[-1].cut_offs - 1e-9:
            points.append(point)
    return Tradeoffs(tuple(points))


# ------------------------------------------------------------------ does it hold up?


@dataclass(frozen=True)
class UnseenResult:
    """How the chosen settings did on calls that weren't used to choose them."""

    cut_offs: float
    turns: int
    gap_ms: float

    @property
    def cut_off_share(self) -> float:
        return self.cut_offs / self.turns


def check_on_unseen_calls(
    turns: Sequence[Turn], settings: Sequence[Settings], accept: float
) -> UnseenResult | None:
    """Choose one of these settings on all calls but one, try it on that one, and go round.

    The number for the calls the settings were chosen on is always flattering. This one
    isn't, so it's the one to believe.
    """
    calls = sorted({turn.call for turn in turns})
    if len(calls) < 3:
        return None
    cut_offs, gaps = 0.0, []
    for left_out in calls:
        others = [turn for turn in turns if turn.call != left_out]
        chosen = find_tradeoffs(others, settings).best(accept).settings
        result = try_one_setting([turn for turn in turns if turn.call == left_out], chosen)
        cut_offs += result.cut_offs
        gaps.append(result.gaps_ms)
    return UnseenResult(cut_offs, len(turns), float(np.concatenate(gaps).mean()))


@dataclass(frozen=True)
class InterruptResult:
    interrupt_ms: int
    paused: int  # murmurs and noises that made the agent pause
    murmurs: int
    stop_ms: float | None  # how long it talks over someone who is interrupting
    missed: int  # interruptions too short to stop it
    interruptions: int


def try_interrupt_settings(
    sounds: Sequence[SoundOverAgent], values: Iterable[int]
) -> list[InterruptResult]:
    outcomes = []
    for interrupt_ms in values:
        needed = max(interrupt_ms, 1)
        first = [next((at for at, so_far in s.voiced if so_far >= needed), None) for s in sounds]
        wanted = [at for at, s in zip(first, sounds, strict=True) if s.kind == "interruption"]
        others = [at for at, s in zip(first, sounds, strict=True) if s.kind != "interruption"]
        stopped = [at for at in wanted if at is not None]
        outcomes.append(
            InterruptResult(
                interrupt_ms=interrupt_ms,
                paused=sum(at is not None for at in others),
                murmurs=len(others),
                stop_ms=float(np.median(stopped)) if stopped else None,
                missed=len(wanted) - len(stopped),
                interruptions=len(wanted),
            )
        )
    return outcomes
