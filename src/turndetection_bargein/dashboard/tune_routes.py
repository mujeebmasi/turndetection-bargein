"""What the Tune page asks: the best settings for some calls, and a check of the choice."""

import asyncio

import numpy as np
from fastapi import FastAPI

from turndetection_bargein.calls import library
from turndetection_bargein.calls.importer import ImportProblem
from turndetection_bargein.dashboard.requests import CheckRequest, SettingsRequest, TuneRequest
from turndetection_bargein.replays.workers import WorkerPool
from turndetection_bargein.settings import COMMON_SETTINGS, Settings
from turndetection_bargein.tuning.platforms import snippets
from turndetection_bargein.tuning.tune import (
    SettingsResult,
    check_on_unseen_calls,
    find_tradeoffs,
    settings_to_try,
    try_interrupt_settings,
    try_one_setting,
)


def add_tune_routes(app: FastAPI, workers: WorkerPool) -> None:
    def which(calls: list[str]) -> list[str]:
        return calls or library.built_in_ids()

    @app.post("/api/tune")
    async def tuning(wanted: TuneRequest) -> dict:
        ids = which(wanted.calls)
        turns, sounds_over = await asyncio.to_thread(workers.find_pauses, ids, wanted.think_ms)
        if not turns:
            raise ImportProblem("There's nothing in these calls to learn from.")
        base = Settings(head_start=wanted.head_start)
        stops = try_interrupt_settings(sounds_over, range(100, 1001, 100)) if sounds_over else []
        timer, smart = (find_tradeoffs(turns, settings_to_try(base, on)) for on in (False, True))
        return {
            "calls": len(ids),
            "turns": len(turns),
            "pauses": sum(len(turn.stops) - 1 for turn in turns),
            "think_ms": float(np.median([turn.think_ms for turn in turns])),
            "common": _point(
                try_one_setting(turns, COMMON_SETTINGS.but(head_start=wanted.head_start))
            ),
            "timer": [_point(p) for p in timer.points],
            "smart": [_point(p) for p in smart.points],
            "stops": [vars(stop) for stop in stops],
        }

    @app.post("/api/tune/check")
    async def check(wanted: CheckRequest) -> dict:
        """Does the choice hold up? On calls it wasn't chosen on, and in a full replay."""
        ids, settings = which(wanted.calls), wanted.settings.settings()

        def work() -> dict:
            turns, _ = workers.find_pauses(ids, wanted.think_ms)
            tried = settings_to_try(settings, settings.smart_turn)
            unseen = check_on_unseen_calls(turns, tried, wanted.accept)
            scores = workers.score_calls(ids, settings, think_ms=wanted.think_ms)
            return {
                "unseen": unseen
                and {"cut_off_share": unseen.cut_off_share, "gap_ms": unseen.gap_ms},
                "replayed": {
                    "cut_offs": sum(score.cut_offs for score in scores.values()),
                    "turns": sum(score.turns for score in scores.values()),
                },
            }

        return await asyncio.to_thread(work)

    @app.post("/api/export")
    def export(wanted: SettingsRequest) -> list[dict]:
        return [vars(snippet) for snippet in snippets(wanted.settings())]


def _point(outcome: SettingsResult) -> dict:
    return {
        "gap_ms": outcome.gap_ms,
        "slow_gap_ms": outcome.slow_gap_ms,
        "cut_offs": outcome.cut_offs,
        "cut_off_share": outcome.cut_off_share,
        "settings": outcome.settings.as_dict(),
    }
