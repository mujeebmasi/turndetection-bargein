"""The `stress` command: runs thousands of made-up calls and reports the ones that broke a rule."""

import os
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace

from turndetection_bargein.processes import worker_pool
from turndetection_bargein.stress_test.made_up_calls import MadeUpCall, make_call
from turndetection_bargein.stress_test.rules import broken_rules


@dataclass(frozen=True)
class Failure:
    seed: int
    problems: list[str]


@dataclass(frozen=True)
class Report:
    calls: int
    talk_ms: float
    took_s: float
    failures: list[Failure]


def check_call(seed: int) -> tuple[float, Failure | None]:
    try:
        result = make_call(seed).run()
        problems = broken_rules(result)
    except Exception as error:  # a crash is a broken rule too
        return 0.0, Failure(seed, [f"crashed: {type(error).__name__}: {error}"])
    return result.length_ms, Failure(seed, problems) if problems else None


def stress(calls: int, first_seed: int = 0, workers: int | None = None) -> Report:
    began = time.perf_counter()
    workers = workers or max(1, min(6, (os.cpu_count() or 2) // 2))
    seeds = range(first_seed, first_seed + calls)
    if workers == 1:
        results = [check_call(seed) for seed in seeds]
    else:
        with worker_pool(workers) as pool:
            results = list(pool.map(check_call, seeds, chunksize=max(1, calls // (workers * 8))))
    return Report(
        calls,
        sum(length for length, _ in results),
        time.perf_counter() - began,
        [failure for _, failure in results if failure],
    )


def shrink(call: MadeUpCall) -> MadeUpCall:
    """The smallest call that still breaks the same rule: fewer lines, a simpler phone line."""
    rule = broken_rules(call.run())[0].split(":")[0]

    def still_fails(smaller: MadeUpCall) -> bool:
        try:
            return any(problem.startswith(rule) for problem in broken_rules(smaller.run()))
        except Exception:
            return False

    simpler = True
    while simpler:
        simpler = False
        for smaller in _simpler_versions(call):
            if still_fails(smaller):
                call, simpler = smaller, True
                break
    return call


def _simpler_versions(call: MadeUpCall) -> Iterator[MadeUpCall]:
    plan = call.plan
    for index in range(len(plan.lines)):
        lines = plan.lines[:index] + plan.lines[index + 1 :]
        if lines:
            yield replace(call, plan=replace(plan, lines=lines))
    if plan.opening:
        yield replace(call, plan=replace(plan, opening=()))
    for index, line in enumerate(plan.lines):
        if len(line.reply) > 1:
            shorter = replace(line, reply=line.reply[:1])
            lines = [*plan.lines[:index], shorter, *plan.lines[index + 1 :]]
            yield replace(call, plan=replace(plan, lines=lines))
    if call.line.loss:
        yield replace(call, line=replace(call.line, loss=0.0))
    if call.line.delay_ms:
        yield replace(call, line=replace(call.line, delay_ms=0))
    if call.settings.head_start:
        yield replace(call, settings=call.settings.but(head_start=False))
    if call.settings.smart_turn:
        yield replace(call, settings=call.settings.but(smart_turn=False))
