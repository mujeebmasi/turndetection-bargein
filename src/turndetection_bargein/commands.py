"""What each command does. `cli.py` reads the options and calls one of these.

Some functions import what they need themselves: the `demo` command shouldn't have to load the
phone code, or fail because it isn't installed.
"""

import argparse
from pathlib import Path

from turndetection_bargein import how_to
from turndetection_bargein.audio import write_wav
from turndetection_bargein.calls import library
from turndetection_bargein.calls.importer import ImportProblem
from turndetection_bargein.replays.workers import WorkerPool
from turndetection_bargein.settings import COMMON_SETTINGS, Settings
from turndetection_bargein.tuning.platforms import snippets
from turndetection_bargein.turn_taking.engine import LISTEN_MS


def demo_command(options: argparse.Namespace) -> None:
    """Every built-in caller, with a common setup and with the settings the tuner finds."""
    ids = library.built_in_ids()
    with WorkerPool() as workers:
        print("Listening to ten difficult callers (about 20 seconds the first time)...")
        found = _find_best(workers, ids, COMMON_SETTINGS, accept=0.05)
        best = found["best"].settings
        before, after = workers.score_calls(ids, COMMON_SETTINGS), workers.score_calls(ids, best)
    print(f"\n  {'':34}{'500 ms timer':>22}   {'tuned':>22}")
    print(f"  {'':34}{'cut off  reply after':>22}   {'cut off  reply after':>22}")
    for id in ids:
        cells = "   ".join(f"{_cell([scores[id]]):>22}" for scores in (before, after))
        print(f"  {library.load_call(id).name:34}{cells}")
    cells = "   ".join(f"{_cell(scores.values()):>22}" for scores in (before, after))
    print(f"  {'Together':34}{cells}")
    print(f"\nTuned: {best.describe()}")
    print(f"Open the dashboard to hear them:  {how_to('serve')}")


def replay_command(options: argparse.Namespace) -> None:
    """Make one call again with other settings, and print what happened."""
    from turndetection_bargein.replays.replay import PhoneLine, replay
    from turndetection_bargein.replays.timeline import transcript

    plan = _find_call(options.call).thinking_for(options.think)
    line = PhoneLine(options.delay, options.loss / 100, options.noise, options.echo / 100)
    result = replay(plan, _settings(options), line)
    print(transcript(result))
    print(f"\n{result.settings.describe()}: {_summary(result.score)}")
    if options.out:
        write_wav(options.out, result.caller, result.agent)
        print(f"Saved {options.out} (caller left, agent right)")


def import_command(options: argparse.Namespace) -> None:
    """Add the recording of a real call, so that it can be replayed."""
    from turndetection_bargein.calls.importer import vapi_think_ms
    from turndetection_bargein.speech import Transcriber

    think_ms = options.think
    if options.vapi:
        think_ms = vapi_think_ms(Path(options.vapi).read_text("utf-8"))
        if think_ms is None:
            print("That Vapi file has no timings in it, so the thinking time is estimated.")
    transcriber = None
    if options.words:
        transcriber = Transcriber()
    call = library.add_recording(
        options.file,
        options.name or "",
        agent_channel=_channel(options.agent),
        their_wait_ms=options.their_wait,
        think_ms=think_ms,
        transcriber=transcriber,
    )
    plan = library.load_call(call.id)
    print(f"Added {call.id}")
    print(f"{len(plan.lines)} things the caller said, {plan.think_ms:.0f} ms to think")
    print(f"Hear it with another setting:  {how_to(f'replay {call.id} --wait 800')}")
    print(f"Find the best settings for it:  {how_to(f'tune {call.id}')}")


def measure_command(options: argparse.Namespace) -> None:
    """Say how a recorded call went. Nothing is replayed."""
    from turndetection_bargein.calls.importer import two_sides
    from turndetection_bargein.calls.measure import measure

    found = measure(*two_sides(options.file, _channel(options.agent)))
    print(f"{found.length_ms / 1000:.0f} seconds")
    if found.gaps:
        slow = found.gap(90)
        print(f"  replies        {len(found.gaps)}, half within {found.gap():.0f} ms, "
              f"nine in ten within {slow:.0f} ms")  # fmt: skip
    print(f"  cut off        {found.cut_turns} of {found.turns} turns")
    if found.stops:
        print(f"  interruptions  {len(found.stops)}, stopped after {found.stop_ms:.0f} ms")
    if found.ignored:
        print(f"  talked over    {len(found.ignored)}")
    print(f"  false stops    {len(found.false_stops)}, after murmurs or noise")
    print(f"  dead air       {len(found.dead_air)} silences of 2 s or more")


def _find_best(
    workers, ids: list[str], base: Settings, accept: float, think_ms: float | None = None
) -> dict:
    """Listen to every pause in these calls, then find the best timer and the best Smart Turn."""
    from turndetection_bargein.tuning.tune import (
        check_on_unseen_calls,
        find_tradeoffs,
        settings_to_try,
    )

    turns, sounds = workers.find_pauses(ids, think_ms)
    if not turns:
        raise ImportProblem("There are no caller turns in these calls to learn from.")
    found = {"turns": turns, "sounds": sounds}
    for name, smart in (("timer", False), ("smart", True)):
        settings = settings_to_try(base, smart)
        found[name] = find_tradeoffs(turns, settings).best(accept)
        found[f"{name}_unseen"] = check_on_unseen_calls(turns, settings, accept)
    options = [found["timer"], found["smart"]]
    # Smart Turn has to earn its place: a plain timer wins if it's as quick.
    found["best"] = min(options, key=lambda o: (o.cut_off_share > accept, round(o.gap_ms / 25)))
    return found


def tune_command(options: argparse.Namespace) -> None:
    """Find the best settings for some calls, and print them next to the runner-up."""
    ids = _check_names(
        options.calls or [call.id for call in library.saved_calls()] or library.built_in_ids()
    )
    accept = options.accept / 100
    base = Settings(head_start=not options.no_head_start)
    with WorkerPool() as workers:
        print(f"Listening to {len(ids)} calls...")
        found = _find_best(workers, ids, base, accept, options.think)
        best = found["best"].settings
        check = workers.score_calls(ids, best, think_ms=options.think)
    pauses = sum(len(turn.stops) - 1 for turn in found["turns"])
    print(f"{len(found['turns'])} turns with {pauses} pauses in them. "
          f"Accepting {options.accept:g}% cut-offs:\n")  # fmt: skip
    print(f"  {'':12}{'cut off':>9}{'reply after':>13}{'on unseen calls':>28}")
    for name, label in (("timer", "Plain timer"), ("smart", "Smart Turn")):
        point, unseen = found[name], found[f"{name}_unseen"]
        after = f"{unseen.cut_off_share:.0%} cut off, {unseen.gap_ms:.0f} ms" if unseen else "-"
        print(f"  {label:12}{point.cut_off_share:>9.0%}{point.gap_ms:>10.0f} ms{after:>28}")
        print(f"  {'':12}{point.settings.describe()}")
    cut, turns = sum(s.cut_offs for s in check.values()), sum(s.turns for s in check.values())
    print(f"\nBest: {best.describe()}")
    print(f"Replayed in full with it: {cut} of {turns} turns cut off")
    if pauses < 30:
        print(f"{pauses} pauses is not many. Add more calls before you trust this.")
    think = max(turn.think_ms for turn in found["turns"])
    if base.head_start and best.wait_ms <= LISTEN_MS + think:
        print(f"Your agent needs {think:.0f} ms to think, so waiting up to "
              f"{LISTEN_MS + think:.0f} ms costs nothing.")  # fmt: skip
    if options.show:
        for snippet in snippets(best):
            if snippet.platform.lower() == options.show:
                print(f"\n{snippet.platform}\n{snippet.code}\n{snippet.note}")


def test_command(options: argparse.Namespace) -> int:
    """Replay the calls with these settings. The exit code is 1 if a limit was passed."""
    settings = _settings(options)
    ids = _check_names(options.calls or library.built_in_ids())
    with WorkerPool() as workers:
        scores = workers.score_calls(ids, settings, think_ms=options.think)
    turns = sum(score.turns for score in scores.values())
    cut = sum(score.cut_offs for score in scores.values()) / max(1, turns)
    gaps = [gap for score in scores.values() for gap in score.gaps_ms]
    gap = sum(gaps) / max(1, len(gaps))
    stops = sum(score.false_stops for score in scores.values())
    print(settings.describe())
    checks = [
        ("cut-offs", f"{cut:.1%}", cut * 100 <= options.max_cut_offs, f"{options.max_cut_offs:g}%"),
        ("reply after", f"{gap:.0f} ms", gap <= options.max_gap, f"{options.max_gap:g} ms"),
        ("false stops", f"{stops}", stops <= options.max_false_stops, options.max_false_stops),
    ]
    for name, value, fine, limit in checks:
        print(f"  {'ok  ' if fine else 'FAIL'}  {name:12} {value:>8}   (limit {limit})")
    return 0 if all(fine for _, _, fine, _ in checks) else 1


def stress_command(options: argparse.Namespace) -> int:
    """Run many made-up calls, or with --seed one of them, step by step."""
    from turndetection_bargein.stress_test.made_up_calls import make_call
    from turndetection_bargein.stress_test.rules import broken_rules
    from turndetection_bargein.stress_test.run import shrink, stress

    if options.seed is not None:
        case = make_call(options.seed)
        problems = broken_rules(case.run())
        if not problems:
            print(f"Seed {options.seed} is fine")
            return 0
        case = shrink(case)
        result = case.run()
        print(f"{case.settings}\n{case.line}")
        for event in result.events:
            print(f"{event.at_ms:>8.0f} ms  {event.what} {event.detail}")
        print(*broken_rules(result), sep="\n")
        return 1
    report = stress(options.calls, options.first)
    hours = report.talk_ms / 3_600_000
    print(f"{report.calls} calls, {hours:.1f} hours of phone time, in {report.took_s:.0f} s")
    for failure in report.failures[:10]:
        print(f"  seed {failure.seed}: {failure.problems[0]}")
    print(f"{len(report.failures)} broke a rule" if report.failures else "No rule was broken")
    return 1 if report.failures else 0


def record_command(options: argparse.Namespace) -> None:
    from turndetection_bargein.calls.record_caller import record

    for path in options.scripts:
        print(f"Recording {path}...")
        print(f"Saved {record(path)}")


def setup_command(options: argparse.Namespace) -> None:
    from turndetection_bargein import speech

    for model in (speech.TRANSCRIBER, speech.KRISTIN, *([speech.KOKORO] if options.all else [])):
        if speech.installed(model):
            print(f"  {model.name}: already here")
            continue

        def show(done: int, total: int, model=model) -> None:
            share = f"{done / total:.0%}" if total else ""
            print(f"\r  {model.name} ({model.what}, {model.megabytes} MB) {share}   ", end="")

        speech.download(model, show)
        print()
    print("Ready.")


def serve_command(options: argparse.Namespace) -> None:
    from turndetection_bargein.dashboard.server import serve

    serve(port=options.port, open_browser=not options.no_browser)


def rehearse_command(options: argparse.Namespace) -> None:
    from turndetection_bargein.live.rehearsal import rehearse

    names = options.callers or ["thinks-aloud"]
    rehearse(names, options.port, _settings(options), options.tunnel, options.out)


def phone_command(options: argparse.Namespace) -> None:
    from turndetection_bargein.live.phone import answer_calls, check

    if options.check:
        check(options.call, options.port)
    else:
        answer_calls(options.call, options.port, _settings(options))


# ------------------------------------------------------------------ printing


def _cell(scores) -> str:
    """One cell of the demo's table: "3 of 5  824 ms"."""
    scores = list(scores)
    gaps = [gap for score in scores for gap in score.gaps_ms]
    cut, turns = sum(s.cut_offs for s in scores), sum(s.turns for s in scores)
    return f"{cut or '-'} of {turns}  {sum(gaps) / max(1, len(gaps)):.0f} ms"


def _summary(score) -> str:
    """How a replay went, in one line."""
    gap = sum(score.gaps_ms) / max(1, len(score.gaps_ms))
    parts = [f"{score.cut_offs} of {score.turns} turns cut off", f"replies after {gap:.0f} ms"]
    if score.backchannels:
        parts.append(f"{score.false_stops} of {score.backchannels} murmurs stopped the agent")
    if score.repeats:
        parts.append(f"the caller had to ask again {score.repeats} times")
    return ", ".join(parts)


def _channel(side: str | None) -> int | None:
    return {None: None, "left": 0, "right": 1}[side]


def _check_names(ids: list[str]) -> list[str]:
    """Checks the names before any work is started for them."""
    for id in ids:
        library.load_call(id)
    return ids


def _find_call(name: str):
    """A call by its id, or a caller's script by its path."""
    from turndetection_bargein.calls.caller_script import load_caller

    if name.endswith((".yaml", ".yml")):
        return load_caller(name)
    return library.load_call(name)


def _settings(options: argparse.Namespace) -> Settings:
    """The usual settings, with the changes asked for on the command line."""
    settings = Settings()
    changes = {
        "wait_ms": options.wait,
        "max_wait_ms": options.max_wait,
        "finished_score": options.finished_score,
        "interrupt_ms": options.interrupt,
        "backchannel_ms": options.murmur,
    }
    changes = {name: value for name, value in changes.items() if value is not None}
    if options.timer:
        changes["smart_turn"] = False
    if options.no_head_start:
        changes["head_start"] = False
    if "wait_ms" in changes and "max_wait_ms" not in changes:
        changes["max_wait_ms"] = max(settings.max_wait_ms, changes["wait_ms"])
    return settings.but(**changes)
