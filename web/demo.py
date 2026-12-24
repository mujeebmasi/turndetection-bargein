"""The demo: the Calls and Tune pages for anyone with a browser, with nothing to install.

    uv run python web/demo.py            # writes web/demo, in a few minutes
    uv run python web/demo.py --keep     # and keeps Smart Turn's scores, see below

A website can't run the engine. So every replay that the demo's sliders can ask for is made
here, and written down next to a copy of the page. `src/demo.ts` reads it all back.

The sound would be the heavy part: a thousand replays of almost a minute each. But they play
the same voices, only at other moments. So every different 20 ms of sound is kept once, and a
replay is a list of which piece is heard when.

Smart Turn's scores can differ a little from one computer to the next, and this usually runs on
one of GitHub's. So the scores these replays need come with the app, and `--keep` writes them
again. That's needed after changing a caller, the model, or how pauses are heard.
"""

import argparse
import json
import os
import shutil
import tempfile
import time
from itertools import groupby
from pathlib import Path

from turndetection_bargein.audio import FRAME, SILENCE, mulaw_encode
from turndetection_bargein.calls import library
from turndetection_bargein.dashboard.server import PAGE, create_app
from turndetection_bargein.processes import worker_pool
from turndetection_bargein.replays import timeline
from turndetection_bargein.replays.replay import replay
from turndetection_bargein.settings import COMMON_SETTINGS, Settings
from turndetection_bargein.turn_taking.models import KEPT_SCORES, SMART_TURN, new_scores

HERE = Path(__file__).parent
SITE = "https://mujeebmasi.github.io/turndetection-bargein/"

# What the demo's sliders can be set to. `nearest` in src/demo.ts has to agree.
WAITS, SMART_WAITS = range(200, 2001, 50), range(200, 2001, 100)
INTERRUPTS, MURMURS = range(100, 1001, 100), range(100, 1501, 100)
ACCEPTED = range(31)  # percent
SOONEST = 800  # ms, to prepare a reply. With any shorter wait it's the same call.


def name(settings: Settings) -> str:
    """What this replay is called in the file, for a caller who doesn't talk over the agent."""
    if settings.smart_turn:
        return f"smart {settings.wait_ms} {settings.max_wait_ms}"
    return f"timer {settings.wait_ms}"


def wanted(talks_over: bool, tuned: list[Settings]) -> dict[str, Settings]:
    """Every replay the sliders can ask for. With callers who talk over the agent, what matters
    is when it stops talking, so that's all the demo can change for them."""
    if talks_over:
        return {
            f"stop {interrupt} {murmur}": COMMON_SETTINGS.but(
                interrupt_ms=interrupt, backchannel_ms=murmur
            )
            for interrupt in INTERRUPTS
            for murmur in MURMURS
        }
    timers = [COMMON_SETTINGS.but(wait_ms=wait) for wait in WAITS]
    smart = [
        COMMON_SETTINGS.but(smart_turn=True, wait_ms=wait, max_wait_ms=longest)
        for wait in SMART_WAITS
        for longest in SMART_WAITS
        if longest >= wait
    ]
    return {
        name(settings): settings.but(
            wait_ms=max(SOONEST, settings.wait_ms), max_wait_ms=max(SOONEST, settings.max_wait_ms)
        )
        for settings in [*timers, *smart, *tuned]
    }


def make(job: tuple[str, Settings]) -> tuple[tuple[dict, bytes, bytes], dict[str, float]]:
    """One replay, and the scores that Smart Turn has had to work out so far."""
    id, settings = job
    result = replay(library.load_call(id), settings)
    drawn = timeline.of_replay(result)
    del drawn["peaks"]  # the page works these out from the sound
    sound = mulaw_encode(result.caller), mulaw_encode(result.agent)
    return (drawn, *sound), dict(new_scores)


class Pieces:
    """Every different 20 ms of sound, once. The first is silence."""

    def __init__(self) -> None:
        self.places = {mulaw_encode(SILENCE): 0}

    def runs(self, sound: bytes) -> list[list[int]]:
        """The sound as [first piece, how many]: that many in a row, or that much silence."""
        found: list[list[int]] = []
        for at in range(0, len(sound), FRAME):
            piece = self.places.setdefault(sound[at : at + FRAME], len(self.places))
            first, count = found[-1] if found else (None, 0)
            if first is not None and piece == (first and first + count):
                found[-1][1] += 1
            else:
                found.append([piece, 1])
        return found

    def sound(self) -> bytes:
        return b"".join(self.places)


def best_for(tuning: dict, accept: float) -> dict:
    """The page's choice among the settings. See `pick` in src/tune/tune-page.tsx."""

    def quickest(points: list[dict]) -> dict:
        fine = [point for point in points if point["cut_off_share"] <= accept + 1e-9]
        return fine[0] if fine else points[-1]

    def rank(point: dict) -> int:
        return (point["cut_off_share"] > accept + 1e-9) * 10**6 + int(point["gap_ms"] / 25 + 0.5)

    timer, smart = quickest(tuning["timer"]), quickest(tuning["smart"])
    return (smart if rank(smart) < rank(timer) else timer)["settings"]


def ask_the_dashboard() -> tuple[dict, dict[str, dict]]:
    """What the real dashboard says about the callers, and about the best settings for them."""
    from fastapi.testclient import TestClient

    headers = {"x-from-our-page": "1"}
    with TestClient(create_app(), "http://localhost:8080", headers=headers) as page:

        def ask(path: str, body: dict | None = None):
            answer = page.get(path) if body is None else page.post(path, json=body)
            return answer.raise_for_status().json()

        listed = ask("/api/calls")
        calls = {}
        for caller in listed["callers"]:
            call = ask(f"/api/calls/{caller['id']}")
            del call["before"]
            calls[caller["id"]] = {
                "call": call,
                "pauses": ask(f"/api/calls/{caller['id']}/pauses"),
            }
        tuning = ask("/api/tune", {"calls": [], "head_start": True})
        checks, snippets, replayed = [], {}, {}
        for percent in ACCEPTED:
            settings = best_for(tuning, percent / 100)
            check = {"calls": [], "settings": settings, "accept": percent / 100}
            checks.append(ask("/api/tune/check", check))
            name = json.dumps(settings)
            replayed[name] = settings
            snippets[name] = ask("/api/export", settings)
        best = [
            {"settings": settings, "snippets": snippets[name]}
            for name, settings in replayed.items()
        ]
        return {"calls": listed, "tuning": tuning, "checks": checks, "best": best}, calls


def build(to: Path) -> dict[str, float]:
    """Returns the scores that didn't come with the app."""
    shutil.rmtree(to, ignore_errors=True)
    shutil.copytree(PAGE, to, ignore=shutil.ignore_patterns("microphone.js"))
    (to / "calls").mkdir()

    print("Asking the dashboard about its callers and their best settings")
    answers, calls = ask_the_dashboard()
    tuned = [Settings(**best["settings"]) for best in answers["best"]]
    (to / "tune.json").write_text(_short(answers), encoding="utf-8", newline="\n")
    _open_to_everyone(to / "index.html", [name(best) for best in tuned if best.smart_turn])

    where = {
        id: {"before": COMMON_SETTINGS} | wanted(bool(found["pauses"]["over"]), tuned)
        for id, found in calls.items()
    }
    jobs = [(id, settings) for id in calls for settings in dict.fromkeys(where[id].values())]
    print(f"Making {len(jobs)} replays")
    new = {}
    with worker_pool(max(1, min(6, os.cpu_count() or 1))) as pool:
        results = zip(jobs, pool.map(make, jobs, chunksize=4), strict=True)
        for id, group in groupby(results, key=lambda one: one[0][0]):
            made = {}
            for (_, settings), (result, scores) in group:
                made[settings] = result
                new |= scores
            content = calls[id] | pack(where[id], made)
            pieces = content.pop("pieces")
            (to / "calls" / f"{id}.json").write_text(_short(content), "utf-8", newline="\n")
            (to / "calls" / f"{id}.ulaw").write_bytes(pieces)
            print(f"  {id}: {len(content['replays'])} different calls, {len(pieces) / 1e6:.1f} MB")
        # The dashboard has replayed every caller with the best settings, to count the cut-offs.
        checked = [(id, best) for id in calls for best in tuned if best not in where[id].values()]
        for _, scores in pool.map(make, checked):
            new |= scores
    return new


def pack(where: dict[str, Settings], made: dict[Settings, tuple]) -> dict:
    """Every replay of one caller, with each of them and each bit of sound kept only once."""
    pieces, places, kept = Pieces(), {}, {}
    for settings, (drawn, caller, agent) in made.items():
        drawn["runs"] = {"caller": pieces.runs(caller), "agent": pieces.runs(agent)}
        places[settings] = kept.setdefault(_short(drawn), len(kept))
    return {
        "where": {name: places[settings] for name, settings in where.items()},
        "replays": [json.loads(replay) for replay in kept],
        "pieces": pieces.sound(),
    }


def _short(content: object) -> str:
    return json.dumps(content, separators=(",", ":"))


def _open_to_everyone(index: Path, tuned: list[str]) -> None:
    """Tells the page that it's the demo, and other sites what to show for a link to it."""
    about = "Move a slider, and hear what a voice agent would have done to ten difficult callers."
    head = f"""
    <meta name="description" content="{about}" />
    <meta property="og:title" content="Turn detection and barge-in, tested on phone calls" />
    <meta property="og:description" content="{about}" />
    <meta property="og:image" content="{SITE}preview.png" />
    <meta property="og:url" content="{SITE}" />
    <meta name="twitter:card" content="summary_large_image" />
    <script>window.DEMO = {_short({"tuned": tuned})};</script>
  </head>"""
    page = index.read_text(encoding="utf-8")
    assert page.count("</head>") == 1
    index.write_text(page.replace("</head>", head.strip()), encoding="utf-8", newline="\n")
    shutil.copy(HERE.parent / "docs" / "preview.png", index.parent / "preview.png")


if __name__ == "__main__":
    options = argparse.ArgumentParser(description="Build the demo")
    options.add_argument("--out", type=Path, default=HERE / "demo")
    options.add_argument("--keep", action="store_true", help="write Smart Turn's scores again")
    options = options.parse_args()
    out = options.out
    if options.keep:
        KEPT_SCORES.unlink(missing_ok=True)
    began = time.perf_counter()
    with tempfile.TemporaryDirectory() as empty:
        os.environ["TURNDETECTION_DATA"] = empty  # none of your own calls
        new = build(out)
    if options.keep:
        kept = {"model": SMART_TURN, "scores": dict(sorted(new.items()))}
        KEPT_SCORES.write_text(json.dumps(kept, indent=0), "utf-8", newline="\n")
        print(f"Kept {len(new)} of Smart Turn's scores")
    elif new:
        print(f"{len(new)} of Smart Turn's scores didn't come with the app")
    size = sum(file.stat().st_size for file in out.rglob("*") if file.is_file())
    print(f"{out}: {size / 1e6:.1f} MB, in {time.perf_counter() - began:.0f} s")
