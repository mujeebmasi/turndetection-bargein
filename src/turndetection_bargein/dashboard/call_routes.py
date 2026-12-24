"""What the page asks about calls: list them, show one, replay it, add, rename or remove one."""

import asyncio
import hashlib
import shutil
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

from turndetection_bargein import speech
from turndetection_bargein.calls import library
from turndetection_bargein.calls.call_plan import CallPlan
from turndetection_bargein.calls.caller_script import CALLERS_FOLDER, read_script
from turndetection_bargein.calls.importer import ImportProblem, vapi_think_ms
from turndetection_bargein.dashboard.requests import ChangeRequest, ReplayRequest
from turndetection_bargein.replays.replay import PhoneLine
from turndetection_bargein.replays.workers import RenderedReplay, WorkerPool
from turndetection_bargein.settings import COMMON_SETTINGS, Settings
from turndetection_bargein.tuning.pauses import LOOKS_MS, call_length_ms
from turndetection_bargein.tuning.tune import BLIND_MS
from turndetection_bargein.turn_taking.engine import LISTEN_MS

REPLAYS_KEPT = 40
LARGEST_UPLOAD = 200_000_000  # bytes: over an hour of stereo


class ReplayCache:
    """The latest replays' audio, by a key the page is given."""

    def __init__(self) -> None:
        self._kept: OrderedDict[str, RenderedReplay] = OrderedDict()

    def get(self, key: str) -> RenderedReplay | None:
        if key in self._kept:
            self._kept.move_to_end(key)
        return self._kept.get(key)

    def keep(self, key: str, rendered: RenderedReplay) -> None:
        self._kept[key] = rendered
        while len(self._kept) > REPLAYS_KEPT:
            self._kept.popitem(last=False)


def add_call_routes(app: FastAPI, workers: WorkerPool) -> None:
    replays = ReplayCache()

    async def make_replay(
        id: str, settings: Settings, line: PhoneLine, think_ms: float | None
    ) -> dict:
        call = await asyncio.to_thread(library.load_call, id)
        changed = library.details(id) if call.source != "written" else ""
        key = hashlib.sha256(f"{id}{settings}{line}{think_ms}{changed}".encode()).hexdigest()[:32]
        rendered = replays.get(key)
        if rendered is None:
            job = workers.make_replay(id, settings, line, think_ms)
            rendered = await asyncio.wrap_future(job)
            replays.keep(key, rendered)
        return {**rendered.timeline, "sound": f"/api/sounds/{key}", "settings": settings.as_dict()}

    @app.get("/api/calls")
    def calls() -> dict:
        built_in = [library.load_call(id) for id in library.built_in_ids()]
        return {
            "yours": [
                {
                    "id": call.id,
                    "name": call.name,
                    "added": call.added,
                    "source": call.source,
                    "length_ms": library.original_timeline(call.id)["length_ms"],
                }
                for call in library.saved_calls()
            ],
            "callers": [
                {"id": plan.id, "name": plan.name, "length_ms": call_length_ms(plan)}
                for plan in built_in
            ],
        }

    @app.get("/api/calls/{id}")
    async def one_call(id: str) -> dict:
        plan = await asyncio.to_thread(library.load_call, id)
        found = {
            "id": id,
            "name": plan.name,
            "about": " ".join(plan.about.split()),
            "source": plan.source,
            "think_ms": plan.think_ms,
            "lines": _lines(plan),
        }
        if plan.source == "written":
            before = await make_replay(id, COMMON_SETTINGS, PhoneLine(), None)
            return {**found, "before": before, "start": COMMON_SETTINGS.as_dict()}
        saved = library.details(id)
        before = {**library.original_timeline(id), "sound": f"/api/calls/{id}/recording"}
        their = int(min(max(saved.their_wait_ms, 200), 10_000))
        start = saved.settings or COMMON_SETTINGS.but(wait_ms=their).as_dict()
        details = {
            "added": saved.added,
            "their_wait_ms": saved.their_wait_ms,
            "words": saved.words,
            "exact": saved.exact,
        }
        return {**found, **details, "before": before, "start": start}

    @app.get("/api/calls/{id}/pauses")
    async def pauses(id: str) -> dict:
        """Where the caller goes quiet without being done, and what they say over the agent."""
        plan = await asyncio.to_thread(library.load_call, id)
        turns, over = await asyncio.to_thread(workers.find_pauses, [id])
        look = LOOKS_MS.index(0)
        return {
            "listen_ms": LISTEN_MS,
            "blind_ms": BLIND_MS,
            "think_ms": plan.think_ms,
            "pauses": [
                {
                    "line": turn.line,
                    "at_ms": stop.at_ms,
                    "ms": stop.quiet_ms,
                    "score": stop.scores[look],
                }
                for turn in turns
                for stop in turn.stops[:-1]
            ],
            "ends": [turn.stops[-1].scores[look] for turn in turns],
            "over": [
                {
                    "line": sound.line,
                    "kind": sound.kind,
                    "text": sound.text,
                    "ms": max((so_far for _, so_far in sound.voiced), default=0.0),
                    "length_ms": sound.length_ms,
                }
                for sound in over
            ],
        }

    @app.get("/api/calls/{id}/recording")
    def recording(id: str) -> FileResponse:
        return FileResponse(library.recording_path(id), media_type="audio/wav")

    @app.post("/api/calls/{id}/replay")
    async def replay(id: str, wanted: ReplayRequest) -> dict:
        line = PhoneLine(wanted.delay_ms, wanted.loss, echo=wanted.echo)
        return await make_replay(id, wanted.settings.settings(), line, wanted.think_ms)

    @app.get("/api/sounds/{key}")
    def sound(key: str) -> Response:
        rendered = replays.get(key)
        if rendered is None:
            raise HTTPException(404, "That replay is no longer kept. Change a setting to redo it.")
        return Response(rendered.wav, media_type="audio/wav")

    @app.post("/api/calls")
    async def add(
        file: Annotated[UploadFile, File()],
        name: str = Form(""),
        their_wait_ms: float = Form(500, ge=0, le=10_000),
        words: bool = Form(False),
        details: Annotated[UploadFile | None, File()] = None,
    ) -> dict:
        if (file.size or 0) > LARGEST_UPLOAD:
            raise ImportProblem("That file is too large: over 200 MB.")
        think_ms = None
        if details is not None and details.filename:
            think_ms = vapi_think_ms((await details.read()).decode("utf-8", errors="replace"))
        given = Path(file.filename or "call.wav")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"upload{given.suffix[:8]}"
            with path.open("wb") as copy:
                await asyncio.to_thread(shutil.copyfileobj, file.file, copy)
            call = await asyncio.to_thread(
                library.add_recording,
                path,
                name.strip()[:80] or given.stem[:80],
                their_wait_ms=their_wait_ms,
                think_ms=think_ms,
                transcriber=speech.Transcriber() if words else None,
            )
        return {"id": call.id}

    @app.patch("/api/calls/{id}")
    async def change(id: str, wanted: ChangeRequest) -> dict:
        call = library.details(id)
        changes = wanted.model_dump(exclude_none=True, exclude={"swap"})
        again = call.words and call.source != "live" and (wanted.swap or changes.keys() - {"name"})
        await asyncio.to_thread(
            library.update_call,
            id,
            swap=wanted.swap,
            transcriber=speech.Transcriber() if again else None,
            **changes,
        )
        return {"id": id}

    @app.delete("/api/calls/{id}")
    def remove(id: str) -> dict:
        library.remove_call(id)
        return {"id": id}


def _lines(plan: CallPlan) -> list[dict]:
    """What the caller says. For the built-in ones it's known where in it they stop."""
    pauses: list[tuple] = [()] * len(plan.lines)
    if plan.source == "written":
        written = read_script(CALLERS_FOLDER / f"{plan.id}.yaml")
        pauses = [line.pauses for line in written.lines]
    found = []
    for line, stops in zip(plan.lines, pauses, strict=True):
        words, parts, start = line.text.split(), [], 0
        for after, ms in stops:
            parts.append({"text": " ".join(words[start:after]), "pause_ms": ms})
            start = after
        parts.append({"text": " ".join(words[start:]), "pause_ms": 0})
        found.append({"kind": line.kind, "parts": parts})
    return found
