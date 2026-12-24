"""The `serve` command: the web server behind the page, for this computer only.

What the page can ask for is in three files: `call_routes.py`, `tune_routes.py` and
`talk_routes.py`. Replays run in other processes (`replays/workers.py`), so the page never
waits behind them.
"""

import threading
import webbrowser
from collections.abc import AsyncIterator
from concurrent.futures.process import BrokenProcessPool
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from turndetection_bargein import speech
from turndetection_bargein.audio import AudioError
from turndetection_bargein.calls.importer import ImportProblem
from turndetection_bargein.dashboard.call_routes import add_call_routes
from turndetection_bargein.dashboard.requests import is_local
from turndetection_bargein.dashboard.talk_routes import add_talk_routes
from turndetection_bargein.dashboard.tune_routes import add_tune_routes
from turndetection_bargein.live.tunnel import claim
from turndetection_bargein.replays.workers import OUT_OF_MEMORY, WorkerPool
from turndetection_bargein.settings import SettingsError

PAGE = Path(__file__).parent / "page"  # built from the web folder
NOT_BUILT = "The page isn't built yet. In the web folder, run: npm install, then npm run build"


def serve(port: int, open_browser: bool = True) -> None:
    door = claim(port)
    address = f"http://localhost:{port}"
    print(f"The dashboard is at {address}   (Ctrl+C stops it)")
    if open_browser:
        threading.Timer(1.5, webbrowser.open, [address]).start()
    uvicorn.Server(uvicorn.Config(create_app(), log_level="warning")).run(sockets=[door])


def create_app() -> FastAPI:
    workers = WorkerPool(most=3)

    @asynccontextmanager
    async def life(app: FastAPI) -> AsyncIterator[None]:
        workers.warm_up()
        yield
        workers.close()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=life)
    _refuse_other_websites(app)
    _explain_errors(app)
    add_call_routes(app, workers)
    add_tune_routes(app, workers)
    add_talk_routes(app)
    _serve_the_page(app)
    return app


def _refuse_other_websites(app: FastAPI) -> None:
    @app.middleware("http")
    async def only_this_page(request: Request, call_next):
        """Other websites open in the same browser must not be able to use this one."""
        if not is_local(request.headers.get("host", "")):
            return JSONResponse({"detail": "This app only answers on this computer"}, 403)
        if request.method not in ("GET", "HEAD") and "x-from-our-page" not in request.headers:
            return JSONResponse({"detail": "This request didn't come from the app's page"}, 403)
        answer = await call_next(request)
        answer.headers["Cache-Control"] = "no-store"
        return answer


def _explain_errors(app: FastAPI) -> None:
    """Turn the errors we expect into an answer the page can show."""

    @app.exception_handler(KeyError)
    async def unknown(_: Request, error: KeyError) -> JSONResponse:
        return JSONResponse({"detail": str(error.args[0])}, 404)

    for problem in (ImportProblem, AudioError, SettingsError, speech.ModelMissing):

        @app.exception_handler(problem)
        async def refused(_: Request, error: Exception) -> JSONResponse:
            return JSONResponse({"detail": str(error)}, 422)

    @app.exception_handler(BrokenProcessPool)
    async def out_of_memory(_: Request, error: Exception) -> JSONResponse:
        return JSONResponse({"detail": OUT_OF_MEMORY}, 503)


def _serve_the_page(app: FastAPI) -> None:
    if PAGE.exists():
        app.mount("/", StaticFiles(directory=PAGE, html=True))
    else:

        @app.get("/")
        def not_built() -> PlainTextResponse:
            return PlainTextResponse(NOT_BUILT, 503)
