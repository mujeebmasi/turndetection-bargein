"""The way in for Twilio. No test here goes out to the internet."""

import asyncio
import socket
from contextlib import asynccontextmanager

import pytest

pytest.importorskip("fastapi")

from fastapi import FastAPI, Request, Response

from turndetection_bargein.live import tunnel
from turndetection_bargein.live.tunnel import _read_address, public_address, serving
from turndetection_bargein.live.twilio_account import PhoneProblem

PROOF = "only our page says this"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def page(content: dict, path: str = "/") -> FastAPI:
    app = FastAPI()
    app.get(path)(lambda: content)
    return app


@pytest.fixture(autouse=True)
def nothing_outside(monkeypatch):
    monkeypatch.setattr(tunnel, "NGROK_STATUS", f"http://127.0.0.1:{free_port()}/")
    monkeypatch.delenv("TURNDETECTION_PUBLIC_URL", raising=False)


async def test_your_own_address_is_used_if_it_leads_here(monkeypatch):
    ours, other = free_port(), free_port()
    async with serving(page({"app": PROOF}), ours), serving(page({"hello": "world"}), other):
        monkeypatch.setenv("TURNDETECTION_PUBLIC_URL", f"http://127.0.0.1:{ours}/")
        async with public_address(ours, PROOF) as address:
            assert address == f"http://127.0.0.1:{ours}"
        monkeypatch.setenv("TURNDETECTION_PUBLIC_URL", f"http://127.0.0.1:{other}")
        monkeypatch.setattr(tunnel, "OWN_PATIENCE_S", 0)
        with pytest.raises(PhoneProblem, match="doesn't lead to this app"):
            async with public_address(ours, PROOF):
                pass


async def test_a_running_ngrok_is_found(monkeypatch):
    # The answer is the example in ngrok's documentation, with our own addresses in it.
    ours, status = free_port(), free_port()
    running = [
        {"public_url": "https://another.ngrok.app", "proto": "https",
         "config": {"addr": "http://localhost:80", "inspect": True}},
        {"public_url": f"http://127.0.0.1:{ours}", "proto": "https",
         "config": {"addr": f"http://localhost:{ours}", "inspect": True}},
    ]  # fmt: skip
    monkeypatch.setattr(tunnel, "NGROK_STATUS", f"http://127.0.0.1:{status}/api/tunnels")
    ngrok = page({"tunnels": running}, "/api/tunnels")
    async with serving(page({"app": PROOF}), ours), serving(ngrok, status):
        async with public_address(ours, PROOF) as address:
            assert address == f"http://127.0.0.1:{ours}"


async def test_waiting_for_cloudflare_to_switch_the_address_on(monkeypatch, capsys):
    """It answers "error 530" for a new address until it has been published."""
    door, asked = FastAPI(), []

    @door.get("/")
    async def front(request: Request) -> Response:
        asked.append(request.headers["host"])
        if len(asked) < 4:
            return Response("error code: 1033", status_code=530)
        return Response(PROOF)

    @asynccontextmanager
    async def opened(port):
        yield "https://four-plain-words-here.trycloudflare.com"

    port = free_port()
    monkeypatch.setattr(tunnel, "FRONT_DOOR", f"http://127.0.0.1:{port}/")
    monkeypatch.setattr(tunnel, "_cloudflare", opened)
    async with serving(door, port):
        monkeypatch.setattr(tunnel.asyncio, "sleep", hurry())
        async with public_address(8090, PROOF) as address:
            assert address == "https://four-plain-words-here.trycloudflare.com"
        assert asked == ["four-plain-words-here.trycloudflare.com"] * 4

        asked.clear()
        monkeypatch.setattr(tunnel, "PATIENCE_S", 0)
        with pytest.raises(PhoneProblem, match="ngrok http 8090"):
            async with public_address(8090, PROOF):
                pass


async def test_reading_cloudflares_log():
    log = asyncio.StreamReader()
    log.feed_data(
        b"INF Requesting https://api.trycloudflare.com/tunnel\n"
        b"INF |  https://four-plain-words-here.trycloudflare.com  |\n"
        b"INF Registered tunnel connection connIndex=0\n"
    )
    assert await _read_address(log) == "https://four-plain-words-here.trycloudflare.com"
    log.feed_eof()
    with pytest.raises(PhoneProblem, match="closed before"):
        await _read_address(log)


async def test_a_taken_port_is_said_so():
    port = free_port()
    async with serving(page({}), port):
        with pytest.raises(PhoneProblem, match="taken"):
            async with serving(page({}), port):
                pass


def hurry():
    real = asyncio.sleep

    async def sleep(seconds: float) -> None:
        await real(min(seconds, 0.01))

    return sleep
