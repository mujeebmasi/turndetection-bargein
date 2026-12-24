"""An address on the internet that leads to this computer, for Twilio to connect to.

Three ways, tried in this order: the address you put in TURNDETECTION_PUBLIC_URL, an ngrok that you
already have running, and a Cloudflare quick tunnel that lasts as long as the command. In each
case the address is tried out first. A phone that rings and then stays silent is a bad way to
find out that a tunnel is down.
"""

import asyncio
import contextlib
import os
import re
import shutil
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI

from turndetection_bargein.live.twilio_account import PhoneProblem

NGROK_STATUS = "http://127.0.0.1:4040/api/tunnels"
FRONT_DOOR = "https://trycloudflare.com/"
PATIENCE_S = 25 * 60  # for a new Cloudflare address to start working
OWN_PATIENCE_S = 8  # for one that was there already

NO_TUNNEL = (
    "Twilio needs a way to reach this computer. Install cloudflared (winget install "
    "Cloudflare.cloudflared, or brew install cloudflared). Or run  ngrok http {port}  in a "
    "second window, then start this again."
)
CLOUDFLARE_IS_SLOW = (
    "Cloudflare is slow to switch new addresses on at the moment. It can take ten minutes or "
    "more, so leave this open.\nIn a hurry? Stop it with Ctrl+C, run  ngrok http {port}  in a "
    "second window, and start it again: the app will find ngrok."
)
CLOUDFLARE_IS_QUIET = (
    "Cloudflare gave this computer an address, but never switched it on. Try again later, or "
    "run  ngrok http {port}  in a second window and start this again: the app will find it."
)
LEADS_ELSEWHERE = (
    "{address} doesn't lead to this app. Is that tunnel running, and does it go to port {port}?"
)


def claim(port: int) -> socket.socket:
    """Take the port before the server does: it would end the program if it couldn't have it."""
    door = socket.socket()
    if os.name == "posix":  # on Windows this would let two programs share the port
        door.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        door.bind(("127.0.0.1", port))
        door.listen()
    except OSError:
        door.close()
        raise PhoneProblem(f"Port {port} is taken. Pick another with --port.") from None
    return door


@asynccontextmanager
async def serving(app: FastAPI, port: int) -> AsyncIterator[None]:
    door = claim(port)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", ws_max_size=1 << 20))
    running = asyncio.create_task(server.serve(sockets=[door]))
    while not server.started:
        await asyncio.sleep(0.05)
    try:
        yield
    finally:
        server.should_exit = True
        await running


@asynccontextmanager
async def public_address(port: int, proof: str) -> AsyncIterator[str]:
    """An https address that leads to this port. `proof` is something only our page says."""
    if address := _own_address() or await _ngrok_address(port):
        if not await _leads_here(address, proof, OWN_PATIENCE_S):
            raise PhoneProblem(LEADS_ELSEWHERE.format(address=address, port=port))
        yield address
        return
    async with _cloudflare(port) as address:
        await _until_published(address, proof, port)
        yield address


async def how_twilio_gets_here(port: int) -> str:
    """Which way in a call would use, in a sentence, without opening it."""
    if own := _own_address():
        return f"Twilio reaches this computer at {own}, from TURNDETECTION_PUBLIC_URL."
    if address := await _ngrok_address(port):
        return f"Twilio reaches this computer through ngrok, at {address}."
    if shutil.which("cloudflared"):
        return (
            "Twilio reaches this computer through a Cloudflare tunnel, which can take ten "
            f"minutes to open. Quicker: run  ngrok http {port}  in a second window."
        )
    return NO_TUNNEL.format(port=port)


def _own_address() -> str:
    """TURNDETECTION_PUBLIC_URL, however it was pasted."""
    own = os.environ.get("TURNDETECTION_PUBLIC_URL", "").strip().rstrip("/")
    return own if not own or "://" in own else f"https://{own}"


async def _ngrok_address(port: int) -> str:
    """A running ngrok tells which tunnels it has, on an address of its own."""
    with contextlib.suppress(httpx.HTTPError, ValueError, KeyError, TypeError):
        async with httpx.AsyncClient(timeout=1) as client:
            tunnels = (await client.get(NGROK_STATUS)).json()["tunnels"]
        for tunnel in tunnels:
            leads_to = str(tunnel["config"]["addr"])
            if tunnel["proto"] == "https" and leads_to.split(":")[-1] == str(port):
                return tunnel["public_url"]
    return ""


@asynccontextmanager
async def _cloudflare(port: int) -> AsyncIterator[str]:
    program = shutil.which("cloudflared")
    if not program:
        raise PhoneProblem(NO_TUNNEL.format(port=port))
    process = await asyncio.create_subprocess_exec(
        program, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}",
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
    )  # fmt: skip
    try:
        address = await asyncio.wait_for(_read_address(process.stderr), timeout=40)
        reading = asyncio.create_task(_read_on(process.stderr))
        yield address
        reading.cancel()
    except TimeoutError:
        raise PhoneProblem("The tunnel didn't open. Is this computer online?") from None
    finally:
        with contextlib.suppress(ProcessLookupError):
            process.terminate()
        await process.wait()


async def _read_address(log: asyncio.StreamReader) -> str:
    address, connected = "", False
    while not (address and connected):
        line = (await log.readline()).decode(errors="replace")
        if not line:
            raise PhoneProblem("The tunnel closed before it was ready. Try again in a minute.")
        if found := re.search(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com", line):
            address = found[0]
        connected = connected or "Registered tunnel connection" in line
    return address


async def _read_on(log: asyncio.StreamReader) -> None:
    """An unread log would fill up and stop the tunnel."""
    while await log.readline():
        pass


async def _leads_here(address: str, proof: str, patience_s: float) -> bool:
    clock = asyncio.get_running_loop().time
    until = clock() + patience_s
    async with httpx.AsyncClient(timeout=5) as client:
        while True:
            with contextlib.suppress(httpx.HTTPError):
                if proof in (await client.get(address)).text:
                    return True
            if clock() > until:
                return False
            await asyncio.sleep(1)


async def _until_published(address: str, proof: str, port: int) -> None:
    """Cloudflare hands out an address at once, and it works a while later.

    Since December 2026 that has been anything from seconds to twenty minutes
    (https://github.com/cloudflare/cloudflared/issues/1835). Looking the name up before then
    would make things worse, because computers remember that a name doesn't exist. Cloudflare's
    front door knows all its tunnels, so that is asked, and no name has to be looked up.
    """
    host = httpx.URL(address).host
    clock = asyncio.get_running_loop().time
    opened, told = clock(), False
    async with httpx.AsyncClient(timeout=5) as client:
        while clock() < opened + PATIENCE_S:
            with contextlib.suppress(httpx.HTTPError):
                page = await client.get(
                    FRONT_DOOR, headers={"Host": host}, extensions={"sni_hostname": host}
                )
                if proof in page.text:
                    return
            if not told and clock() > opened + 15:
                print(CLOUDFLARE_IS_SLOW.format(port=port), flush=True)
                told = True
            await asyncio.sleep(2)
    raise PhoneProblem(CLOUDFLARE_IS_QUIET.format(port=port))
