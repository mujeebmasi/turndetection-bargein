"""One live call: the engine, with real speech-to-text and a real voice around it.

Every 20 ms the phone line brings a frame, and the engine takes one step. Whatever it asks for
is done here. Listening, thinking and speaking happen on the side, and their results are given
to the engine just before a later step.
"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Protocol

import numpy as np

from turndetection_bargein.audio import FRAME, FRAME_MS
from turndetection_bargein.live.brain import GREETING, STILL_THERE, Brain, BrainOutput, EndCall
from turndetection_bargein.live.call_log import CallerEar, CallLog
from turndetection_bargein.live.speech_worker import SpeechWorker
from turndetection_bargein.settings import Settings
from turndetection_bargein.turn_taking.messages import (
    CallerSaid,
    CancelReply,
    ClearAudio,
    Command,
    Event,
    HangUp,
    Message,
    PlayAudio,
    PrepareReply,
    ReplyFailed,
    ReplyPart,
    Said,
    SoundText,
    TranscribeSound,
)
from turndetection_bargein.turn_taking.playback import CUSHION_MS, SpeechPiece

NUDGE_MS = 9000  # nobody speaks for this long: "are you still there?"


class Connection(Protocol):
    """Where the call comes from: a browser or a phone network."""

    async def play(self, frames: list[np.ndarray]) -> None: ...

    async def clear(self) -> None: ...

    async def hang_up(self) -> None: ...


class LiveCall:
    def __init__(
        self,
        settings: Settings,
        brain: Brain,
        speech: SpeechWorker,
        line: Connection,
        *,
        cushion_ms: int = CUSHION_MS,
        on_event: Callable[[Event], Awaitable[None]] | None = None,
        greeting: str = GREETING,
    ) -> None:
        self.brain, self.speech, self.line = brain, speech, line
        options = {
            "opens": True,
            "nudge_ms": NUDGE_MS,
            "checks_words": True,
            "cushion_ms": cushion_ms,
        }
        self.call_log = CallLog(settings, options)
        self.engine = self.call_log.engine()
        self.greeting = greeting
        self.over = asyncio.Event()
        self.caller_ear = CallerEar()
        self._on_event = on_event
        self._inbox: list[Message] = []
        self._work: dict[int, asyncio.Task] = {}
        self._side_work: set[asyncio.Task] = set()
        self._events_reported = 0
        self._thread = ThreadPoolExecutor(1, thread_name_prefix="engine")

    async def hear(self, frame: np.ndarray) -> None:
        """The next 20 ms from the caller."""
        if self.over.is_set() or len(frame) != FRAME:
            return
        self.caller_ear.listen()
        for message in self._inbox:
            self.call_log.messages.append((len(self.call_log.frames), message))
            self.engine.tell(message)
        self._inbox = []
        self.call_log.frames.append(frame)
        # On a thread: checking a pause with Smart Turn takes some 20 ms, and other calls
        # shouldn't have to wait for it.
        loop = asyncio.get_running_loop()
        commands = await loop.run_in_executor(self._thread, self.engine.step, frame)
        self.caller_ear.take(commands)
        await self._carry_out(commands)
        await self._report()

    async def _carry_out(self, commands: list[Command]) -> None:
        frames = []
        for command in commands:
            if isinstance(command, PlayAudio):
                frames.append(command.frame)
            elif isinstance(command, ClearAudio):
                frames = []
                await self.line.clear()
            elif isinstance(command, PrepareReply):
                so_far = [replace(said) for said in self.engine.history]
                self._work[command.reply_id] = asyncio.create_task(self._answer(command, so_far))
            elif isinstance(command, CancelReply):
                if task := self._work.pop(command.reply_id, None):
                    task.cancel()
            elif isinstance(command, TranscribeSound):
                self._on_the_side(self._identify(command))
            elif isinstance(command, HangUp):
                self.over.set()
                await self.line.hang_up()
        if frames:
            await self.line.play(frames)

    def _on_the_side(self, work) -> None:
        task = asyncio.create_task(work)
        self._side_work.add(task)
        task.add_done_callback(self._side_work.discard)

    async def _answer(self, request: PrepareReply, so_far: list[Said]) -> None:
        """Listen, think, speak. Runs beside the call, and is cancelled if nobody needs it."""
        try:
            hang_up = False
            async for part in self._reply(request, so_far):
                if isinstance(part, EndCall):
                    hang_up = True
                    continue
                audio = await self.speech.say(part)
                self._inbox.append(ReplyPart(request.reply_id, SpeechPiece(audio, part)))
            self._inbox.append(ReplyPart(request.reply_id, last=True, hang_up=hang_up))
        except Exception as error:
            self._inbox.append(ReplyFailed(request.reply_id, f"{type(error).__name__}: {error}"))
        finally:
            self._work.pop(request.reply_id, None)

    async def _reply(self, request: PrepareReply, so_far: list[Said]) -> AsyncIterator[BrainOutput]:
        if request.why == "opening":
            yield self.greeting
            return
        if request.why == "silence":
            yield STILL_THERE
            return
        words = await self.speech.hear(request.audio)
        self._inbox.append(CallerSaid(request.reply_id, words))
        if words:  # a cough in a quiet moment needs no answer
            async for part in self.brain.reply(so_far, words):
                yield part

    async def _identify(self, sound: TranscribeSound) -> None:
        self._inbox.append(SoundText(sound.sound, await self.speech.hear(sound.audio)))

    async def _report(self) -> None:
        events = self.engine.events[self._events_reported :]
        self._events_reported += len(events)
        if self._on_event:
            for event in events:
                await self._on_event(event)

    async def close(self) -> None:
        self.over.set()
        for task in [*self._work.values(), *self._side_work]:
            task.cancel()
        self._thread.shutdown(wait=False)

    @property
    def length_ms(self) -> float:
        return len(self.call_log.frames) * FRAME_MS

    def repeats_exactly(self) -> bool:
        """Run the call again from its log. Same decisions, same moments, same audio?"""
        again, heard = self.call_log.rerun()
        same = again.events == self.engine.events and again.history == self.engine.history
        return same and np.array_equal(heard, self.caller_ear.heard())
