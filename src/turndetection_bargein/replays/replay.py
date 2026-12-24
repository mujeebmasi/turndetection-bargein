"""Makes a call again: a call plan and some settings go in, a new recording comes out.

The caller's lines are real audio, and the engine and its two models are the ones that answer
real calls. The result is a two-channel recording you can listen to. Nothing waits for a real
clock, so a minute of phone call takes about a second.

What's exact: the caller's voice, and the engine's decisions about it. What's assumed: that
the caller would have said the same things (see `simulated_caller.py`). For a call from another
platform, the agent's timing is our engine's idea of it, not that platform's.
"""

from collections import deque
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from turndetection_bargein.audio import FRAME, FRAME_MS, SILENCE, over_the_phone
from turndetection_bargein.calls.call_plan import CallerLine, CallPlan
from turndetection_bargein.replays.score import Score
from turndetection_bargein.replays.simulated_caller import SimulatedCaller, SpokenLine
from turndetection_bargein.settings import Settings
from turndetection_bargein.turn_taking.engine import Engine
from turndetection_bargein.turn_taking.messages import (
    CallerSaid,
    ClearAudio,
    Command,
    Event,
    HangUp,
    Message,
    PlayAudio,
    PrepareReply,
    ReplyPart,
    Said,
    SoundText,
    TranscribeSound,
)
from turndetection_bargein.turn_taking.speech_tracker import VoiceDetector

TRANSCRIBE_MS = 150  # how long it takes to be told what a short sound was
END_MS = 1000  # quiet kept at the end of the recording


@dataclass(frozen=True)
class PhoneLine:
    """What the network does to a call. The default is a perfect line."""

    delay_ms: float = 0  # each way
    loss: float = 0.0  # the share of 20 ms frames that never arrive
    noise: float = 0.0  # background noise on the caller's side, as loudness (0 to 32767)
    echo: float = 0.0  # the share of the agent's voice that the caller's phone picks up again
    seed: int = 0


@dataclass
class Replay:
    plan: CallPlan
    settings: Settings
    caller: np.ndarray  # what the caller's microphone picked up
    agent: np.ndarray  # what the caller heard
    spoken: list[SpokenLine]
    events: list[Event]
    history: list[Said]
    line: PhoneLine = field(default_factory=PhoneLine)

    @property
    def length_ms(self) -> float:
        return len(self.caller) / FRAME * FRAME_MS

    def named(self, what: str) -> list[Event]:
        return [event for event in self.events if event.what == what]

    @cached_property
    def score(self) -> "Score":
        return Score.of(self)


def replay(
    plan: CallPlan,
    settings: Settings,
    line: PhoneLine | None = None,
    *,
    detector: VoiceDetector | None = None,
    scorer=None,
) -> Replay:
    """Play the call from beginning to end, 20 ms at a time."""
    line = line or PhoneLine()
    random = np.random.default_rng(line.seed)
    delay = round(line.delay_ms / FRAME_MS)
    has_words = any(spoken.text for spoken in plan.lines)
    if detector is None or (scorer is None and settings.smart_turn):
        # Loaded only when needed: a stress run brings its own, and starts in no time.
        from turndetection_bargein.turn_taking.models import SmartTurn, SpeechDetector

        detector = detector or SpeechDetector()
        scorer = scorer or SmartTurn()
    engine = Engine(
        settings,
        detector,
        scorer,
        opens=bool(plan.opening),
        checks_words=has_words,
    )
    caller = SimulatedCaller(plan)

    # Sound takes a moment to get through, so what's on its way waits in these queues.
    to_agent: deque[np.ndarray] = deque([SILENCE] * delay)
    to_caller: deque[list[Command]] = deque([[] for _ in range(delay)])
    to_be_heard: deque[np.ndarray] = deque()  # audio waiting to be played to the caller
    agent_news: deque[tuple[float, str]] = deque()  # what the agent did, on its way to the caller
    messages: list[tuple[float, Message]] = []  # results for the engine, and when they're ready

    said: list[np.ndarray] = []  # the recording: the caller's side
    heard: list[np.ndarray] = []  # and what they heard of the agent
    events_seen = 0
    limit_ms = 60_000 + 3 * sum(_length(item) for item in plan.lines)

    finished_at: float | None = None
    now = 0.0
    while now < limit_ms and (finished_at is None or now < finished_at + END_MS):
        # The caller's side, for the next 20 ms. They hear what had reached them by `now`.
        silent = not to_be_heard
        heard.append(to_be_heard.popleft() if to_be_heard else SILENCE)
        while agent_news and agent_news[0][0] <= now:
            what = agent_news.popleft()[1]
            if what == "agent_started":
                caller.agent_started(now)
            else:
                caller.agent_stopped(now, finished=what == "agent_finished")
        frame = caller.step(now, silent)
        if line.noise or line.echo:
            hiss = random.normal(0, line.noise, FRAME) if line.noise else 0
            mixed = frame + hiss + line.echo * heard[-1].astype(np.float64)
            frame = np.clip(mixed, -32768, 32767).astype(np.int16)
        frame = over_the_phone(frame)
        said.append(frame)
        if caller.finished and finished_at is None:
            finished_at = now

        # Those 20 ms go down the line to the agent, which works out what to do...
        now += FRAME_MS
        to_agent.append(SILENCE if line.loss and random.random() < line.loss else frame)
        for due, message in [item for item in messages if item[0] < now]:
            engine.tell(message)
            messages.remove((due, message))
        commands = engine.step(to_agent.popleft())
        for command in commands:
            messages += _carry_out(command, plan, caller, now)
            if isinstance(command, HangUp) and finished_at is None:
                finished_at = now
        for event in engine.events[events_seen:]:
            if event.what in ("agent_started", "agent_finished", "interrupted", "cut_in"):
                agent_news.append((now + line.delay_ms, event.what))
        events_seen = len(engine.events)

        # ...and its voice goes back up the line, to be heard from the next frame on.
        to_caller.append(commands)
        for command in to_caller.popleft():
            if isinstance(command, PlayAudio):
                lost = line.loss and random.random() < line.loss
                to_be_heard.append(SILENCE if lost else command.frame)
            elif isinstance(command, ClearAudio):
                to_be_heard.clear()

    return Replay(
        plan, settings, np.concatenate(said), np.concatenate(heard),
        caller.spoken, engine.events, engine.history, line,
    )  # fmt: skip


def _length(line: CallerLine) -> float:
    reply = sum(len(piece.audio) for piece in line.reply)
    return (len(line.audio) + reply) / FRAME * FRAME_MS + line.delay_ms + 2000


def _carry_out(
    command: Command, plan: CallPlan, caller: SimulatedCaller, now: float
) -> list[tuple[float, Message]]:
    """Play the part of speech-to-text, the language model and the voice."""
    if isinstance(command, PrepareReply):
        if command.why == "opening" or caller.answering < 0:
            reply, think_ms, words = plan.answer_to(-1), 0.0, ""
        else:
            asked = plan.lines[caller.answering]
            reply, words = plan.answer_to(caller.answering), asked.text
            think_ms = plan.think_ms if asked.think_ms is None else asked.think_ms
        ready = now + think_ms
        said = [(ready, CallerSaid(command.reply_id, words))]
        pieces = [
            (ready + index * plan.piece_ms, ReplyPart(command.reply_id, piece))
            for index, piece in enumerate(reply)
        ]
        done = pieces[-1][0] if pieces else ready
        return [*said, *pieces, (done, ReplyPart(command.reply_id, last=True))]
    if isinstance(command, TranscribeSound):
        line = caller.spoken[-1].line if caller.spoken else None
        heard = "" if line is None else line.text if line.heard_as is None else line.heard_as
        return [(now + TRANSCRIBE_MS, SoundText(command.sound, heard))]
    return []
