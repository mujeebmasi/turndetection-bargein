"""The engine: decides when the agent speaks, when it waits, and when it stops talking.

This is the heart of the project. Every 20 ms it's given one frame of the caller's audio, with
`step()`, and it answers with what to do next: play this, prepare a reply, go quiet.

It never looks at a clock and does no input or output. The audio *is* the clock: frame 500
means ten seconds into the call, whether it came down a phone line or was read from a file.
So the same audio and the same replies always lead to the same decisions. That's why a call
can be replayed, and why "what if it had waited 300 ms longer?" is the same run with one
number changed.

Two things use it: `replays/replay.py` for calls from a file, and `live/live_call.py` for
real ones. They carry out what the engine asks for, and hand back the results with `tell()`.
"""

import re
from dataclasses import dataclass

import numpy as np

from turndetection_bargein.audio import FRAME_MS
from turndetection_bargein.settings import Settings
from turndetection_bargein.turn_taking.echo import EchoFilter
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
    Said,
    SoundText,
    TranscribeSound,
)
from turndetection_bargein.turn_taking.playback import CUSHION_MS, Playback
from turndetection_bargein.turn_taking.speech_tracker import (
    JOIN_MS,
    Sound,
    SpeechTracker,
    VoiceDetector,
)

# Quiet before the caller might be done. Shorter gaps are part of the same sound (see
# speech_tracker.py), and Smart Turn was trained on turns that end with about this much.
LISTEN_MS = JOIN_MS
LEAD_IN_MS = 240  # audio kept from before speech was noticed, so no first syllable is lost
SETTLE_MS = 240  # quiet that means a sound over the agent's voice has ended
EARLY_ANSWER_MS = 700  # "yes" said just before the agent finishes is an answer, not noise
JUST_STARTED_MS = 1000  # nobody says "mm-hm" to a reply this young: they weren't finished
WORDS_WAIT_MS = 700  # how long to wait to be told what a short sound was
NUDGES = 2  # "are you still there?" this many times, then hang up


@dataclass
class Turn:
    """The caller's turn to speak: from their first word until we decide they've finished."""

    number: int
    start_ms: float
    score: float | None = None  # how finished the current pause sounds
    is_over: bool = False


@dataclass
class Reply:
    """What the agent is preparing to say, or saying."""

    reply_id: int
    why: str  # "opening", "turn" (the caller said something) or "silence" (nobody did)
    turn: Turn | None
    playback: Playback
    state: str = "preparing"  # then "speaking", and "held" while the caller talks over it
    caller_text: str = ""
    hang_up: bool = False
    started_ms: float = 0.0
    held_from_ms: float = 0.0  # when the sound that made it go quiet began
    checking: int = 0  # the sound we've asked the words of


class Engine:
    def __init__(
        self,
        settings: Settings,
        detector: VoiceDetector,
        scorer=None,
        *,
        opens: bool = True,
        nudge_ms: float = 0,
        checks_words: bool = False,
        cushion_ms: int = CUSHION_MS,
    ) -> None:
        """`scorer.score(audio)` says how finished a turn sounds (0 to 1).

        `opens`: the agent speaks first. `nudge_ms`: how long nobody may speak before the
        agent asks if the caller is there (0: never). `checks_words`: ask what a short sound
        over the agent was, so "no!" stops it and "mm-hm" doesn't. `cushion_ms`: audio kept
        waiting at the far end, for when the network is slow.
        """
        self.settings = settings
        self.scorer = scorer
        self.nudge_ms = nudge_ms
        self.checks_words = checks_words
        self.cushion_ms = cushion_ms
        self.tracker = SpeechTracker(detector, settings.speech_score)
        self.echo = EchoFilter()

        self.now_ms = 0.0  # how far into the call we are
        self.turn: Turn | None = None  # the caller's turn, if one is going on
        self.reply: Reply | None = None  # the agent's reply, if there is one
        self.hung_up = False
        self.events: list[Event] = []  # everything that happened
        self.history: list[Said] = []  # the conversation so far, as the caller heard it

        self._speaks_first = opens
        self._caller_frames: list[np.ndarray] = []  # all of the caller's audio
        self._messages: list[Message] = []  # results waiting for the next step
        self._commands: list[Command] = []  # what this step asks for
        self._sounds_over_agent: list[Sound] = []  # made while the agent was speaking
        self._reply_count = self._turns = self._nudges = 0
        self._last_activity_ms = 0.0

    # -------------------------------------------------------------- every 20 ms

    def tell(self, message: Message) -> None:
        """Hand over a result. It's read at the start of the next step."""
        self._messages.append(message)

    def step(self, frame: np.ndarray) -> list[Command]:
        """The next 20 ms of the caller's audio has arrived. Returns what to do now."""
        self.now_ms += FRAME_MS
        self._commands = []
        if self.hung_up:
            return self._commands
        self._caller_frames.append(frame)
        playing = self.reply.playback.tick() if self.reply else None
        self._read_messages()
        if self._speaks_first:
            self._speaks_first = False
            self._start_reply("opening")

        # Listen. `sound` is set at the moment the caller starts to make one.
        sound = self.tracker.push(self.echo.clean(frame, playing))
        if self.tracker.voice_now:
            self.echo.learn(frame)
        if sound:
            self._on_sound(sound)

        # Decide. What matters depends on whose turn it is.
        if self.reply and self.reply.state != "preparing":
            self._while_agent_speaks(self.reply)
        elif self.turn:
            self._while_turn_is_open(self.turn)
        else:
            self._while_nobody_speaks()

        # Speak, if there's a reply and it's time for it.
        self._speak()
        return self._commands

    def caller_audio(self, start_ms: float, end_ms: float) -> np.ndarray:
        """What the caller's side sounded like between these two moments."""
        first = max(0, int(start_ms // FRAME_MS))
        last = int(-(-end_ms // FRAME_MS))
        chosen = self._caller_frames[first:last]
        return np.concatenate(chosen) if chosen else np.zeros(0, dtype=np.int16)

    # -------------------------------------------------------------- results coming back

    def _read_messages(self) -> None:
        messages, self._messages = self._messages, []
        for message in messages:
            reply = self.reply
            if isinstance(message, SoundText):
                self._on_sound_text(message)
            elif not reply or reply.reply_id != message.reply_id:
                continue  # it belongs to a reply we've since cancelled
            elif isinstance(message, CallerSaid):
                reply.caller_text = message.text
            elif isinstance(message, ReplyFailed):
                self._log("no_answer", reply_id=reply.reply_id, why=message.why)
                reply.playback.complete = True
            else:  # a ReplyPart
                if message.piece is not None and len(message.piece.audio):
                    reply.playback.add(message.piece)
                reply.playback.complete = reply.playback.complete or message.last
                reply.hang_up = reply.hang_up or message.hang_up

    # -------------------------------------------------------------- the caller makes a sound

    def _on_sound(self, sound: Sound) -> None:
        self._nudges = 0
        if self.reply and self.reply.state != "preparing":
            self._sounds_over_agent.append(sound)
            self._log("caller_over_agent", sound=sound.number, start_ms=sound.start_ms)
            return
        # Whatever was being prepared didn't take this into account.
        self._cancel_reply()
        if self.turn is None:
            self._open_turn(sound.start_ms)
        else:
            if self.turn.is_over:
                self.turn.is_over = False
                self._log("turn_reopened", turn=self.turn.number)
            self.turn.score = None

    def _open_turn(self, start_ms: float) -> None:
        self._turns += 1
        self.turn = Turn(self._turns, start_ms)
        self._log("turn_started", turn=self.turn.number, start_ms=start_ms)

    def _while_turn_is_open(self, turn: Turn) -> None:
        """A turn is open. Is the caller finished, or only pausing?"""
        quiet = self.tracker.quiet_ms
        settings = self.settings
        if turn.is_over or quiet < LISTEN_MS:
            return
        if settings.head_start and self.reply is None:
            # Start preparing already. If they carry on, the reply is thrown away.
            self._start_reply("turn", turn)
        if settings.smart_turn and self.scorer and turn.score is None:
            # A new pause: ask Smart Turn, once, whether they sound finished.
            turn.score = self.scorer.score(self._turn_audio(turn))
            self._log("scored", turn=turn.number, score=round(turn.score, 3))
        if quiet < self._quiet_needed(turn):
            return  # keep waiting
        turn.is_over = True
        self._log(
            "turn_ended",
            turn=turn.number,
            spoke_until_ms=self.tracker.sound.end_ms,
            waited_ms=quiet,
            score=turn.score,
        )
        if self.reply is None:
            self._start_reply("turn", turn)

    def _quiet_needed(self, turn: Turn) -> float:
        """How long to wait: less if they sound finished, longer if they don't."""
        settings = self.settings
        if turn.score is None:
            return settings.wait_ms
        finished = turn.score >= settings.finished_score
        return settings.wait_ms if finished else settings.max_wait_ms

    def _turn_audio(self, turn: Turn) -> np.ndarray:
        """The caller's turn so far, ending `LISTEN_MS` after their last word."""
        end = min(self.now_ms, self.tracker.sound.end_ms + LISTEN_MS)
        return self.caller_audio(turn.start_ms - LEAD_IN_MS, end)

    # -------------------------------------------------------------- the agent's reply

    def _start_reply(self, why: str, turn: Turn | None = None) -> None:
        """Ask for a reply to be prepared. It isn't spoken yet."""
        self._reply_count += 1
        self.reply = Reply(self._reply_count, why, turn, Playback(self.cushion_ms))
        audio = self._turn_audio(turn) if turn else np.zeros(0, dtype=np.int16)
        number = turn.number if turn else 0
        self._log(
            "thinking", reply_id=self._reply_count, why=why, turn=number, heard_ms=len(audio) / 8
        )
        self._commands.append(PrepareReply(self._reply_count, why, number, audio))

    def _cancel_reply(self) -> None:
        if self.reply:
            self._log("answer_forgotten", reply_id=self.reply.reply_id)
            self._commands.append(CancelReply(self.reply.reply_id))
            self.reply = None

    def _speak(self) -> None:
        """Start the reply when it's ready and the caller is done, and keep it playing."""
        reply = self.reply
        if not reply:
            return
        if reply.state == "preparing":
            if reply.turn and not reply.turn.is_over:
                return  # a head start: ready, but the caller may not be finished
            if reply.playback.complete and not reply.playback.length_ms:
                self._log("nothing_to_say", reply_id=reply.reply_id)
                self._last_activity_ms = self.now_ms
                self._remember_caller(reply)
                self.reply = self.turn = None
                return
            if not reply.playback.length_ms or self.tracker.voice_now:
                return
            reply.state = "speaking"
            reply.started_ms = self.now_ms
            self._sounds_over_agent = []
            self._remember_caller(reply)
            self.turn = None
            quiet = self.tracker.quiet_ms if reply.turn else None
            self._log("agent_started", reply_id=reply.reply_id, why=reply.why, gap_ms=quiet)
        if reply.state == "speaking":
            self._commands += [PlayAudio(frame) for frame in reply.playback.send()]

    def _remember_caller(self, reply: Reply) -> None:
        if reply.turn:
            self.history.append(Said("caller", reply.caller_text, reply.turn.start_ms))

    # -------------------------------------------------------------- the caller talks over it

    def _while_agent_speaks(self, reply: Reply) -> None:
        """The agent is talking. Is the caller cutting in, or just going "mm-hm"?"""
        self._last_activity_ms = self.now_ms
        settings = self.settings
        quiet = self.tracker.quiet_ms
        sound_over = self._sounds_over_agent[-1] if self._sounds_over_agent else None
        if reply.state == "speaking":
            if sound_over and quiet < JOIN_MS and sound_over.voiced_ms >= settings.interrupt_ms:
                # They've talked over us for long enough. Go quiet first, decide after.
                reply.state = "held"
                reply.held_from_ms = sound_over.start_ms
                reply.playback.take_back()
                self._commands.append(ClearAudio())
                self._log("agent_held", reply_id=reply.reply_id, sound=sound_over.number)
            elif reply.playback.finished:
                self._finish(reply)
                return
        if reply.state == "held":
            just_started = reply.held_from_ms - reply.started_ms < JUST_STARTED_MS
            if just_started or sound_over.end_ms - reply.held_from_ms > settings.backchannel_ms:
                self._interrupted(reply, just_started)
            elif quiet >= SETTLE_MS:
                self._after_short_sound(reply, sound_over)

    def _after_short_sound(self, reply: Reply, sound: Sound) -> None:
        """It was short, like "mm-hm". Carry on, unless the words say "no" or "wait"."""
        if not self.checks_words:
            self._resume(reply)
        elif reply.checking != sound.number:
            reply.checking = sound.number
            audio = self.caller_audio(reply.held_from_ms - LEAD_IN_MS, self.now_ms)
            self._commands.append(TranscribeSound(sound.number, audio))
        elif self.tracker.quiet_ms >= SETTLE_MS + WORDS_WAIT_MS:
            self._resume(reply)

    def _on_sound_text(self, words: SoundText) -> None:
        reply = self.reply
        if not reply or reply.state != "held" or reply.checking != words.sound:
            return
        if asks_to_stop(words.text):
            self._interrupted(reply)
        else:
            self._resume(reply)

    def _resume(self, reply: Reply) -> None:
        reply.state = "speaking"
        self._log("agent_resumed", reply_id=reply.reply_id)

    def _interrupted(self, reply: Reply, just_started: bool = False) -> None:
        self.reply = None
        if not reply.playback.complete:
            self._commands.append(CancelReply(reply.reply_id))
        heard = reply.playback.heard_text()
        detail = {"reply_id": reply.reply_id, "heard_ms": reply.playback.played_ms, "heard": heard}
        if just_started and reply.turn:
            # It wasn't the caller who cut in, it was us. Put their turn back together, so the
            # next answer is to all of it, and forget the few words we got out.
            self._log("cut_in", turn=reply.turn.number, **detail)
            self.history.pop()
            self.turn = reply.turn
            self.turn.is_over, self.turn.score = False, None
        else:
            self._log("interrupted", **detail)
            self.history.append(Said("agent", heard, self.now_ms, cut=True))
            self._open_turn(reply.held_from_ms)

    def _finish(self, reply: Reply) -> None:
        self.history.append(Said("agent", reply.playback.heard_text(), self.now_ms))
        self._log("agent_finished", reply_id=reply.reply_id)
        self.reply = None
        if reply.hang_up:
            self._hang_up("the agent ended the call")
            return
        # A sound that reaches past the end of the reply, or almost, is the caller's answer.
        sounds, self._sounds_over_agent = self._sounds_over_agent, []
        if sounds and self.tracker.quiet_ms <= EARLY_ANSWER_MS:
            start = sounds[-1].start_ms
            for sound in reversed(sounds[:-1]):
                if start - sound.end_ms > EARLY_ANSWER_MS:
                    break
                start = sound.start_ms
            self._open_turn(start)

    # -------------------------------------------------------------- silence

    def _while_nobody_speaks(self) -> None:
        """After a long silence, ask if the caller is still there. In the end, hang up."""
        if self.reply or not self.nudge_ms:
            return
        spoke = self.tracker.sound.end_ms if self.tracker.sound else 0
        if self.now_ms - max(self._last_activity_ms, spoke) < self.nudge_ms:
            return
        self._last_activity_ms = self.now_ms
        if self._nudges >= NUDGES:
            self._hang_up("nobody answered")
            return
        self._nudges += 1
        self._start_reply("silence")

    def _hang_up(self, why: str) -> None:
        self.hung_up = True
        self._log("hung_up", why=why)
        self._commands.append(HangUp(why))

    def _log(self, what: str, **detail: object) -> None:
        self.events.append(Event(self.now_ms, what, detail))


# ------------------------------------------------------------------ words that mean stop

_STOP_WORDS = {
    "actually", "don't", "excuse", "hang", "hello", "hey", "hold", "no", "nope", "not", "pardon",
    "sorry", "stop", "wait", "what", "wrong",
    # Hindi and Telugu, as speech-to-text writes them in English letters
    "aagandi", "agandi", "aagu", "arre", "kya", "nahi", "nahin", "nai", "rukiye", "ruko", "vaddu",
}  # fmt: skip


def asks_to_stop(text: str) -> bool:
    """Does this short sound mean "stop", rather than "go on, I'm listening"?

    It looks for words that mean stop, not for murmurs, because those come out of
    speech-to-text as anything at all. The model used here writes "mm-hmm" as "And I'm home".
    """
    return not _STOP_WORDS.isdisjoint(re.sub(r"[^\w\s']", " ", text.lower()).split())
