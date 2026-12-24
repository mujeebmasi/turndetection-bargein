"""The messages that go in and out of the engine, and the notes it keeps.

into the engine    ReplyPart, CallerSaid, ReplyFailed, SoundText
out of the engine  PlayAudio, ClearAudio, PrepareReply, CancelReply, TranscribeSound, HangUp
its notes          Event (what happened, and when) and Said (who said what)
"""

from dataclasses import dataclass, field

import numpy as np

from turndetection_bargein.turn_taking.playback import SpeechPiece


@dataclass(frozen=True)
class ReplyPart:
    """Part of the reply that PrepareReply asked for. The last part may be empty."""

    reply_id: int
    piece: SpeechPiece | None = None
    last: bool = False
    hang_up: bool = False  # end the call once this reply has been heard


@dataclass(frozen=True)
class CallerSaid:
    """What the caller's turn was, in words."""

    reply_id: int
    text: str


@dataclass(frozen=True)
class ReplyFailed:
    reply_id: int
    why: str


@dataclass(frozen=True)
class SoundText:
    """What a short sound over the agent's voice was."""

    sound: int
    text: str


Message = ReplyPart | CallerSaid | ReplyFailed | SoundText


# ------------------------------------------------------------------ asked by the engine


@dataclass(frozen=True)
class PlayAudio:
    frame: np.ndarray


@dataclass(frozen=True)
class ClearAudio:
    """Drop everything that was sent and hasn't been played yet."""


@dataclass(frozen=True)
class PrepareReply:
    """Prepare a reply. `why` is "opening", "turn" or "silence"."""

    reply_id: int
    why: str
    turn: int = 0
    audio: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int16))


@dataclass(frozen=True)
class CancelReply:
    """Stop preparing that reply; nobody will hear it."""

    reply_id: int


@dataclass(frozen=True)
class TranscribeSound:
    """What was this short sound? Answer with SoundText."""

    sound: int
    audio: np.ndarray


@dataclass(frozen=True)
class HangUp:
    why: str


Command = PlayAudio | ClearAudio | PrepareReply | CancelReply | TranscribeSound | HangUp


# ------------------------------------------------------------------ what happened


@dataclass(frozen=True)
class Event:
    at_ms: float
    what: str
    detail: dict[str, object] = field(default_factory=dict)


@dataclass
class Said:
    """One line of the conversation as the caller experienced it."""

    who: str  # "caller" or "agent"
    text: str
    at_ms: float
    cut: bool = False  # the caller cut the agent off; `text` is only what was heard
