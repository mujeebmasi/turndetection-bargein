"""What the agent says: the parts that both kinds of brain share.

This project is about *when* the agent talks, so what it says is kept simple. There are two brains:
`rule_brain.py` needs no model and no key, and `language_model.py` asks a real language model.
"""

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Protocol

from turndetection_bargein.turn_taking.messages import Said

GREETING = "Swift Parcel, this is Maya. How can I help?"
STILL_THERE = "Are you still there?"


@dataclass(frozen=True)
class EndCall:
    """Said last: end the call once the caller has heard everything before it."""


BrainOutput = str | EndCall


class Brain(Protocol):
    name: str

    def reply(self, history: Sequence[Said], caller: str) -> AsyncIterator[BrainOutput]: ...
