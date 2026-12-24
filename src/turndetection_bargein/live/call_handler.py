"""Answers calls: one set of models, and any number of calls at once."""

import asyncio
from datetime import datetime

from turndetection_bargein.calls import library
from turndetection_bargein.live.brain import Brain
from turndetection_bargein.live.language_model import LanguageModelBrain, ModelSettings
from turndetection_bargein.live.live_call import Connection, LiveCall
from turndetection_bargein.live.rule_brain import RuleBrain
from turndetection_bargein.live.save_call import save_call
from turndetection_bargein.live.speech_worker import SpeechWorker
from turndetection_bargein.settings import Settings


class CallHandler:
    def __init__(self, speech: SpeechWorker, brain: Brain | None = None) -> None:
        self.speech = speech
        self.brain = brain or brain_from_environment()

    def pick_up(self, line: Connection, settings: Settings, **options) -> LiveCall:
        return LiveCall(settings, self.brain, self.speech, line, **options)

    async def put_down(self, call: LiveCall, name: str = "") -> library.SavedCall | None:
        """The call is over: save it, unless nothing was said."""
        await call.close()
        name = name or f"Call at {datetime.now():%H:%M}"
        return await asyncio.to_thread(save_call, call, name)


def brain_from_environment() -> Brain:
    model = ModelSettings.from_environment()
    return LanguageModelBrain(model) if model else RuleBrain()
