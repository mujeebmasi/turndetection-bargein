"""Speech-to-text and the agent's voice, each on a thread of its own, so the call never waits."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from turndetection_bargein.live.brain import GREETING, STILL_THERE
from turndetection_bargein.speech import Transcriber, Voice


class SpeechWorker:
    """Speech-to-text and the voice, each on a thread of its own so the line never waits."""

    def __init__(self) -> None:
        self._transcriber = Transcriber()
        self._voice = Voice("kristin")
        self._listening = ThreadPoolExecutor(1, thread_name_prefix="listen")
        self._speaking = ThreadPoolExecutor(1, thread_name_prefix="speak")
        self._spoken: dict[str, np.ndarray] = {}

    async def warm_up(self) -> None:
        """The first run of a model is slow. Better now than when someone is waiting."""
        await self.say(GREETING)
        await self.say(STILL_THERE)
        await self.hear(np.zeros(8000, dtype=np.int16))

    async def hear(self, audio: np.ndarray) -> str:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._listening, self._transcriber.text, audio)

    async def say(self, text: str) -> np.ndarray:
        if text not in self._spoken:
            loop = asyncio.get_running_loop()
            audio = await loop.run_in_executor(self._speaking, self._voice.say, text)
            if len(self._spoken) > 500:
                self._spoken.clear()
            self._spoken[text] = audio
        return self._spoken[text]
