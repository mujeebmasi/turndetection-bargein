"""Answers from a language model, through any OpenAI-style API: Groq, OpenAI, or Ollama on this
computer. If it's slow or down, the rules in `rule_brain.py` answer instead, so the caller never
sits in silence.
"""

import json
import os
import re
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass

import httpx

from turndetection_bargein.live.brain import BrainOutput, EndCall
from turndetection_bargein.live.rule_brain import PARCELS, RuleBrain
from turndetection_bargein.turn_taking.messages import Said

INSTRUCTIONS = """You are Maya, on the phone for Swift Parcel, a delivery company.
This is a spoken call. Answer in one or two short sentences, the way people talk. No lists,
no symbols, no emoji. Write numbers as words, and parcel numbers digit by digit.
If you need something, ask one question at a time.
If your last line was cut short, the caller did not hear the rest of it.

What you know:
{facts}
Open eight until eight, Sundays nine until one. A parcel more than five days late gets its
delivery fee back, paid to the card within three working days. You can move a delivery to
any day. For anything else, someone will ring them back within the hour.

When the caller has nothing more to ask, say goodbye and end with [END]."""


@dataclass(frozen=True)
class ModelSettings:
    base_url: str
    model: str
    key: str = ""

    @staticmethod
    def from_environment() -> "ModelSettings | None":
        """LLM_API_KEY alone means Groq; LLM_BASE_URL and LLM_MODEL point anywhere else."""
        key, base = os.environ.get("LLM_API_KEY", ""), os.environ.get("LLM_BASE_URL", "")
        if not key and not base:
            return None
        return ModelSettings(
            base_url=(base or "https://api.groq.com/openai/v1").rstrip("/"),
            model=os.environ.get("LLM_MODEL") or "openai/gpt-oss-20b",
            key=key,
        )


class LanguageModelBrain:
    def __init__(
        self,
        settings: ModelSettings,
        client: httpx.AsyncClient | None = None,
        patience_s: float = 4,
    ) -> None:
        self.settings = settings
        self.name = settings.model
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(20, read=patience_s))
        self._instead = RuleBrain()

    async def reply(self, history: Sequence[Said], caller: str) -> AsyncIterator[BrainOutput]:
        said_something = False
        try:
            async for part in _sentences(self._stream(history, caller)):
                said_something = True
                yield part
        except (httpx.HTTPError, json.JSONDecodeError, KeyError):
            pass
        if not said_something:
            async for part in self._instead.reply(history, caller):
                yield part

    async def _stream(self, history: Sequence[Said], caller: str) -> AsyncIterator[str]:
        facts = "\n".join(f"Parcel {' '.join(key)}: {text}" for key, text in PARCELS.items())
        messages = [{"role": "system", "content": INSTRUCTIONS.format(facts=facts)}]
        for line in history:
            if not line.text:
                continue
            text = f"{line.text}--" if line.cut else line.text
            role = "user" if line.who == "caller" else "assistant"
            messages.append({"role": role, "content": text})
        messages.append({"role": "user", "content": caller})
        request = {"model": self.settings.model, "messages": messages, "stream": True,
                   "temperature": 0.4, "max_tokens": 300}  # fmt: skip
        headers = {"Authorization": f"Bearer {self.settings.key}"} if self.settings.key else {}
        url = f"{self.settings.base_url}/chat/completions"
        async with self._client.stream("POST", url, json=request, headers=headers) as answer:
            answer.raise_for_status()
            async for line in answer.aiter_lines():
                if not line.startswith("data:") or line.strip() == "data: [DONE]":
                    continue
                choices = json.loads(line[5:]).get("choices") or [{}]
                if text := (choices[0].get("delta") or {}).get("content"):
                    yield text


async def _sentences(chunks: AsyncIterator[str]) -> AsyncIterator[BrainOutput]:
    """Cut a stream of text into sentences, so the first can be spoken while the rest come."""
    text = ""
    async for chunk in chunks:
        text += chunk
        if "<think>" in text and "</think>" not in text:
            continue
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        while found := re.match(r"\s*(.{2,}?[.!?])\s+(?=\S)", text, flags=re.DOTALL):
            if sentence := _speakable(found[1]):
                yield sentence
            text = text[found.end() :]
    goodbye = "[END]" in text
    if sentence := _speakable(text):
        yield sentence
    if goodbye:
        yield EndCall()


def _speakable(text: str) -> str:
    text = re.sub(r"\[END\]|[*_#`]", "", text)
    return " ".join(text.split())
