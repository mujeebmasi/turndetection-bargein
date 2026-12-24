"""Answers written as plain rules: the phone desk of a parcel company.

No model, no key, no waiting. It gives the same answer every time, which is what you want when
testing.
"""

import re
from collections.abc import AsyncIterator, Sequence

from turndetection_bargein.live.brain import BrainOutput, EndCall
from turndetection_bargein.turn_taking.messages import Said

PARCELS = {
    "481": ("It left our depot this morning, and it should reach you tomorrow, "
            "between nine and twelve."),
    "205": "It's on the van now, and the driver should be with you between two and four today.",
    "906": "It was delivered yesterday at three, and left with a neighbour at number forty.",
}  # fmt: skip

_DIGITS = {
    "zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}  # fmt: skip
_DAYS = "monday tuesday wednesday thursday friday saturday sunday tomorrow today".split()
USUAL_TIME = "between nine and twelve"


def digits_in(text: str) -> str:
    """The digits someone said: "four eight one", "double seven", "481"."""
    found, repeat = "", 1
    for word in re.findall(r"[a-z]+|\d+", text.lower()):
        if word in ("double", "triple"):
            repeat = 2 if word == "double" else 3
            continue
        digit = _DIGITS.get(word, word if word.isdigit() else "")
        found += digit * repeat if len(digit) == 1 else digit
        repeat = 1
    return found


class RuleBrain:
    name = "the desk (rules, no model)"

    async def reply(self, history: Sequence[Said], caller: str) -> AsyncIterator[BrainOutput]:
        for part in self.answer(history, caller):
            yield part

    def answer(self, history: Sequence[Said], caller: str) -> list[BrainOutput]:
        said = f" {caller.lower()} "
        asked = next((line.text.lower() for line in reversed(history) if line.who == "agent"), "")

        def heard(*words: str) -> bool:
            return any(re.search(rf"\b{word}\b", said) for word in words)

        number = digits_in(caller)
        when = _time_in(said)
        # "Friday. Actually, no, Saturday": the last one counts.
        day = max(_DAYS, key=lambda day: said.rfind(f" {day}"))
        day = day if heard(day) else ""
        on_day = day if day in ("tomorrow", "today") else f"on {day.capitalize()}"
        if not caller.strip():
            return ["Sorry, I didn't catch that.", "Could you say it again?"]
        if len(number) >= 3:
            known = next((text for key, text in PARCELS.items() if key in number), None)
            if known:
                return ["Thank you.", known, "Is there anything else?"]
            spelled = " ".join(number)
            return [f"I have {spelled}.", "I can't find a parcel with that number.",
                    "Could you check it for me?"]  # fmt: skip
        if "new address" in asked and not heard("no", "never mind"):
            return ["Thank you, I've changed it.", "Is there anything else?"]
        if when and not day:
            return [f"Sure, I've asked the driver to come {when}.", "Is there anything else?"]
        if number and "number" in asked:
            return [f"I got {' '.join(number)}, and I need at least three digits.",
                    "Could you read it out again?"]  # fmt: skip
        if heard("human", "person", "someone", "representative", "manager"):
            return ["Of course.", "Someone from our team will ring you back within the hour.",
                    "Anything else in the meantime?"]  # fmt: skip
        if heard("never arrives", "never comes", "doesn't arrive", "doesn't come", "lost"):
            return ["Then we'll look for it first, and that can take up to ten days.",
                    "If we can't find it, you get your money back."]  # fmt: skip
        if heard("refund", "refunds", "money back"):
            return [
                "Of course.",
                "If a parcel is more than five days late, you can have your delivery fee back.",
                "You don't need the receipt, only the parcel number.",
                "The money goes to the card you paid with, usually within three working days.",
            ]
        if heard("text me", "call me", "ring me", "let me know"):
            return ["Of course.", "You'll get a text an hour before it arrives."]
        if heard("open", "close", "closed", "hours"):
            return ["We're open from eight until eight, and on Sundays from nine until one."]
        if heard("address"):
            return ["Of course.", "What's the new address?"]
        if heard("cancel", "cancelled"):
            return ["I can do that.", "Which day is it booked for?"]
        if day and "booked for" in asked:
            return [f"Done, the one {on_day} is cancelled.", "Is there anything else?"]
        if heard("neighbour", "neighbor", "leave it"):
            return ["No problem, I'll tell the driver.", "Is there anything else?"]
        if day:
            return [f"No problem, I've moved it. It'll come {on_day}, {when or USUAL_TIME}.",
                    "Is there anything else?"]  # fmt: skip
        if heard("change", "move", "reschedule", "another day", "different day"):
            return ["I can do that.", "Which day would suit you?"]
        if heard("where", "parcel", "package", "delivery", "track", "arrived", "waiting", "late"):
            return ["Let me look.", "Could you read me the parcel number?"]
        if heard(
            "bye", "goodbye", "that's all", "that is all", "that's everything", "nothing else"
        ):
            return ["Thanks for calling. Goodbye!", EndCall()]
        # One short word is easily misheard ("nope" as "no pad"), so its beginning will do.
        declines = heard("no", "nope", "nah", "thanks", "thank you") or caller[:2].lower() == "no"
        if "anything else" in asked and declines:
            return ["Thanks for calling. Goodbye!", EndCall()]
        if heard("hello", "hi", "hey"):
            return ["Hello! Are you calling about a parcel?"]
        if heard("thanks", "thank you", "great", "perfect"):
            return ["You're welcome.", "Is there anything else?"]
        if heard("yes", "yeah", "yep", "sure", "okay"):
            return ["Great.", "Could you read me the parcel number?"]
        if heard("no", "nope"):
            return ["Okay.", "What can I do for you?"]
        return ["I can check a parcel, move a delivery, or explain refunds.",
                "Which one would you like?"]  # fmt: skip


def _time_in(said: str) -> str:
    """When they'd like it, in their own words: "after five", "in the afternoon"."""
    hours = "|".join([*(word for word in _DIGITS if word != "o"), "ten", "eleven", "twelve"])
    if found := re.search(rf"\b(after|before) (about )?({hours}|\d+)\b", said):
        return f"{found[1]} {found[3]}"
    if found := re.search(r"\b(morning|afternoon|evening)\b", said):
        return f"in the {found[1]}"
    return ""
