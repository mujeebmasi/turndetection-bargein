"""Your Twilio account: the keys, checking them, and placing a call."""

import os
import re
from dataclasses import dataclass, field

import httpx


class PhoneProblem(RuntimeError):
    """Something about the phone side isn't right. The message says what to do."""


def phone_number(text: str, what: str) -> str:
    """A number the way Twilio wants it: a plus, the country, and no spaces."""
    number = re.sub(r"[\s().-]", "", text)
    if not re.fullmatch(r"\+[1-9]\d{6,14}", number):
        raise PhoneProblem(
            f"{what} should start with a plus and the country code, like +12025550123."
        )
    return number


@dataclass(frozen=True)
class TwilioAccount:
    """Twilio's keys, from the environment or a .env file."""

    sid: str
    user: str  # the account SID, or an API key's SID
    password: str = field(repr=False)  # the auth token, or the API key's secret
    number: str = ""

    @staticmethod
    def from_environment() -> "TwilioAccount":
        def read(name: str) -> str:
            return os.environ.get(name, "").strip()

        sid, number = read("TWILIO_ACCOUNT_SID"), read("TWILIO_NUMBER")
        key, secret, token = (
            read("TWILIO_API_KEY"),
            read("TWILIO_API_SECRET"),
            read("TWILIO_AUTH_TOKEN"),
        )
        if key and secret:
            user, password = key, secret
        else:
            user, password = sid, token
        missing = [
            name
            for name, value in [
                ("TWILIO_ACCOUNT_SID", sid),
                ("TWILIO_AUTH_TOKEN (or TWILIO_API_KEY and TWILIO_API_SECRET)", password),
                ("TWILIO_NUMBER", number),
            ]
            if not value
        ]
        if missing:
            raise PhoneProblem(f"Missing in .env: {', '.join(missing)}")
        if not sid.startswith("AC"):
            raise PhoneProblem("TWILIO_ACCOUNT_SID should start with AC. Is it an API key?")
        return TwilioAccount(sid, user, password, phone_number(number, "TWILIO_NUMBER"))


# What a trial can't do: https://www.twilio.com/docs/usage/trials/try-out-voice
_TRIAL = (
    "This is a trial account. It can only ring numbers it has verified, and the newer trials "
    "can't do this at all: you'd hear \"The Stream verb is not available on trial accounts\". "
    "Upgrading the account at Twilio lifts both."
)


class TwilioApi:
    """The few requests that are needed: check the account, place a call, follow it, end it."""

    API = "https://api.twilio.com/2010-04-01"

    def __init__(
        self, account: TwilioAccount, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.account = account
        self._http = httpx.AsyncClient(
            base_url=f"{self.API}/Accounts/{account.sid}",
            auth=(account.user, account.password),
            timeout=15,
            transport=transport,
        )

    async def check(self, to: str | None = None) -> list[str]:
        """Finds the usual mistakes without ringing anyone.

        Keys that don't work raise a PhoneProblem. Anything else is a warning, because it's
        Twilio that decides in the end.
        """
        number, warnings = self.account.number, []
        if not await self._has("IncomingPhoneNumbers", "incoming_phone_numbers", number):
            if not await self._has("OutgoingCallerIds", "outgoing_caller_ids", number):
                warnings.append(f"{number} isn't one of this account's numbers. Is it right?")
        try:
            about = await self._request("GET", f"{self.API}/Accounts/{self.account.sid}.json")
        except PhoneProblem:
            return warnings  # the keys work, but most API keys may not ask about the account
        if about.get("status", "active") != "active":
            warnings.append(f"This Twilio account is {about['status']}.")
        if about.get("type") == "Trial":
            warnings.append(_TRIAL)
            if to and not await self._has("OutgoingCallerIds", "outgoing_caller_ids", to):
                warnings.append(f"{to} isn't among the numbers it has verified.")
        return warnings

    async def _has(self, kind: str, listed_as: str, number: str) -> bool:
        found = await self._request("GET", f"/{kind}.json", params={"PhoneNumber": number})
        return bool(found.get(listed_as))

    async def call(self, to: str, stream_url: str, longest_s: int = 600) -> str:
        """Ring a number and connect it to our WebSocket. Returns the call's id."""
        twiml = f'<Response><Connect><Stream url="{stream_url}"/></Connect></Response>'
        form = {
            "To": to,
            "From": self.account.number,
            "Twiml": twiml,
            "Timeout": "30",
            "TimeLimit": str(longest_s),
        }
        return (await self._request("POST", "/Calls.json", form))["sid"]

    async def status(self, call: str) -> str:
        """queued, ringing, in-progress, completed, busy, failed, no-answer or canceled."""
        return (await self._request("GET", f"/Calls/{call}.json"))["status"]

    async def end(self, call: str) -> None:
        await self._request("POST", f"/Calls/{call}.json", {"Status": "completed"})

    async def close(self) -> None:
        await self._http.aclose()

    async def _request(
        self, method: str, path: str, form: dict | None = None, params: dict | None = None
    ) -> dict:
        try:
            answer = await self._http.request(method, path, data=form, params=params)
        except httpx.HTTPError as error:
            raise PhoneProblem(f"Twilio can't be reached: {type(error).__name__}") from None
        if answer.status_code < 300:
            return answer.json()
        raise PhoneProblem(_explain(answer))


# What Twilio's most likely refusals mean, and what to do about them.
_HINTS = {
    20003: "Twilio didn't accept the keys. Check TWILIO_ACCOUNT_SID and the token in .env.",
    21210: "TWILIO_NUMBER isn't a number of this Twilio account.",
    21211: "That isn't a phone number Twilio can call. Use the full form, like +12025550123.",
    21212: "TWILIO_NUMBER isn't a valid number. Use the full form, like +12025550123.",
    21215: "This Twilio account may not call that country yet. Switch it on under Voice > "
    "Settings > Geo permissions.",
    21216: "Twilio blocks calls to that number.",
    21219: "A trial account can only call numbers it has verified. Add this one under Phone "
    "Numbers > Verified Caller IDs.",
}


def _explain(answer: httpx.Response) -> str:
    try:
        problem = answer.json()
    except ValueError:
        problem = {}
    code = problem.get("code")
    said = problem.get("message") or f"HTTP {answer.status_code}"
    return f"{_HINTS[code]} (Twilio error {code})" if code in _HINTS else f"Twilio: {said}"
