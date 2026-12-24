# turndetection-bargein

**Turn detection and barge-in for voice agents: when to start talking, and when to stop. Replay a phone
call with different settings, and hear what would have changed.**

[Try it in your browser](https://mujeebmasi.github.io/turndetection-bargein/), with ten difficult callers and
nothing to install.

![The wait goes from 500 to 1150 ms. The five places where the agent cut the caller off disappear one by one, and its replies come a third of a second later.](docs/slider.gif)

A voice agent has a few numbers that decide how it feels to talk to. How long does it wait before
answering? How much speech makes it stop talking? Too low, and it cuts people off halfway through
their phone number. Too high, and every reply is slow.

You can set them by feel, or you can try them on calls you already have. Drop a two-channel
recording into the page, move a slider, and the call is made again: the same caller, other settings.
You see where the agent would have cut in, and you can listen to it. Give it more calls, and it
tries hundreds of settings on every pause in them and writes down the best ones the way your
platform wants them: Pipecat, LiveKit, Vapi, Retell or Bolna.

It needs no API key, runs on a laptop's CPU, and your recordings stay on your computer.

## Install it

For your own calls it has to run on your own computer. You need [uv](https://docs.astral.sh/uv/).

```
git clone https://github.com/mujeebmasi/turndetection-bargein
cd turndetection-bargein
uv sync --extra live
uv run turndetection-bargein serve
```

The short version, in a terminal:

```
$ uv run turndetection-bargein demo

                                              500 ms timer                    tuned
                                      cut off  reply after     cut off  reply after
  Answers before the question ends          - of 4  870 ms          - of 4  1195 ms
  Finishes, then adds something             2 of 4  845 ms          - of 4  1185 ms
  Coughs, and a door slams                  - of 3  860 ms          - of 3  1193 ms
  Cuts in with a correction                 - of 4  845 ms          - of 4  1180 ms
  Gives an address in parts                 2 of 6  843 ms          - of 6  1180 ms
  Reads out a number with gaps              3 of 5  824 ms          - of 5  1156 ms
  Answers in one word                       - of 6  850 ms          - of 6  1183 ms
  Stops the agent with one word             - of 6  933 ms          - of 6  1203 ms
  Says "mm-hm" while listening              - of 3  800 ms          - of 3  1140 ms
  Thinks aloud                              4 of 5  872 ms          2 of 5  1204 ms
  Together                                11 of 46  858 ms         2 of 46  1183 ms

Tuned: wait 1150 ms; stop after 300 ms
```

## What the ten callers show

**Waiting costs less than it seems, up to a point.** An agent that starts preparing its reply
during the pause can't talk before that reply is ready. Here it begins after 200 ms and needs
600 ms, so a 500 ms timer answers no sooner than an 800 ms one, and cuts off just as many. Below
that point, a shorter wait buys nothing at all.

**A turn detection model helps most when you're strict.** If no turn may be cut off, a plain timer
has to wait 1.65 s before every reply. [Smart Turn](https://github.com/pipecat-ai/smart-turn) hears
whether the caller sounds finished, so the agent only has to wait that long when they don't, and
replies come 0.3 s sooner. If you accept 5% cut-offs, there's nothing in it.

| Turns you'd let it cut off | A plain timer replies after | With Smart Turn |
| --- | --- | --- |
| 0% | 1650 ms | 1344 ms |
| 5% | 1150 ms | 1150 ms |
| 10% | 1150 ms | 1073 ms |
| 20% | 900 ms | 823 ms |

Smart Turn's answer is a number from 0 to 1, and above 0.5 counts as finished. Its makers
[advise against](https://github.com/pipecat-ai/pipecat/issues/4478) moving that line. I tried it
anyway: on the calls it was moved for, replies came up to 90 ms sooner, but on calls it hadn't seen
46 ms at best, and once with more cut-offs. They're right, so I left it alone.

It's also jumpy. Move the same audio by 24 ms or less, and 16 of 72 pauses get both verdicts. So
the tuner listens to each pause five times, a few milliseconds apart, and a setting that only worked by
luck doesn't win.

**No single number tells "mm-hm" from "No!".** If 300 ms of speech stops the agent, it hesitates at
7 of 8 murmurs and coughs. At 700 ms it hesitates at none, and talks over 2 of 4 real
interruptions. You need the words for that, which is why the live agent goes quiet first, and
carries on where it left off if all it heard was "mm-hm".

![The Tune page. A chart shows the share of turns cut off against the time until the agent replies, for a plain timer and for Smart Turn. The best setting under 5% is marked.](docs/tune.png)

These callers are synthetic, and 26 pauses is not many. Take the method from here and the numbers
from your own calls. The `tune` command tells you the same when it has too little to go on, and it
always gives a second figure, for calls that weren't used to choose the settings. That's the one to
look at. With 10% accepted, timers chosen on nine calls cut off 13% of the turns in the tenth.
[A paper from this December](https://arxiv.org/abs/2612.12906) saw the same on human speech:
settings tuned to stay under a limit went over it in 40 to 50% of held-out splits.

## On your own calls

```
uv run turndetection-bargein import call.wav --name "Angry about a refund"
uv run turndetection-bargein tune                                      # the best settings for all your calls
uv run turndetection-bargein tune --show vapi                          # ... as Vapi's JSON, or pipecat, livekit, retell, bolna
uv run turndetection-bargein test --max-cut-offs 5 --timer --wait 700  # fails if it's worse; for CI
```

The recording needs the caller and the agent on separate channels: Vapi's stereo recording,
Twilio's dual-channel one, Retell's multi-channel one, or any other. MP3 works too if ffmpeg is
installed. The dashboard does all of this as well.

## On a real phone

The engine that makes the replays also answers real calls. Speech-to-text and the voice run on the
CPU as well, so it still needs no key except Twilio's.

```
uv run turndetection-bargein setup                      # 140 MB of speech models
uv run turndetection-bargein rehearse                   # a built-in caller rings it, without a phone
cp .env.example .env                                    # and put your Twilio keys in
uv run turndetection-bargein phone --check              # are the keys and numbers right?
uv run turndetection-bargein phone --call +12025550123  # it rings you
```

Or use your browser's microphone, on the dashboard's Talk page. The answers come from a small
parcel desk made of plain rules, or from any model with an OpenAI-style API (Groq, or Ollama on
your own computer). When you hang up, the call is in the dashboard, and with the same settings its
replay is the same call down to the sample.

With three built-in callers talking to it at once and the wait at 1150 ms, replies started about
1180 ms after the caller stopped. The way to the phone and back adds under 20 ms on one computer,
and added 73 ms through a Cloudflare tunnel.

## How it works

```mermaid
flowchart LR
    recording[Recording of a call] --> plan[Who says what, and when]
    built[Built-in caller] --> plan
    plan -- 20 ms of audio at a time --> engine[Turn-taking engine]
    phone[Twilio or a browser] <-- 20 ms of audio at a time --> engine
    settings[Settings] --> engine
    engine --> result[The call as sound, and its numbers]
    phone -- the log of a live call --> plan
```

**The audio is the clock.** The [engine](src/turndetection_bargein/turn_taking/engine.py) gets the caller's audio 20 ms at a
time and says what to do next: play this, throw away what's queued, start thinking. It never looks
at a clock and does no input or output, so it can't tell a phone line from a file. A call is a
plain function of the audio, the answers and the settings. That's what makes a replay exact, and a
minute of phone call takes a second or two.

**The caller is played back, the agent is worked out again.** If the agent cuts them off, they keep
talking. If it never answers, they ask again. The two models that listen,
[Silero VAD](https://github.com/snakers4/silero-vad) and Smart Turn, are the ones that answer real
calls.

**Going quiet comes first, deciding second.** When someone talks over the agent for long enough, it
goes quiet. If the sound turns out short, with no "no" or "wait" in it, the agent carries on from
where it stopped. Otherwise it was an interruption, and whatever the caller didn't get to hear is
taken out of the agent's memory.

**Tuning doesn't replay everything.** Whether a wait of 600 ms cuts someone off depends only on how
long they pause and how finished they sound. So all the pauses are listened to first, hundreds of
settings are tried on that list, and the winner is replayed in full to check that the shortcut
told the truth.

## How I know it works

| Question | Check | Result |
| --- | --- | --- |
| Does the engine ever do something impossible? | The `stress` command makes up calls with bad pauses, coughs, delays and lost audio, and checks seven rules against the sound itself | 3,000 calls, 20.7 hours of phone time in two minutes, no rule broken |
| Would that notice a bug? | The tests break the engine on purpose, in three ways | Each one is noticed within 30 made-up calls |
| Is a replay of a live call exact? | The `rehearse` command runs each call again from its log and compares every sample | Identical, with three calls at once too (on the same computer, see below) |
| Does the demo on the web tell the truth? | 300 random slider positions, compared with the real dashboard | The same numbers, and the same sound, sample for sample |
| And everything else? | `pytest` | 259 tests |

The stress test earned its place. It found that with a wait of 140 ms, the agent could decide that
the caller was finished while they were still speaking, because it takes 200 ms of quiet before
anything counts as a pause. Shorter waits are refused now. Twice the engine was right and my rule
was wrong, and both of those calls are tests. When a call does break a rule, `stress --seed`
with its number makes it again, cuts it down to the smallest call that still goes wrong, and prints
that step by step.

It also missed a bug. After a pause of almost exactly 0.2 s, the agent answered the first half of a
sentence and never noticed the second. Silero judges 32 ms of sound at a time and the engine 20, so
for a moment one of them saw a pause where the other still saw a gap between two words. The made-up
calls were heard in steps of 20 ms, where that can't happen. What gave it away: one caller's replay
changed when the wait went from 500 to 800 ms, although the agent needs 800 ms to think anyway. Now
half of the made-up calls are heard in steps of 32 ms.

## What it can't do

- A replay assumes that the caller says the same things whatever the agent does. Real people who
  are cut off sometimes stop and start over.
- For a call from another platform, the agent's timing is this engine's idea of it. Use it to compare
  settings with each other, not to predict that platform to the millisecond.
- A recording doesn't have the words an interrupted agent never got to say, so those replies end
  where they were cut.
- With Smart Turn, a replay is only sure to be exact on the kind of computer that took the call,
  because another processor's rounding can be enough to change its verdict. For the ten callers its
  verdicts come with the project, so those are the same everywhere.
- Everything has been tried in English. The timing doesn't use words, and Smart Turn knows 23
  languages, Hindi, Bengali and Marathi among them, so others may well work. The local
  speech-to-text is English only, and it mishears digits on phone audio.
- The phone part has been tested with a stand-in that speaks Twilio's messages, and through a real
  tunnel, but not yet on a real phone number.

## Related

[hotato](https://github.com/attenlabs/hotato) finds the moments in a two-channel recording where an
agent talks over people, says which setting to look at, and plays the caller to your running agent
to see whether a change helped.
[Cekura](https://www.cekura.ai/blogs/test-new-llm-model-versions-with-real-production-calls-cekura)
and [Roark](https://www.ycombinator.com/launches/Mnq-roark-the-observability-testing-platform-for-voice-ai)
replay old calls against a new version of your agent too, and check far more than timing.

They test the agent you have. This one needs only the recording, so it can try hundreds of settings
on ten calls in eight seconds and show what each of them costs. But the agent in its replays is
its own. So choose a setting here, and then check it on the real thing.

[LiveKit's eot-bench](https://github.com/livekit/eot-bench) compares turn detection models on a
fixed set of human recordings. It tells you which model is better, not what to set for your calls.

## The code

| Folder | What's in it |
| --- | --- |
| [`turn_taking/`](src/turndetection_bargein/turn_taking) | The heart of it: when the agent speaks, waits and stops. Start with `engine.py` |
| [`replays/`](src/turndetection_bargein/replays) | Makes a call again with other settings, and counts what went wrong |
| [`calls/`](src/turndetection_bargein/calls) | The calls themselves: the ten callers, your recordings, and how a recording is understood |
| [`tuning/`](src/turndetection_bargein/tuning) | Finds the best settings, and writes them down for each platform |
| [`dashboard/`](src/turndetection_bargein/dashboard) | The web server. The page itself is in [`web/src/`](web/src), one folder per page |
| [`live/`](src/turndetection_bargein/live) | Real calls, from a phone or the browser: speech-to-text, answers, voice |
| [`stress_test/`](src/turndetection_bargein/stress_test) | Thousands of made-up calls, and the rules none of them may break |

`cli.py` lists the commands, and `commands.py` says what each one does. Every file begins with a few
lines about what it's for.

```
uv sync --all-extras
uv run pytest -n 4
uv run ruff check
cd web && npm ci && npm run build  # the page, into src/turndetection_bargein/dashboard/page
uv run python web/demo.py          # the demo for the web, into web/demo
```

MIT licence. The models and voices it uses have their own, listed in
[THIRD_PARTY.md](THIRD_PARTY.md).
