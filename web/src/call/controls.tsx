// The sliders and checkboxes for the settings, and what each position would mean for this call.
import { inDemo, type Call, type CallTimeline, type Pauses, type PhoneLine, type Settings } from "../api";
import { Slider, type Tick } from "../parts/slider";
import { count, exactly, seconds, times } from "../parts/words";

const LONGEST_WAIT = inDemo ? 2000 : 3000;
// The demo has Smart Turn's waits in steps of 100 ms, and what the Tune page found in between.
const smartStep = (wait: number) => (inDemo && wait % 100 === 0 ? 100 : 50);

interface ControlsProps {
  call: Call;
  pauses: Pauses | null;
  settings: Settings;
  line: PhoneLine;
  after: CallTimeline | null; // the call with these settings, once it's there
  onSettings: (settings: Settings) => void;
  onLine: (line: PhoneLine) => void;
}

export function Controls({ call, pauses, settings, line, after, onSettings, onLine }: ControlsProps) {
  const set = (changes: Partial<Settings>) => {
    const next = { ...settings, ...changes };
    if (changes.wait_ms && next.max_wait_ms < next.wait_ms) next.max_wait_ms = next.wait_ms;
    if (changes.max_wait_ms && next.max_wait_ms < next.wait_ms) next.wait_ms = next.max_wait_ms;
    onSettings(next);
  };
  const think = line.think_ms ?? call.think_ms;
  const least = settings.head_start ? (pauses?.listen_ms ?? 200) + think : think;
  /** How much quiet there is before the agent is heard, when it waits this long. */
  const talksAfter = (wait: number) => (settings.head_start ? Math.max(wait, least) : wait + think);

  const blind = pauses?.blind_ms ?? 0;
  const unsure = (score: number) => settings.smart_turn && score < settings.finished_score;
  const ticksFor = (wait: number, whenUnsure: boolean): Tick[] =>
    (pauses?.pauses ?? [])
      .filter((pause) => unsure(pause.score) === whenUnsure)
      .map((pause) => {
        // While the slider moves this is a forecast. For a pause about as long as the wait it
        // can be off, because a few milliseconds decide. Then the replay says what happened.
        const wrong = after
          ? cutInto(pause, after, blind)
          : pause.ms + blind > talksAfter(wait);
        const what = wrong ? "the agent cuts in" : "the agent waits";
        return { ms: pause.ms, wrong, title: `A pause of ${seconds(pause.ms, 2)}: ${what}` };
      });
  const sure = ticksFor(settings.wait_ms, false);
  const unfinished = ticksFor(settings.max_wait_ms, true);
  const tooSlow = slowEnds(talksAfter(settings.wait_ms), talksAfter(settings.max_wait_ms), after)
    ?? (pauses?.ends ?? []).filter(unsure).length;
  const over = pauses?.over ?? [];
  const onlyStops = inDemo && over.length > 0;
  const whenUnsure = (
    <Slider
      label="Wait, if they don't" value={settings.max_wait_ms} least={200} most={LONGEST_WAIT}
      step={smartStep(settings.max_wait_ms)}
      ticks={unfinished} filled={talksAfter(settings.max_wait_ms)}
      onChange={(max_wait_ms) => set({ max_wait_ms })}
    >
      {whatHappens(unfinished, talksAfter(settings.max_wait_ms), sure.length + unfinished.length)}{" "}
      {tooSlow > 0 && (
        <>
          It also misjudges the end of {count(tooSlow, "turn")} of {pauses!.ends.length}, and keeps
          the caller waiting this long.
        </>
      )}
    </Slider>
  );

  return (
    <section className="controls">
      <div className="controls-head">
        <h2>Change the settings</h2>
        <button className="text-button" onClick={() => onSettings({ ...settings, ...call.start })}>
          {call.source === "written" ? "Back to the common setup" : "Back to how it was"}
        </button>
      </div>
      <div className={over.length ? "sliders in-columns" : "sliders"}>
        {!onlyStops && (
          <div className="slider-group">
            <Slider
              label={settings.smart_turn ? "Wait, if they sound finished" : "Wait before answering"}
              value={settings.wait_ms} least={200} most={LONGEST_WAIT} ticks={sure}
              step={settings.smart_turn ? smartStep(settings.wait_ms) : 50}
              filled={talksAfter(settings.wait_ms)} onChange={(wait_ms) => set({ wait_ms })}
            >
              {pauses
                ? whatHappens(sure, talksAfter(settings.wait_ms), sure.length + unfinished.length)
                : "Listening to the pauses…"}
              {settings.head_start && settings.wait_ms < least && (
                <> Below {exactly(least)}, waiting less changes nothing: thinking takes that long.</>
              )}
            </Slider>
            <label className="check">
              <input
                type="checkbox" checked={settings.smart_turn}
                onChange={(event) => set({ smart_turn: event.target.checked })}
              />
              <span>
                Listen for whether they sound finished
                <small>Smart Turn, a small model that hears the difference between "um" and a full stop</small>
              </span>
            </label>
            {over.length > 0 && settings.smart_turn && whenUnsure}
          </div>
        )}
        {over.length === 0 && settings.smart_turn && whenUnsure}
        {over.length > 0 && (
          <div className="slider-group">
            <StopSlider over={over} settings={settings} set={set} />
            <MurmurSlider over={over} settings={settings} set={set} />
          </div>
        )}
      </div>
      {inDemo ? (
        <p className="demo-note">
          {onlyStops && "In this demo, the agent always waits 500 ms before it answers this caller. "}
          On your own computer, you can change more: how long the agent thinks, and what the phone
          line does to the sound.
        </p>
      ) : (
        <details>
          <summary>The agent's speed and the phone line</summary>
          <div className="sliders">
            <Slider
              label="Time to think of a reply" value={Math.round(think)} most={3000} step={50}
              onChange={(think_ms) => onLine({ ...line, think_ms })}
            >
              Speech-to-text, the language model and the voice, together.
            </Slider>
            <Slider
              label="Delay on the line, each way" value={line.delay_ms} most={500} step={10}
              onChange={(delay_ms) => onLine({ ...line, delay_ms })}
            >
              On a phone network, 100 to 300 ms is usual.
            </Slider>
            <label className="check">
              <input
                type="checkbox" checked={settings.head_start}
                onChange={(event) => set({ head_start: event.target.checked })}
              />
              <span>
                Start thinking during the pause
                <small>If the caller carries on, the reply is thrown away</small>
              </span>
            </label>
            <label className="check">
              <input
                type="checkbox" checked={line.echo > 0}
                onChange={(event) => onLine({ ...line, echo: event.target.checked ? 0.12 : 0 })}
              />
              <span>
                The caller is on a loudspeaker
                <small>Their microphone picks the agent up too</small>
              </span>
            </label>
          </div>
        </details>
      )}
    </section>
  );
}

/** Did the agent start talking during this pause, in the replay? */
function cutInto(pause: Pauses["pauses"][number], after: CallTimeline, blind: number): boolean {
  const said = after.caller.find((block) => block.line === pause.line && block.kind !== "again");
  if (!said) return false;
  const from = said.start_ms + pause.at_ms;
  const until = from + pause.ms + 2 * blind;
  return after.agent.some(
    (block) => block.kind === "cut-in" && block.start_ms > from && block.start_ms < until,
  );
}

/** How often the caller was finished and still had to sit through the long wait, once the replay
 * can tell. With two waits this close, nobody would notice. */
function slowEnds(short: number, long: number, after: CallTimeline | null): number | null {
  if (long - short < 200) return 0;
  const between = (short + long) / 2;
  return after && after.marks.filter((mark) => mark.kind === "answered" && mark.ms > between).length;
}

/** The sentence under a slider. */
function whatHappens(ticks: Tick[], talksAfter: number, all: number): string {
  const judged = ticks.length < all;
  const wrong = ticks.filter((tick) => tick.wrong).length;
  const start = `The agent talks after ${exactly(talksAfter)} of quiet.`;
  if (!ticks.length)
    return `${start} ${judged ? "None of this caller's pauses sound like this" : "This caller never pauses halfway"}.`;
  const what = judged
    ? `${count(ticks.length, "pause")} halfway ${ticks.length === 1 ? "sounds" : "sound"} like this`
    : `This caller pauses halfway ${times(ticks.length)}`;
  if (!wrong) return `${start} ${what}, and it waits through ${ticks.length === 1 ? "it" : "them all"}.`;
  return `${start} ${what}, and it cuts in on ${wrong === ticks.length ? (wrong === 1 ? "it" : "every one") : wrong}.`;
}

interface OverProps {
  over: Pauses["over"];
  settings: Settings;
  set: (changes: Partial<Settings>) => void;
}

const wants = (sound: { kind: string }) => sound.kind === "interruption";

/** How long the caller must talk over the agent before it stops talking. */
function StopSlider({ over, settings, set }: OverProps) {
  const heard = (sound: Pauses["over"][number]) => sound.ms >= Math.max(1, settings.interrupt_ms);
  const ticks = over.map((sound) => ({
    ms: sound.ms,
    wrong: wants(sound) !== heard(sound),
    title: `${sound.text || "A noise"}: ${heard(sound) ? "the agent goes quiet" : "it talks on"}`,
  }));
  const missed = over.filter((sound) => wants(sound) && !heard(sound)).length;
  const paused = over.filter((sound) => !wants(sound) && heard(sound)).length;
  const others = over.filter((sound) => !wants(sound)).length;
  const parts = [];
  if (missed) parts.push(`It talks over ${count(missed, "real interruption")}.`);
  if (others) {
    const all = count(others, "murmur or noise", "murmurs and noises");
    parts.push(`${paused} of ${all} ${paused === 1 ? "makes" : "make"} it hesitate.`);
  }
  if (!parts.length) parts.push("Every interruption here is long enough to stop it.");
  return (
    <Slider
      label="Stop talking after this much speech" value={settings.interrupt_ms} most={1500}
      ticks={ticks} onChange={(interrupt_ms) => set({ interrupt_ms })}
    >
      {parts.join(" ")}
    </Slider>
  );
}

/** How short a sound has to be for the agent to carry on after it. */
function MurmurSlider({ over, settings, set }: OverProps) {
  const loud = over.filter((sound) => sound.ms >= Math.max(1, settings.interrupt_ms));
  const ticks = loud.map((sound) => {
    const carriesOn = sound.length_ms <= settings.backchannel_ms;
    return {
      ms: sound.length_ms,
      wrong: wants(sound) === carriesOn,
      title: `${sound.text || "A noise"}: ${carriesOn ? "the agent carries on" : "it gives way"}`,
    };
  });
  return (
    <Slider
      label='Longest sound taken for "mm-hm"' value={settings.backchannel_ms} most={1500}
      ticks={ticks} onChange={(backchannel_ms) => set({ backchannel_ms })}
    >
      After a sound no longer than this, the agent carries on where it was. Words like "no" and
      "wait" stop it all the same.
    </Slider>
  );
}
