// A slider that shows what it's deciding about: every pause in the call is a tick on it, so
// you can see which ones the agent would sit through and which ones it would talk over.
import { useId } from "react";
import { seconds } from "./words";

export interface Tick {
  ms: number;
  wrong: boolean; // at the slider's present value, this one goes badly
  title: string;
}

interface Props {
  label: string;
  value: number;
  most: number;
  least?: number;
  step?: number;
  ticks?: Tick[];
  filled?: number; // how far the colour goes, if not just to the value
  children?: React.ReactNode;
  onChange: (value: number) => void;
}

export function Slider({
  label, value, most, least = 0, step = 50, ticks = [], filled = value, children, onChange,
}: Props) {
  const id = useId();
  const place = (ms: number) => `${Math.min(100, (ms / most) * 100)}%`;
  // Longer waits are set in wider letters: Anek goes from 75 to 125.
  const stretch = 78 + 44 * Math.min(1, value / most);
  const marks = Array.from({ length: Math.floor(most / 500) + 1 }, (_, i) => i * 500);
  return (
    <div className="slider">
      <div className="slider-head">
        <label htmlFor={id}>{label}</label>
        <output htmlFor={id} style={{ fontStretch: `${stretch}%` }}>
          {value} ms
        </output>
      </div>
      <div className="slider-track">
        <div className="slider-inner">
          <div className="slider-groove" />
          <div className="slider-fill" style={{ width: place(filled) }} />
          {ticks.map((tick, index) => (
            <i
              key={index}
              className={`tick${tick.wrong ? " wrong" : ""}${tick.ms <= filled ? " covered" : ""}`}
              style={{ left: place(tick.ms) }}
              title={tick.title}
            />
          ))}
        </div>
        <input
          id={id}
          type="range"
          min={0}
          max={most}
          step={step}
          value={value}
          onChange={(event) => onChange(Math.max(least, Number(event.target.value)))}
        />
        <div className="slider-inner slider-scale" aria-hidden="true">
          {marks.map((ms) => (
            <span key={ms} style={{ left: place(ms) }}>
              {ms === 0 ? "0" : seconds(ms)}
            </span>
          ))}
        </div>
      </div>
      {children && <p className="slider-note">{children}</p>}
    </div>
  );
}
