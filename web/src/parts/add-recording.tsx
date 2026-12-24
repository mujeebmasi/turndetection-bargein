// Adding the recording of a real call.
import { useRef, useState } from "react";
import { api, messageOf } from "../api";

export function AddRecording({ onAdded }: { onAdded: (id: string) => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const form = useRef<HTMLFormElement>(null);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const [file, setFile] = useState("");

  const add = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const content = new FormData(event.currentTarget);
    const details = content.get("details");
    if (details instanceof File && !details.name) content.delete("details");
    content.set("words", content.has("words") ? "true" : "false");
    setBusy(true);
    setProblem("");
    try {
      const { id } = await api.add(content);
      dialog.current?.close();
      form.current?.reset();
      setFile("");
      onAdded(id);
    } catch (error) {
      setProblem(messageOf(error));
    }
    setBusy(false);
  };

  return (
    <>
      <button className="add" onClick={() => dialog.current?.showModal()}>Add a recording</button>
      <dialog ref={dialog} aria-labelledby="add-title">
        <form ref={form} onSubmit={add}>
          <h2 id="add-title">Add a recording</h2>
          <p>
            It needs the caller and the agent on separate channels: the stereo recording from Vapi,
            the multi-channel one from Retell, or a dual-channel one from Twilio. It stays on this
            computer.
          </p>
          <label className="file">
            <input
              type="file" name="file" required accept="audio/*,.wav,.mp3,.flac,.ogg"
              onChange={(event) => setFile(event.target.files?.[0]?.name ?? "")}
            />
            <span>{file || "Choose a file, or drop it here"}</span>
          </label>
          <label>
            How long did that agent wait before answering?
            <span className="with-unit">
              <input type="number" name="their_wait_ms" defaultValue={500} min={0} max={10000} step={50} /> ms
            </span>
            <small>Its "endpointing" or "start speaking" setting. If you don't know, leave it.</small>
          </label>
          <label className="check">
            <input type="checkbox" name="words" />
            <span>
              Write down what's said
              <small>English only, on this computer, and not always right.</small>
            </span>
          </label>
          <details>
            <summary>It was a Vapi call</summary>
            <label>
              The call's JSON
              <input type="file" name="details" accept=".json,application/json" />
              <small>Has how long the model and the voice took. Without it, that's estimated.</small>
            </label>
          </details>
          {problem && <p className="problem" role="alert">{problem}</p>}
          <div className="buttons">
            <button className="primary" disabled={busy}>{busy ? "Listening to it…" : "Add recording"}</button>
            <button type="button" onClick={() => dialog.current?.close()}>Cancel</button>
          </div>
        </form>
      </dialog>
    </>
  );
}
