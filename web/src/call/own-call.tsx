// The buttons that only your own calls have: rename, swap the two sides, remove.
import { useState } from "react";
import { api, messageOf, type Call } from "../api";

export function OwnCall({ call, onChanged, onSwapped }: { call: Call; onChanged: () => void; onSwapped: () => void }) {
  const [naming, setNaming] = useState(false);
  const [working, setWorking] = useState("");
  const [problem, setProblem] = useState("");
  const run = async (what: string, work: () => Promise<unknown>, done: () => void) => {
    setWorking(what);
    setProblem("");
    try {
      await work();
      done();
      onChanged();
    } catch (error) {
      setProblem(messageOf(error));
    }
    setWorking("");
  };
  const rename = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const name = String(new FormData(event.currentTarget).get("name")).trim();
    setNaming(false);
    if (name && name !== call.name) void run("Renaming…", () => api.change(call.id, { name }), onSwapped);
  };
  const remove = () => {
    if (window.confirm(`Remove "${call.name}" and its audio from this app?`))
      void run("Removing…", () => api.remove(call.id), () => (window.location.hash = "#/calls"));
  };
  return (
    <div className="own">
      {naming ? (
        <form onSubmit={rename}>
          <input name="name" defaultValue={call.name} aria-label="Name" maxLength={80} autoFocus />
          <button>Save name</button>
        </form>
      ) : (
        <button className="text-button" onClick={() => setNaming(true)}>Rename</button>
      )}
      {call.source === "recording" && (
        <button
          className="text-button"
          onClick={() => run("Swapping…", () => api.change(call.id, { swap: true }), onSwapped)}
        >
          Swap caller and agent
        </button>
      )}
      <button className="text-button" onClick={remove}>Remove</button>
      {working && <span className="quiet">{working}</span>}
      {problem && <span className="problem" role="alert">{problem}</span>}
    </div>
  );
}
