// A button that copies some text, and says so for a moment.
import { useState } from "react";

export function CopyButton({ text, className }: { text: string; className: string }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    await navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };
  return <button className={className} onClick={copy}>{copied ? "Copied" : "Copy"}</button>;
}
