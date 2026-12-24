import { useEffect, useRef, useState } from "react";

/** The width there is for something, however the window is resized. */
export function useWidth<T extends HTMLElement>(first: number) {
  const element = useRef<T>(null);
  const [width, setWidth] = useState(() => Math.min(first, document.documentElement.clientWidth - 40));
  useEffect(() => {
    const watch = new ResizeObserver(([entry]) => entry && setWidth(entry.contentRect.width));
    if (element.current) watch.observe(element.current);
    return () => watch.disconnect();
  }, []);
  return [element, width] as const;
}
