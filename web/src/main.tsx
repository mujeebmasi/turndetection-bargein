import "@fontsource-variable/anek-latin/standard.css";
import { createRoot } from "react-dom/client";
import { App } from "./app";
import "./styles/index.css";

createRoot(document.getElementById("page")!).render(<App />);
