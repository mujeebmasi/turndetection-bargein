import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The built page goes into the Python package, which serves it. The demo is a copy of it in a
// folder of some website, so it looks for its files next to itself.
export default defineConfig({
  base: "./",
  plugins: [react()],
  build: { outDir: "../src/turndetection_bargein/dashboard/page", emptyOutDir: true, assetsInlineLimit: 0 },
  server: { proxy: { "/api": { target: "http://127.0.0.1:8080", ws: true } } },
});
