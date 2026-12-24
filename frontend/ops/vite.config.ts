import { defineConfig } from "vite";

// The API serves the built page under /app/ops/. In `npm run dev`, /api and the chat go to it.
export default defineConfig({
  base: "/app/ops/",
  server: { proxy: { "/api": "http://127.0.0.1:8000", "/app/chat": "http://127.0.0.1:8000" } },
});
