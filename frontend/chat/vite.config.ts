import { defineConfig } from "vite";

// The API serves the built page under /app/chat/. In `npm run dev`, /api goes to it.
export default defineConfig({
  base: "/app/chat/",
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
});
