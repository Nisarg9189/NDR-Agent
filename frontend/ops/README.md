# Ops console

The team's inbox of every failed delivery, with takeover and metrics. The team signs in with
`NDR_OPS_EMAIL` and `NDR_OPS_PASSWORD`.

A guide explains each button the first time a browser signs in, and again from the Guide button. Its
steps are in `src/tour.ts`: change them when a button changes.

```bash
npm install
npm run build   # the API serves it at http://127.0.0.1:8000/app/ops/
npm run dev     # while editing; /api goes to the API on port 8000
```
