# Harness

How the harness fits the app, with diagrams: [ARCHITECTURE.md](../ARCHITECTURE.md#3-the-harness).

Used by the running app:

| Module | Job here | Needs |
| --- | --- | --- |
| `events`, `privacy` | Per-shipment timeline, phone numbers masked | M4, M6 |
| `protocols` | The interfaces for reminders and background work | M3 |
| `offload` + `adapters/write_job.py` | Confirms a write whose response was lost or failed | M2 |
| `watch` (with `tasks`, `ledger`) + `adapters/feed.py` | Polls the NDR feed; alerts when the TMS stops answering | M2 |
| `meter` | Cost per rescued shipment | G1 |
| `learning` | Notes per failure reason | M3 |

Not connected to the app yet: `workflow`, `wakeups`, `inbox`, `notices`, `policy`, `durable`, `cache`,
`context`, `tones`. All of them have tests. What each could add:
[future features](../ARCHITECTURE.md#future-features).

## Rules for the layers above

- A pipeline re-runs from the top after every answer. TMS writes go through a check-first guard.
- `ctx.ask` replays the old answer for the same question and options: put the round in the question.
- Only the event log masks phone numbers. Pipeline records and transcripts store raw text. What
  the model sees is masked above the harness, in `src/ndr_agent/middleware/`.
- Every TMS call, including the feed watch, shares one 30-per-minute limiter.
