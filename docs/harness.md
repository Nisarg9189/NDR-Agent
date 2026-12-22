# Harness

| Module | Job here | Needs |
| --- | --- | --- |
| `workflow` | The conversation for each failure reason; waits for the customer | M3, M4 |
| `wakeups`, `ledger` | The one reminder; what survives a restart | M3 |
| `events`, `privacy` | Per-shipment timeline, phone numbers masked | M4, M6 |
| `tasks`, `inbox`, `notices`, `policy`, `protocols` | Background runs and desk alerts | M3, M5 |
| `watch` + `adapters/feed.py` | Polls the NDR feed; alerts when the TMS stops answering | M2 |
| `offload` + `adapters/write_job.py` | Confirms a write whose response was lost or failed | M2 |
| `meter`, `cache`, `context` | Cost per rescued shipment | G1 |
| `durable`, `learning` | Resume helpers; notes per brand | M3, G2 |
| `tones` | Message tone options per brand (not wired; needs a sandbox) | G2 |

## Rules for the layers above

- A pipeline re-runs from the top after every answer. TMS writes go through a check-first guard.
- `ctx.ask` replays the old answer for the same question and options: put the round in the question.
- Only the event log masks phone numbers. Pipeline records and transcripts store raw text, and
  addresses are not masked anywhere.
- Every TMS call, including the feed watch, shares one 30-per-minute limiter.
