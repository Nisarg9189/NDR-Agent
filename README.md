# Persistent NDR rescue agent and its harness

When a courier cannot deliver a parcel, this agent messages the customer on a WhatsApp-style chat, in
English, Hindi, Hinglish or Tamil. It fixes the problem (a new delivery slot, a corrected address, a
landmark, online payment or a return), saves it in the transport system (TMS), and hands the chat to
a person when one is needed.

**Live:** [ops console](https://noilg.aiccloud.online/app/ops/) ·
[health check](https://noilg.aiccloud.online/health)

**Demo video** (2 min 47 s), recorded on a local copy of the app with invented parcels:

https://github.com/user-attachments/assets/194450d0-4dd7-4f61-b24e-d57baa6957e2

## Setup

Needs [uv](https://docs.astral.sh/uv/), Docker, Node.js 22 or later, a Gemini API key and a TMS
sandbox key (`POST /v1/sandbox/tenants` on the [sandbox](https://d2fx6o52qv8n2b.cloudfront.net)).

```bash
git clone https://github.com/Nisarg9189/NDR-Agent.git && cd NDR-Agent
uv sync
cp .env.example .env
docker compose up -d --wait
(cd frontend/ops && npm ci && npm run build)
(cd frontend/chat && npm ci && npm run build)
```

Fill in the first settings below, then start the app:

```bash
uv run --env-file .env uvicorn ndr_agent.api:create_app --factory --port 8000
```

Open <http://127.0.0.1:8000/app/ops/>. To put it online, see [docs/deploy.md](docs/deploy.md).

Run the tests, which need no key and no network:

```bash
uv run pytest -q
```

Play the sample conversations against a stand-in TMS, 20 of them or `--all`. This needs the Gemini
key, and a LangSmith key (`LANGSMITH_API_KEY`) with `sample_conversations.jsonl` uploaded as a dataset
named `sample_conversations`. It talks to the agent directly; the result under
[Feature status](#feature-status) came from the test routes below, on a copy of the live server.

```bash
uv run --env-file .env python -m evals.run --limit 20
```

## .env.example

[`.env.example`](.env.example) lists every setting with a comment. To start, set these:

| Setting | What it is |
| --- | --- |
| `GOOGLE_API_KEY` | The Gemini key |
| `NDR_TMS_KEY` | The TMS sandbox key the console works with |
| `NDR_PHONE_SECRET` | Any long random text (`openssl rand -hex 32`). Keep it: it is how a STOP is remembered |
| `NDR_OPS_EMAIL`, `NDR_OPS_PASSWORD` | The console's login, at least 10 characters. Without both, the console is off |
| `NDR_EVAL_HOOKS=1` | Turns on the brief's two `/api/eval` test routes |
| `NDR_PII_MODEL`, `NDR_ADDRESS_MODEL`, `NDR_NEWMEAN_MODEL` | Folders of the local models that hide addresses from Gemini. **Without the first, addresses are not hidden**; phone numbers always are. Needs `uv sync --extra pii` |
| `NDR_LLM_URL` | Optional: the more accurate masking model, on this machine or a GPU |

## Test logins

| Where | Email | Password |
| --- | --- | --- |
| [Ops console](https://noilg.aiccloud.online/app/ops/) | `nisarg@test.com` | `Nisarg1212@` |

The customer chat and the `/api/eval` routes need no login. Everything here is sandbox data.

**Test routes**, at `https://noilg.aiccloud.online`:

| Route | Send | Get back |
| --- | --- | --- |
| `POST /api/eval/conversations` | `{"awb": "...", "tms_api_key": "..."}` | `{"conversation_id": "...", "messages": [{"text": "..."}]}` |
| `POST /api/eval/conversations/{id}/messages` | `{"text": "..."}` | `{"messages": [{"text": "..."}]}`, once the agent has finished, including the save in the TMS |

**All other routes**

No login:

| Route | Send | Get back |
| --- | --- | --- |
| `GET /health` | – | `{"ok": true}` |
| `GET /api/metrics/cost` | – | Totals of `conversations`, `calls`, tokens, `usd`, `inr`, `gpu_inr` |
| `GET /api/chat/{id}` | – | The customer's view: `awb`, `brand`, `reason_code`, `status`, `state`, `messages` |
| `POST /api/chat/{id}/messages` | `{"text": "..."}` | The customer's view, with the agent's answer |
| `POST /api/chat/{id}/open` | – | Nothing (204). Wakes the masking model |
| `POST /api/ops/sign-in` | `{"email": "...", "password": "..."}` | `{"token": "..."}` |

Team only, with the header `Authorization: Bearer <token>`. "The chat" is
`{"conversation", "messages", "actions"}`:

| Route | Send | Get back |
| --- | --- | --- |
| `POST /api/ops/sign-out` | – | Nothing (204) |
| `GET /api/ops/conversations` | – | `metrics`, `demo`, `conversations`, `tms_online`, `tms_checked_at` |
| `GET /api/ops/conversations/{id}` | – | The chat |
| `GET /api/ops/conversations/{id}/shipment` | – | `status`, `payment_mode`, `city`, `next_attempt`, `message_limit` |
| `POST /api/ops/conversations/{id}/takeover` | – | The chat, now with a person |
| `POST /api/ops/conversations/{id}/messages` | `{"text": "..."}` | The chat, with the person's message |
| `POST /api/ops/conversations/{id}/change` | `{"action": "..."}`: `reschedule` with `date`, `slot`; `address` with `line1`, `city`, `pincode`, `landmark` (optional); `landmark` with `landmark`; `prepaid`; `return` | The chat, once the TMS has saved it |
| `POST /api/ops/conversations/{id}/hand-back` | – | The chat, back with the agent |
| `POST /api/ops/conversations/{id}/close` | – | The chat, closed |
| `POST /api/ops/demo` | – | A new chat for the next failed delivery |
| `POST /api/ops/live-demo/{action}` | `action` in the path: `poll`, `play`, `stop` or `reset` | How far the live demo is |
| `POST /api/ops/open` | – | Nothing (204). Wakes the masking model |
| `GET /api/ops/brands` | – | A list of `name`, `tone`, `actions`, `languages`, `saved_at` |
| `PUT /api/ops/brands/{name}` | `{"tone": "...", "actions": ["..."], "languages": ["..."]}` | The brand as saved |
| `DELETE /api/ops/brands/{name}` | – | The brand, back to its settings in `config/brands.toml` |
| `GET /api/shipments/{awb}/timeline` | – | A list of `at`, `action`, `detail` |

**Try it in two minutes**

1. Sign in. A short guide explains each button (press **Guide** to see it again).
2. Press **New chat**, then **Customer view**, and answer as the customer, for example
   `kal subah bhej do` or `the address is wrong`.
3. Back in the console, see the chat, the shipment as the TMS has it, every action in order, and
   the cost.
4. Press **Take over** to answer as the team, change the delivery, and hand the chat back.

## Feature status

| | Feature | Status | Where |
| --- | --- | --- | --- |
| M1 | Discovery note | Completed | [`docs/discovery.md`](docs/discovery.md) |
| M2 | TMS client: retries with growing waits, one shared limit of 30 requests a minute, all pages, saves that cannot double | Completed | [`adapters/tms.py`](src/ndr_agent/adapters/tms.py), [`adapters/write_job.py`](src/ndr_agent/adapters/write_job.py) |
| M3 | Conversation in four languages, one reminder, then a person | Completed | [`rescue.py`](src/ndr_agent/rescue.py), [`lead.py`](src/ndr_agent/lead.py), [`instructions.md`](src/ndr_agent/instructions.md) |
| M4 | Saves in the TMS, and a timeline for each shipment. If the TMS is down, tries again for up to 24 hours | Completed | [`changes.py`](src/ndr_agent/changes.py), [`later.py`](src/ndr_agent/later.py), [`timeline.py`](src/ndr_agent/timeline.py) |
| M5 | Ops console: every chat, take over, change, hand back, results, cost | Completed | [`console.py`](src/ndr_agent/console.py), [`frontend/ops`](frontend/ops) |
| M6 | STOP, and no refund or discount promises | Completed | [`stop.py`](src/ndr_agent/stop.py), [`middleware/reply_check.py`](src/ndr_agent/middleware/reply_check.py) |
| M6 | Personal data hidden from Gemini and in the timeline. LangSmith gets no chat text at all | Completed | [`middleware/address.py`](src/ndr_agent/middleware/address.py), [`middleware/pii.py`](src/ndr_agent/middleware/pii.py), [`tracing.py`](src/ndr_agent/tracing.py) |
| G1 | Evaluation on the 300 samples: **297 right**, nothing saved twice, about ₹1 per delivery fixed | Completed | [`evals/run.py`](evals/run.py), [`costs.py`](src/ndr_agent/costs.py) |
| G2 | Tone, allowed actions and languages for each brand, editable in the console | Completed | [`config/brands.toml`](config/brands.toml), [`brands.py`](src/ndr_agent/brands.py) |

New failed deliveries can start chats by themselves (`NDR_FEED=1`). This is off on the live app, so
that about 2,000 sandbox deliveries are not messaged at once: use **New chat** or the live demo.

## AI usage log

**In the product**

| Model | Job |
| --- | --- |
| Gemini 3.6 Flash | Talks to the customer and picks the action |
| Gemini 3.5 Flash-Lite | Writes short notes from finished chats for later ones |
| Qwen3-4B on a Modal GPU | Hides addresses and names before Gemini sees them |
| Three small ONNX models on my server | The same job when the GPU is asleep or down |


| Part | What the AI did | What I decided or caught |
| --- | --- | --- |
| Architecture | Compared the options and wrote the rescue flow, the masking and the TMS layer | One agent for the whole chat, saves checked in code, and Postgres |
| TMS client | Probed the sandbox; wrote the client and its tests | Asked for live customers to go before background work under the request limit |
| Conversation | Wrote the tools, the instructions and the checks | Found by chatting: no reason given for the failed delivery, replies in the wrong language, a slot offered that was already over |
| Hand-over | Wrote the take-over, change and hand-back flow | An upset customer is offered a person first; the team can change a delivery and give the chat back |
| Masking | Tested more than ten models on my own messages | Which one to keep, and what to do when the GPU is asleep |
| Ops console and chat | Built both from designs | Chose the designs; asked for the live demo, brand settings and email login |
| Testing | Wrote 583 automated tests; ran the 300 samples | Asked for a run through the same routes the judges use |

**Where the AI was wrong, and how it was caught**

- It offered a delivery slot that was already over for the day. Caught in a manual chat.
- A longer date note was itself masked as an address and leaked into replies. Caught by replaying
  chats before release.
- Waiting for background work could freeze the whole app. Caught by a test run that never ended.
- It first blamed a failed save on a short hiccup; the log showed that every save was failing. This
  led to the automatic retry.
