# Architecture

An NDR is a failed delivery. For each one, this app chats with the customer, agrees on a fix, saves it
in the transport system (TMS), and gives the chat to a person when one is needed. How to run it is in
the [README](README.md).

Three rules shape the design:

1. **The model talks, code decides.** Gemini chooses words and proposes an action. Code checks the
   action, saves it, and confirms it in the TMS.
2. **A save counts only when the TMS shows it.** The TMS can lose the answer to a save that worked, so
   no answer is trusted by itself.
3. **Personal data is hidden before it leaves.** Gemini gets placeholders. The real address is put
   back on my side.

| Diagram | The question it answers |
| --- | --- |
| [1. System context](#1-system-context) | Who and what does the app talk to? |
| [2. Inside the app](#2-inside-the-app) | Which part does what? |
| [3. The harness](#3-the-harness) | What runs the agent's background work? |
| [4. One customer message](#4-one-customer-message) | What happens between a message and its reply? |
| [5. A save that cannot double](#5-a-save-that-cannot-double) | What if the TMS loses an answer or is down? |
| [6. Life of a conversation](#6-life-of-a-conversation) | When does a chat go to a person, and when does it end? |
| [7. Where personal data goes](#7-where-personal-data-goes) | Who can see a phone number or an address? |
| [8. Data model](#8-data-model) | What is stored? |
| [9. Deployment](#9-deployment) | Where does each part run? |

Then: [trade-offs](#trade-offs), [results](#results) and [future features](#future-features).

## 1. System context

```mermaid
flowchart LR
    customer([Customer])
    team([Support team])
    judge([Test program])

    app["<b>NDR rescue agent</b><br/>chats, checks, saves, hands over"]

    tms[("TMS<br/>shipments and failed deliveries")]
    gemini["Gemini<br/>conversation and learning notes"]
    gpu["Masking model<br/>Qwen3-4B on my Modal GPU"]
    smith["LangSmith<br/>traces without chat text"]

    customer <-->|"WhatsApp-style chat"| app
    team <-->|"ops console"| app
    judge <-->|"/api/eval routes"| app
    app <-->|"read, save, read again"| tms
    app <-->|"masked text only"| gemini
    app <-->|"find addresses and names"| gpu
    app -.->|"timing, tokens, error types"| smith
```

The chat is my own web page. There is no real WhatsApp connection.

## 2. Inside the app

One Python process. Arrows point from the caller to what it calls.

```mermaid
flowchart TB
    subgraph edge["Web layer"]
        api["api.py<br/>test routes, health"]
        console["console.py, signin.py<br/>ops console and customer chat"]
    end

    subgraph core["Rescue core"]
        runtime["runtime.py<br/>one Rescue per TMS key"]
        rescue["<b>rescue.py</b><br/>one chat from start to end"]
        changes["<b>changes.py</b><br/>every change to a shipment"]
        later["later.py<br/>saves to try again"]
    end

    subgraph agent["Agent"]
        lead["lead.py<br/>one Deep Agent, built for each turn"]
        mw["middleware/<br/>masking, limits, reply check, cost"]
        tools["tools/tms_tools.py<br/>10 guarded tools"]
    end

    subgraph adapters["Adapters"]
        tmsc["tms.py, write_job.py<br/>TMS client and confirmed saves"]
        waker["waker.py<br/>timers that survive a restart"]
        conv["conversations.py<br/>chats and opt-outs"]
    end

    harness["harness/<br/>events, timeline log, cost, learning"]
    pg[(Postgres)]

    api --> runtime
    console --> runtime
    runtime --> rescue
    rescue --> lead
    lead --> mw
    lead --> tools
    tools --> changes
    rescue -->|"team's changes"| changes
    changes --> tmsc
    changes --> later
    later --> waker
    rescue --> waker
    waker -->|"time is up"| rescue
    rescue --> conv
    core -.->|"events"| harness
    mw -.->|"cost"| harness
    conv --> pg
    waker --> pg
    harness --> pg
```

- **`changes.py` is the only way to change a shipment.** The agent's tools and the team's console both
  go through it, so both get the same checks and the same lock for each shipment.
- **The agent is built again for each turn**, with that brand's tone, languages and allowed tools. A
  brand edit in the console works from the next message.

## 3. The harness

The harness is the layer under the agent that handles work outside a single reply: events, timers,
watching, cost and learning. It knows nothing about NDRs, the TMS or the chat. It asks for what it
needs through small interfaces, and the app plugs its own parts into them. The same harness code
therefore runs in the app and in tests with stand-ins.

**Layers.** The harness never depends on the layers above it.

```mermaid
flowchart TB
    subgraph app["The app: knows failed deliveries, brands and the TMS"]
        rescue["rescue.py, later.py<br/>remind or save later"]
        learn["learning.py<br/>review a finished chat"]
        changes["changes.py<br/>save a change"]
    end

    subgraph plugs["Adapters: my parts that fit the harness interfaces"]
        iwaker["InProcessWaker<br/>timers kept in Postgres"]
        ihelper["LocalHelpers<br/>one background model call"]
        ijob["ConfirmedWrite<br/>a save checked in the TMS"]
    end

    subgraph harness["The harness: knows none of that"]
        waker{{"<b>Waker</b><br/>do this later"}}
        helper{{"<b>HelperRunner</b><br/>do this in the background"}}
        job{{"<b>OutsideJob</b><br/>confirm work done elsewhere"}}
    end

    rescue --> iwaker
    learn --> ihelper
    changes --> ijob
    iwaker -.->|implements| waker
    ihelper -.->|implements| helper
    ijob -.->|implements| job
```

**Events.** Parts do not call each other to record things. They publish an event, and whoever needs it
listens.

```mermaid
flowchart LR
    rescue["rescue.py<br/>changes.py"]
    model["middleware/meter.py<br/>after each model call"]
    watch["harness: watch<br/>the TMS poller"]

    bus{{"harness: events<br/><b>EventBus</b>"}}

    timeline["timeline.py<br/>what happened to a shipment"]
    costs["costs.py<br/>with harness: meter"]
    log["harness: EventLog<br/>phone numbers masked"]
    pg[(Postgres)]

    rescue -->|"action done"| bus
    model -->|"tokens used"| bus
    watch -->|"TMS not answering"| bus
    bus --> timeline
    bus --> costs
    timeline --> log
    costs --> log
    log --> pg
```

**What each part does here**

| Module | Job in this app |
| --- | --- |
| `events` | Carries every action and every model call. The shipment timeline and the cost reports are two subscribers to the same bus, so the rescue code does not know that either exists |
| `privacy` | Masks phone numbers before an event is stored |
| `protocols`, `offload` | The interfaces: `Waker` (do this later), `HelperRunner` (do this in the background), `OutsideJob` (work in another system that must be confirmed) |
| `watch` | Polls the TMS for new failed deliveries, and reports when it stops answering |
| `meter` | Turns tokens into money with the prices in `config/prices.toml` |
| `learning` | Keeps short notes for each failure reason. Notes that mislead lose votes and are dropped |

`watch` also loads `tasks` and `ledger` for its records.

**Learning runs after the reply, so no customer waits for it.** Once a change is saved, a cheaper
model reviews what was done and may add up to two notes. Later chats with the same failure reason get
them in their prompt. The review sees the agent's actions and replies with personal data hidden, and never the
customer's own words.

**In the repository but not used by the app yet:** `workflow`, `inbox`, `notices`, `policy`, `wakeups`,
`durable`, `cache`, `context` and `tones`. They serve an agent with many helpers and long jobs. A
rescue today is one agent and short turns, so it does not need them. What each one could add is under
[future features](#future-features).

## 4. One customer message

```mermaid
sequenceDiagram
    autonumber
    actor C as Customer
    participant R as rescue.py
    participant M as Masking
    participant G as Gemini
    participant T as Tools and changes.py
    participant X as TMS

    Note over C: Asked: "tomorrow morning, shall I book it?"
    C->>R: "haan, kar do"
    Note over R: Lock this chat, save the message,<br/>cancel the old reminder
    alt The message is STOP
        R-->>C: One goodbye, then nothing more
        R->>X: Opt out (no AI call)
    else Any other message
        R->>M: Text and history
        M->>G: Same text with placeholders
        G->>M: Call reschedule(tomorrow, morning)
        M->>T: Same call with real values
        Note over T: Was this slot read back and answered?<br/>Is the day allowed? Is the parcel still open?
        T->>X: Read, save, read again
        X-->>T: The shipment shows it
        T-->>G: DONE
        G->>M: Reply in the customer's language
        Note over M: Real values go back in, a promise of<br/>a refund or discount is replaced
        M-->>C: "Your delivery is booked..."
    end
```

- **Code cannot judge a yes in four languages, so it checks what it can:** the day and slot were read
  back to the customer, and they have written since.
- **One message at a time for each chat.** A second message waits for the first answer. The same
  message sent twice is answered once.
- **One turn may use at most 6 model calls**, and one chat at most 30 customer messages. After that a
  person takes over.
- **If the caller gives up waiting, the turn still finishes**, so a save is never left half done.

**One turn in LangSmith.** Each layer wraps the next, so every model call passes the limits, the
masking and the reply check:

<img src="docs/images/langsmith-trace.png" alt="LangSmith trace of one turn: 4.09 seconds and 0.0047 dollars, with each middleware nested inside the one before" width="480">

## 5. A save that cannot double

The sandbox ignores the `Idempotency-Key` I send, so sending a save again could book twice. The guard
is to read the shipment before every attempt.

```mermaid
sequenceDiagram
    autonumber
    participant A as changes.py
    participant W as ConfirmedWrite
    participant X as TMS
    participant L as later.py

    Note over A: Lock this shipment
    A->>W: Save: tomorrow, morning
    W->>X: Read: is it already there?
    X-->>W: No
    W->>X: Save
    X--xW: Saved, but the answer is lost
    W->>X: Read: is it already there?
    X-->>W: Yes
    W-->>A: DONE after one save, not two

    rect rgba(128, 128, 128, 0.12)
        Note over A,L: If the TMS stays down
        A->>L: Keep the change in Postgres
        Note over L: Try after 1, 2, 5, 10, then every 15 minutes,<br/>for up to 24 hours, also after a restart
        L->>X: Read first, then save if it is not there
        L->>A: Saved: tell the customer
    end
```

- The save reports `DONE` only when the TMS shows the change. Otherwise the agent is told to say that
  it is not confirmed yet, and the team sees the chat under **Needs you**.
- A newer choice replaces a waiting one. A return replaces every other waiting change.
- All requests share one limit of 30 a minute for each TMS key. The feed and reminders leave 10 of
  those free for customers who are waiting for a reply.

## 6. Life of a conversation

```mermaid
stateDiagram-v2
    direction LR
    state "open: the agent answers" as open
    state "human: only the team answers" as human
    state "closed: the agent is silent" as closed

    [*] --> open: first message
    open --> human: needs a person
    human --> open: team hands back
    open --> closed: finished
    human --> closed: finished
    closed --> [*]
```

| Change | When it happens |
| --- | --- |
| Stays `open` | The customer writes, or is silent for 1 hour and gets the one reminder |
| `open` to `human` | Silent for 1 more hour. Asks for a person. Abusive again after an offer of a person. Over 30 messages. The agent cannot help. The team takes over |
| `human` to `open` | The team hands the chat back. The agent then answers any message still waiting |
| To `closed` | The customer opts out. The team closes it. The parcel turns out to be delivered or going back when the reminder is due. The same parcel fails again and gets a new chat |

A booked delivery stays `open` and gets no reminder, so the customer can still change their mind.

## 7. Where personal data goes

```mermaid
flowchart TB
    raw["Customer's text"]

    subgraph ours["My server: real data"]
        rules["Rules in code<br/>phone numbers"]
        small["Small models<br/>if the GPU is asleep or down"]
        swap["Swap for placeholders<br/>ADDRESS_1, PINCODE_1, NAME_1"]
        back["Put real values back"]
        db[("Postgres<br/>chat text, hashed phone")]
    end

    subgraph rented["Rented GPU: my model, real text"]
        qwen["Qwen3-4B on Modal<br/>addresses and names"]
    end

    subgraph third["Another company's AI: masked text only"]
        gem["Gemini"]
    end

    tms[("TMS")]

    raw --> db
    raw --> rules
    raw --> qwen
    raw -.-> small
    rules --> swap
    qwen --> swap
    small -.-> swap
    swap ==>|"placeholders"| gem
    gem ==>|"placeholders"| back
    back --> tms
```

LangSmith is not in the picture because the app sends it no text at all: only timing, token counts and
error types. The 300 sample conversations are the exception: they were uploaded there on purpose, as
the test set.

| Data | Gemini | LangSmith | Timeline | My database |
| --- | --- | --- | --- | --- |
| Phone number | Masked | Never sent | Masked | Only a keyed hash, except if the customer types it in a message |
| Address, landmark, pincode, name | Placeholder | Never sent | Not written | In the chat text, so that the team can read it |
| City | Visible, the TMS needs it | Never sent | Not written | Yes |

- If the masking model copies an address wrongly, the whole message is hidden instead.
- Masking uses models, so it can miss an unusual address. Phone numbers use rules and do not depend on
  a model.
- The keyed hash is what lets one STOP cover every parcel of the same customer.

## 8. Data model

The TMS owns shipments. My app owns chats, and it stores the shipment number (AWB), not a copy of the
shipment.

```mermaid
erDiagram
    SHIPMENT ||--o{ CONVERSATION : "has, one active"
    SHIPMENT ||--o{ TIMELINE_EVENT : "records"
    CONVERSATION ||--o{ MESSAGE : "contains"
    CONVERSATION ||--o{ USAGE_EVENT : "costs"
    CONVERSATION ||--o| TIMER : "waits for"
    CONVERSATION ||--o| UNSAVED : "still to save"
    CONVERSATION ||--o{ CHECKPOINT : "agent history"
    CUSTOMER ||--o{ CONVERSATION : "talks in"
    CUSTOMER ||--o| OPT_OUT : "said STOP"
    BRAND ||--o{ CONVERSATION : "sets the rules"

    SHIPMENT {
        string awb PK "in the TMS, not stored here"
    }
    CUSTOMER {
        string phone_hash PK "keyed hash, no number"
    }
    CONVERSATION {
        string id PK
        string awb
        string brand
        string reason_code
        string customer "phone hash"
        string language
        string status "open, human, closed"
        string team_did "what the team changed"
        datetime replaced_at
    }
    MESSAGE {
        int seq PK
        string sender "agent, customer, ops"
        string text
        datetime at
    }
    TIMELINE_EVENT {
        string id PK
        string label "tms.reattempt, reminder_sent"
        string text "result code, no chat text"
        float at
    }
    USAGE_EVENT {
        string id PK
        json usage "model and tokens"
        float at
    }
    TIMER {
        string id PK
        datetime at
        string message "remind, hand over, save"
    }
    UNSAVED {
        string conversation_id PK
        json plans "action and values"
        datetime since
        int tries
    }
    OPT_OUT {
        string phone_hash PK
    }
    BRAND {
        string name PK
        json rules "tone, actions, languages"
    }
    LEARNING_NOTE {
        string id PK
        string skill "failure reason"
        string text
        int helpful
        int harmful
    }
    CHECKPOINT {
        string thread_id PK "conversation id"
    }
```

**In Postgres** these are not separate tables. Everything except the agent's history is a JSON item in
one LangGraph `store` table, found by a prefix and a key. For example, messages are under
`ndr.messages.<conversation id>` and the timeline is under `harness.events.awb:<AWB>`. The agent's
history (messages, tool calls and results) is in LangGraph's `checkpoint` tables.

**What stops duplicates**

| Item | Rule |
| --- | --- |
| Conversation | One active chat for each shipment. The same failed delivery started twice gives the same chat |
| Customer message | An optional `Idempotency-Key` header: the same key gets the same answer back |
| Timer | Marked as sent in the store, so a restart does not send it again |
| Failed delivery from the feed | Remembered by its NDR id, so each one is started once |

## 9. Deployment

```mermaid
flowchart LR
    browser([Browser or<br/>test program])

    subgraph host["Hosting company"]
        proxy["Web server<br/>HTTPS certificate"]
        subgraph vps["My server: Docker Compose, 2 CPUs, 6 GB"]
            app["<b>app</b><br/>FastAPI, both web pages,<br/>small masking models"]
            db[("<b>db</b><br/>Postgres 17")]
        end
    end

    subgraph outside["Outside, all over HTTPS"]
        modal["Modal L4 GPU, Qwen3-4B<br/>stops after 5 idle minutes"]
        gemini["Gemini API"]
        tms["TMS sandbox<br/>30 requests a minute"]
    end

    browser --> proxy
    proxy --> app
    app --> db
    app --> outside
```

| If this fails | What happens |
| --- | --- |
| Modal GPU is asleep | It is woken when a chat opens. A message that comes too soon waits up to 8 seconds, then the small models mask it |
| Modal GPU is down | The small models on my server mask instead |
| Gemini | Tried again, then the customer gets a fixed message and a person takes over |
| TMS | Changes are kept and tried for up to 24 hours |
| The app restarts | Chats, reminders and waiting saves are in Postgres and continue. Replies being written are finished first |

Setup steps are in [docs/deploy.md](docs/deploy.md).

## Trade-offs

| I chose | Instead of | Why | What it costs me |
| --- | --- | --- | --- |
| One agent for the whole chat | A router and several specialist agents | Fewer model calls: usual reply 3.4 s, about ₹1 for each delivery fixed | All instructions share one prompt |
| Code decides what may be saved | Letting the model call the TMS freely | A wrong date, a slot that was never read back or a finished parcel is refused every time | Each new action needs code |
| Read before every save | Trusting the `Idempotency-Key` | The sandbox ignores the key and can lose answers | More reads under a limit of 30 a minute |
| One process with locks in memory | Many processes with shared locks | Simple, and enough for the 30-a-minute limit | Cannot run two copies. Growing needs locks in Postgres |
| Postgres for chats, timers and history | Redis and a job queue beside it | One thing to run and back up | Timers run inside the app, so none fire while it is down |
| JSON items in one table | A table for each entity | LangGraph brings it, and fields can change without migrations | Reports are computed in the app, not with SQL |
| My own masking model on a GPU | Sending addresses to Gemini, or rules only | The brief forbids it, and rules cannot recognise Indian addresses | A second model to run, and a wake-up wait |
| GPU that sleeps when idle | GPU always on | Costs only while used | The first message after a quiet time can be slower |
| Fixed text for greetings, reminders and STOP | Letting the model write them | No cost, no delay, always the same | Each language is written by hand |
| Notes that vote themselves in or out | A person approving each note | Improves without extra work for the team | A weak note can be used until it loses its votes |

## Results

All 300 sample conversations were played on 26 December 2026 through the same `/api/eval` routes the
judges use, on a copy of the live server. The TMS was a stand-in that failed 80 requests and lost the
answers to 46 saves on purpose.

| Measure | Result |
| --- | --- |
| Right action saved | **297 of 300** (99%) |
| Saved twice | **0** |
| Reply time | 3.4 s usual, 5.6 s for 95% of replies, 8.1 s slowest |
| English, Hinglish, Hindi, Tamil | 93/94, 87/88, 68/69, 49/49 |
| Cost for each delivery fixed | about ₹1 |

**The same run in LangSmith** (experiment `judge-routes-13e600db`):

![LangSmith scores for 300 runs: action correct 1.00, details correct 0.98, no double save 1.00, no promise 1.00](docs/images/langsmith-results.png)

- `action_correct` is 299 of 300, which LangSmith rounds to 1.00.
- `details_correct` is 0.98 because only the 152 samples that name a slot or an address have details to
  score, and 149 of those are right.
- `no_double_write` and `no_promise` are 300 of 300.

These are the same three misses as in the table above: one wrong action, and two with a wrong detail.

![LangSmith token and cost totals for the run: 1,915,821 tokens and 1.71 dollars](docs/images/langsmith-cost.png)

LangSmith puts Gemini at $1.71 for the 300 chats, about ₹159. With 182 deliveries fixed, that is about
₹0.87 each before the masking GPU.

The three misses: two landmarks were saved inside the address line. That is fixed, and both samples
passed 10 of 10 when played again. In the third, the agent asked for the slot again after the
customer's yes. It was right both times it was played again, and the cause is not known.

## Future features

The harness already has the building blocks for these, but **none of them works in the app today**.
All nine parts have tests of their own. Each still has to be connected to the app and tested there.

| Feature | What it would do | Harness part |
| --- | --- | --- |
| Help for hard cases | Run a fixed plan for a parcel that failed many times: check the address, the past attempts and the courier's remark at the same time, then ask the team one question. After a restart it goes on from the last finished step | `workflow` |
| A supervisor agent for the ops team | Watch all the chats and tell the team only what needs a person. Urgent news goes out at once, and the rest waits for the next update | `inbox`, `policy`, `notices` |
| Check back later | The supervisor sets its own reminder, such as "look at this parcel again at 5 pm", and picks the case up with its own note | `wakeups` |
| Long jobs that survive a restart | A long background job, such as a review of a week of chats, goes on from its last saved step after a deploy | `durable` |
| Choose a brand's tone by example | Write several versions of a brand's messages side by side. The brand's team picks one, and the old one is kept as a backup | `tones` |
| Lower cost with a Claude model | Reuse the unchanged part of the prompt between calls. These two parts are written for Claude, and the app uses Gemini today | `cache`, `context` |

**What I would build first:** the supervisor agent. The team's time goes to the chats that need a
person, and this would bring those to them sooner. `tones` comes next, because the console already has
a page for each brand's tone.
