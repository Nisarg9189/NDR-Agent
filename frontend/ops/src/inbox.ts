import { ApiError, ops, type Detail, type Inbox, type Line, type Row, type Shipment } from "./api";
import { change, sparkline, started, type Figure } from "./charts";
import { brandsPage } from "./brands";
import { changeBar } from "./changes";
import { demoBar } from "./demo";
import { ago, button, chip, composer, costs, el, every, language, paged, reason } from "./dom";
import { icon, type Icon } from "./icons";
import { logo, signInPage } from "./signin";
import { reports, shipments } from "./tables";
import { tour } from "./tour";

const TOKEN = "ndr.ops.token";
/** Set once this browser has seen the guide, which then opens only from its button. */
const GUIDED = "ndr.ops.guided";
const FILTERS = [
  ["all", "All"],
  ["open", "Open"],
  ["needs", "Needs you"],
  ["demo", "Demo"],
] as const;
type Filter = (typeof FILTERS)[number][0];
const PAGE = 100;

const VIEWS = {
  queue: ["Queue", "chats", "AI chats with customers after a failed delivery. Monitor, take over, and resolve."],
  shipments: ["All Shipments", "box", "Every failed delivery the agent has handled."],
  reports: ["Reports", "bars", "Results, costs and performance of AI NDR conversations"],
  brands: ["Brands", "tag", "How the agent speaks for each brand, and what it may do."],
} as const satisfies Record<string, readonly [string, Icon, string]>;
type View = keyof typeof VIEWS;

const HANDOFFS: Record<string, string> = {
  "asked for in the chat": "Asked for a person",
  "the customer was upset": "Customer was upset",
  "the agent could not help": "Agent could not help",
  "no reply": "No reply",
  "message limit": "Message limit",
  "taken over in the console": "Taken over",
  "shipment status unreadable": "Status unreadable",
  "change not confirmed": "Check the change in TMS",
  "saving again": "TMS cannot save yet, trying again",
  "the agent could not finish": "Agent could not finish",
};

const ACTIONS: Record<string, string> = {
  customer_contacted: "Customer contacted",
  reminder_sent: "Reminder sent",
  handed_to_ops: "Handed to team",
  handed_to_agent: "Given back to agent",
  customer_upset: "Upset, offered a person",
  opted_out: "Customer opted out",
  closed: "Chat closed",
  save_later: "Trying again until the TMS saves it",
  save_dropped: "Unsaved change no longer wanted",
  save_stopped: "Stopped trying to save",
  ndr_received: "Delivery failed",
  "tms.reattempt": "New delivery",
  "tms.address": "Address",
  "tms.payment-mode": "Online payment",
  "tms.rto": "Return",
  "tms.optout": "Opt-out",
  "tms.opt-out": "Opt-out",
};

type Kind = "good" | "bad" | "team";
/** `DONE: …` is a change the TMS confirmed; anything else after a TMS action did not happen. */
function describe({ action, detail }: Detail["actions"][number]): { label: string; kind: Kind } {
  const label = ACTIONS[action] ?? action.replace(/_/g, " ");
  if (action === "handed_to_ops") {
    return { label: `${label} — ${HANDOFFS[detail] ?? (detail || "No reason given")}`, kind: "team" };
  }
  if (action === "handed_to_agent") return { label, kind: "team" };
  if (action === "save_stopped") return { label: detail ? `${label}: ${detail}` : label, kind: "bad" };
  if (action === "needs_check") return { label: "Change to check in TMS", kind: "bad" };
  if (!action.startsWith("tms.")) return { label, kind: "good" };
  const done = detail.startsWith("DONE") || detail === "done";
  const by = detail.startsWith("DONE by our team") ? " by Support" : "";
  return { label: `${label} ${done ? "saved" : "not saved"} in TMS${by}`, kind: done ? "good" : "bad" };
}

const clock = (at: number) => new Date(at).toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit" });
const day = (at: number) => new Date(at).toLocaleDateString("en-GB", { day: "numeric", month: "short" });

const SENDERS: Record<Line["sender"], string> = { agent: "Agent", customer: "Customer", ops: "Support (You)" };

/** Messages and actions together, in the order they happened. */
function history({ conversation, messages, actions }: Detail): HTMLElement[] {
  const said = messages.map((m) => {
    const at = Date.parse(m.at);
    const who = el("div", "who", el("b", "", m.sender === "customer" && conversation.scripted ? "Customer (scripted)" : SENDERS[m.sender]), el("span", "", clock(at)));
    return { at, node: el("div", `bubble ${m.sender}`, who, m.text) };
  });
  // The timeline lists everything; the chat marks only what changed the shipment or who answers.
  const done = actions
    .filter((a) => a.action.startsWith("tms.") || ["handed_to_ops", "handed_to_agent", "needs_check"].includes(a.action))
    .map((a) => {
      const { label, kind } = describe(a);
      const mark = kind === "team" ? icon("person") : el("i", "mark", icon(kind === "good" ? "tick" : "close"));
      return { at: a.at * 1000, node: el("div", `event ${kind}`, mark, el("b", "", label), el("span", "", clock(a.at * 1000))) };
    });
  return [...said, ...done].sort((a, b) => a.at - b.at).map((entry) => entry.node);
}

export function inbox(root: HTMLElement): () => void {
  const token = sessionStorage.getItem(TOKEN);
  if (token) return board(root, token);
  return signInPage(root, (given) => {
    sessionStorage.setItem(TOKEN, given);
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  });
}

function board(root: HTMLElement, token: string): () => void {
  const api = ops(token);
  api.opened();
  let data: Inbox | null = null;
  let detail: Detail | null = null;
  let shipment: { key: string; found: Shipment | null } = { key: "", found: null };
  let selected = "";
  let view: View = "queue";
  let filter: Filter = "all";
  let limit = PAGE;
  let brand = "";
  let why = "";
  let search = "";
  let shown = "";

  const leave = () => {
    sessionStorage.removeItem(TOKEN);
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  };
  const go = (next: View) => {
    if (view === "brands" && next !== view && !brands.mayLeave()) return;
    if (next === "brands") brands.load();
    view = next;
    draw();
    void refresh();
  };
  const signOut = (className: string) => button([icon("exit"), "Sign out"], className, () => {
    api.signOut();
    leave();
  });

  const nav = el("nav", "nav");
  const links = (Object.keys(VIEWS) as View[]).map((key) => {
    const link = button([icon(VIEWS[key][1]), VIEWS[key][0]], "", () => go(key));
    nav.append(link);
    return [key, link] as const;
  });
  const sideLight = el("div", "tms");
  const side = el("aside", "side", logo(), nav, sideLight, signOut("out"), el("div", "photo"));

  const title = el("h1", "");
  const subtitle = el("p", "");
  const light = el("span", "light");
  const count = el("i", "dot");
  const bell = button([icon("bell"), count], "bell", () => {
    filter = "needs";
    go("queue");
  });
  const team = el(
    "details",
    "team",
    el("summary", "", icon("person"), "Operations Team", icon("down")),
    el("div", "menu", signOut("")),
  );
  const topOut = signOut("");
  const guideButton = button([icon("help"), "Guide"], "guide", () => guideMe());
  const metrics = el("div", "metrics");
  const notice = el("div", "notice");
  notice.setAttribute("role", "status");

  const find = el("input", "");
  find.type = "search";
  find.placeholder = "Search by AWB";
  find.setAttribute("aria-label", "Search by AWB");
  find.addEventListener("input", () => {
    search = find.value.trim().toLowerCase();
    draw();
  });
  const brandPick = picker("Brand", (value) => (brand = value));
  const reasonPick = picker("Failure reason", (value) => (why = value));
  const demo = button([icon("plus"), "New chat"], "primary demo", () =>
    void api
      .demo()
      .then((row) => open(row.id))
      .catch(failed),
  );
  const filters = el("div", "filters", el("label", "search", icon("search"), find), brandPick.box, reasonPick.box, demo);

  const tabs = el("div", "tabs");
  const list = el("div", "list");
  const head = el("header", "chat-head");
  const thread = el("div", "thread");
  const reply = composer(icon("lock"), icon("send"), async (text) => show(await api.say(selected, text)));
  const changes = changeBar(async (change) => show(await api.change(selected, change)));
  const info = el("aside", "info");
  const queue = el(
    "div",
    "columns",
    el("section", "queue", tabs, list),
    el("section", "desk", head, el("div", "chat", thread, changes.node, reply.form), info),
  );
  const page = el("div", "page");
  const live = demoBar(
    api,
    async () => {
      filter = "demo";
      limit = PAGE;
      await refresh();
    },
    failed,
  );
  const brands = brandsPage(api, failed);

  root.replaceChildren(
    el(
      "div",
      "app",
      side,
      el(
        "main",
        "main",
        el("header", "top", el("div", "", title, subtitle), el("div", "top-right", light, guideButton, bell, team, topOut)),
        metrics,
        notice,
        live.node,
        filters,
        queue,
        page,
      ),
    ),
  );

  const guide = tour(root.firstElementChild as HTMLElement, () => {
    localStorage.setItem(GUIDED, "yes");
    guideButton.focus();
  });
  function guideMe() {
    go("queue");
    if (view === "queue") guide.start(); // brands may have something unsaved
  }

  function picker(name: string, pick: (value: string) => void) {
    const select = el("select", "", new Option(`${name}: All`, ""));
    select.setAttribute("aria-label", name);
    select.addEventListener("change", () => {
      pick(select.value);
      draw();
    });
    return { select, box: el("div", "select", select, icon("down")) };
  }

  /** Adds options that are new, so an open list is not rebuilt under the person's pointer. */
  function offer(select: HTMLSelectElement, values: string[], label: (value: string) => string) {
    const have = new Set([...select.options].map((o) => o.value));
    for (const value of new Set(values)) if (value && !have.has(value)) select.add(new Option(label(value), value));
  }

  const LOST = "Could not reach the server. Trying again.";
  function failed(error: unknown) {
    if (error instanceof ApiError && error.status === 401) return leave();
    const code = error instanceof ApiError ? error.code : "";
    notice.textContent =
      code === "NOTHING_TO_START"
        ? "Every failed delivery has a chat already. Open one from the list."
        : code === "OPTED_OUT"
          ? "This customer asked for no more messages."
          : code === "MESSAGE_LIMIT"
            ? "This customer has used all the messages the agent may answer, so a person has to go on."
            : code === "TMS_UNAVAILABLE"
              ? "The TMS is not answering, so this cannot be done now. Try again in a few minutes."
              : LOST;
  }

  async function open(id: string) {
    selected = id;
    shown = "";
    view = "queue";
    notice.textContent = "";
    draw();
    await refresh();
  }

  async function refresh() {
    try {
      data = await api.inbox();
      if (notice.textContent === LOST) notice.textContent = "";
      // A reset may have deleted the chat that was open.
      if (!data.conversations.some((r) => r.id === selected)) selected = inTab(filter)[0]?.id ?? "";
      draw();
      if (!selected) drawEmpty();
      else if (view === "queue") show(await api.detail(selected));
      if (!localStorage.getItem(GUIDED) && view === "queue") guide.start();
    } catch (error) {
      failed(error);
    }
  }

  function matching(): Row[] {
    return (data?.conversations ?? []).filter(
      (r) => (!brand || r.brand === brand) && (!why || r.reason_code === why) && r.awb.toLowerCase().includes(search),
    );
  }

  function draw() {
    for (const [key, link] of links) link.classList.toggle("on", key === view);
    [title.textContent, , subtitle.textContent] = VIEWS[view];
    metrics.hidden = queue.hidden = live.node.hidden = view !== "queue";
    page.hidden = view === "queue";
    const plain = view === "reports" || view === "brands";
    filters.hidden = bell.hidden = team.hidden = plain;
    topOut.hidden = !plain;
    if (!data) return;

    const online = data.tms_online;
    const words = online === null ? "TMS: Not checked" : online ? "TMS: Online" : "TMS: Not responding";
    const colour = online === null ? "" : online ? "up" : "down";
    light.className = `light ${colour}`;
    light.replaceChildren(el("i", "dot"), words);
    sideLight.className = `tms ${colour}`;
    sideLight.replaceChildren(
      el("div", "", el("i", "dot"), words),
      el("small", "", data.tms_checked_at ? `Last checked: ${ago(data.tms_checked_at * 1000)}` : "No request made yet"),
    );
    const needs = data.metrics.needs_person;
    count.hidden = !needs;
    bell.setAttribute("aria-label", `${needs} chats need a person`);
    bell.title = `${needs} need a person`;
    offer(brandPick.select, data.conversations.map((r) => r.brand), (v) => v);
    offer(reasonPick.select, data.conversations.map((r) => r.reason_code), reason);

    if (view === "shipments") page.replaceChildren(shipments("All Shipments", matching(), (id) => void open(id), 200));
    else if (view === "reports") page.replaceChildren(...reports({ ...data, conversations: real() }, (id) => void open(id)));
    else if (view === "brands") {
      // Built once: the inbox refreshes every few seconds, and must not wipe what is being typed.
      if (page.firstChild !== brands.node) page.replaceChildren(brands.node);
    } else {
      live.draw(data.demo);
      drawMetrics(data);
      drawList();
    }
  }

  /** The chats the results are about: not the live demo's. */
  const real = () => (data?.conversations ?? []).filter((r) => !r.demo);

  function inTab(key: Filter): Row[] {
    return matching().filter((r) =>
      key === "demo" ? r.demo : !r.demo && (key === "all" || (key === "open" ? r.status === "open" : r.state === "needs_person")),
    );
  }

  function drawMetrics({ metrics: m }: Inbox) {
    const rows = real();
    const active = started(rows, 7).length > 0;
    /** `better` is the direction that is good news; `unit` is empty for a percentage change. */
    const stat = (name: Icon, label: string, value: string, figure: Figure, colour: string, better: 1 | -1, unit = "") => {
      const moved = change(rows, figure, !unit);
      let trend = el("span", "trend-note", active ? "New this week" : "No chats this week");
      if (moved !== null) {
        const size = `${moved < 0 ? "−" : "+"}${Math.abs(moved).toFixed(1)}${unit ? ` ${unit}` : "%"}`;
        const good = Math.sign(moved) === better;
        trend =
          Math.abs(moved) < 0.05
            ? el("span", "trend-note", "No change")
            : el("span", `trend-note ${good ? "good" : "bad"}`, moved < 0 ? "▼ " : "▲ ", size);
        if (figure === "contacted") trend.append(el("span", "", " vs. 7d"));
      }
      trend.title = "Chats started in the last 7 days against the 7 days before";
      return el(
        "div",
        "kpi",
        icon(name),
        el(
          "div",
          "",
          el("span", "label", label),
          el("b", "", value),
          // Nothing to draw without chats. The line takes what room the words leave.
          el("div", "week-line", trend, ...(active ? [sparkline(rows, figure, colour)] : [])),
        ),
      );
    };
    metrics.replaceChildren(
      stat("chat", "Contacted", m.contacted.toLocaleString("en-IN"), "contacted", "#1769f5", 1),
      stat("check", "Rescued", `${m.rescued_percent}%`, "rescued", "#1fa049", 1, "pp"),
      stat("clock", "Time to resolve", m.minutes_to_resolve === null ? "–" : `${m.minutes_to_resolve} min`, "minutes", "#7446e0", -1, "min"),
      stat("person", "Needs a person", String(m.needs_person), "needs", "#e5252a", -1),
      stat("coins", "Model cost per rescue", m.cost_per_rescue_inr === null ? "–" : `₹${m.cost_per_rescue_inr.toFixed(2)}`, "cost", "#1769f5", -1),
    );
  }

  function drawList() {
    tabs.replaceChildren(
      ...FILTERS.map(([key, label]) => {
        const size = inTab(key).length;
        const tab = button(`${label} (${size.toLocaleString("en-IN")})`, key === filter ? "on" : "", () => {
          filter = key;
          limit = PAGE;
          drawList();
        });
        if (key === "needs" && size) tab.append(el("i", "dot"));
        return tab;
      }),
    );
    const visible = inTab(filter);
    const scrolled = list.scrollTop;
    list.replaceChildren(
      ...paged(visible, limit, item, () => {
        limit += PAGE;
        drawList();
      }),
    );
    list.scrollTop = scrolled;
    if (!visible.length) list.append(el("p", "empty", data?.conversations.length ? "No shipments match." : "No conversations yet."));
  }

  function item(row: Row): HTMLElement {
    const about = el(
      "div",
      "",
      el("b", "", row.awb),
      el("span", "", ago(Date.parse(row.updated_at))),
      el("span", "", `${row.brand || "Order"}  ·  ${reason(row.reason_code)}`),
    );
    return button([icon("box"), about, chip(row.state)], row.id === selected ? "row on" : "row", () => void open(row.id));
  }

  function drawEmpty() {
    head.replaceChildren(el("p", "empty", "No conversations yet. Use “New chat”."));
    thread.replaceChildren();
    info.replaceChildren();
    changes.enable("", false);
    reply.enable(false, "");
  }

  function show(next: Detail) {
    if (next.conversation.id !== selected) return; // the person clicked elsewhere meanwhile
    detail = next;
    const row = detail.conversation;
    const link = el("a", "button", icon("open"), "Customer view");
    link.href = `/app/chat/#${row.id}`;
    link.target = "_blank";
    link.rel = "noreferrer";
    const human = row.status === "human";
    // Whoever has the chat, the first button gives it to the other.
    const takeOver = button([icon(human ? "chat" : "person"), human ? "Give to agent" : "Take over"], "primary", () => {
      takeOver.disabled = true;
      // The agent may first answer a message that is waiting, which takes some seconds.
      void (human ? api.handBack(row.id) : api.takeOver(row.id)).then(show).catch((error) => {
        takeOver.disabled = false;
        failed(error);
      });
    });
    takeOver.disabled = row.state === "stopped";
    const close = button([icon("close"), "Close"], "", () => void api.close(row.id).then(show).catch(failed));
    close.disabled = row.status === "closed";
    const copy = button(icon("copy"), "copy", () => void navigator.clipboard?.writeText(row.awb));
    copy.setAttribute("aria-label", "Copy AWB");
    copy.title = "Copy AWB";
    // Redrawn only when something was added, so reading older messages is not interrupted.
    const key = `${row.id}:${row.status}:${row.state}:${row.scripted}:${detail.messages.length}:${detail.actions.length}`;
    if (key !== shown) {
      shown = key;
      head.replaceChildren(
        el(
          "div",
          "who-is",
          icon("box"),
          el(
            "div",
            "",
            el("div", "awb", row.awb, copy),
            el("div", "sub", `Brand: ${row.brand || "–"}`, el("i", "bar"), `Language: ${language(row.language)}`),
          ),
          chip(row.state),
        ),
        el("div", "head-actions", takeOver, link, close),
      );
      thread.replaceChildren(...history(detail));
      thread.scrollTop = thread.scrollHeight;
    }
    changes.enable(row.id, human);
    reply.enable(human, human ? "Reply as Support..." : row.state === "stopped" ? "This customer opted out" : "Take over this chat to reply...");
    drawInfo();
    void loadShipment(row.id, `${row.id}:${detail.actions.length}`);
  }

  /** Each read is a TMS request, so only when another chat is opened or something was done. */
  async function loadShipment(id: string, key: string) {
    if (shipment.key === key) return;
    shipment = { key, found: null };
    drawInfo();
    const found = await api.shipment(id).catch(() => null);
    if (shipment.key !== key) return;
    shipment.found = found;
    drawInfo();
  }

  function drawInfo() {
    if (!detail) return;
    const row = detail.conversation;
    const found = shipment.key.startsWith(`${row.id}:`) ? shipment.found : null;
    const line = (label: string, value: string) => el("div", "line", el("span", "", label), el("span", "", value || "–"));
    const words = (value: string) => {
      const text = value.replace(/_/g, " ").toLowerCase();
      return text === "ndr" ? "Delivery failed" : text === "cod" ? "Cash on delivery" : text.charAt(0).toUpperCase() + text.slice(1);
    };
    const [date = "", ...slot] = (found?.next_attempt ?? "").split(" ");
    const next = Number.isNaN(Date.parse(date)) ? found?.next_attempt : [day(Date.parse(date)), ...slot].join(", ");
    const events = detail.actions.map((a) => {
      const { label, kind } = describe(a);
      return el("li", kind, el("span", "", label), el("time", "", `${day(a.at * 1000)}, ${clock(a.at * 1000)}`));
    });
    const panel = (name: Icon, heading: string, ...body: Node[]) =>
      el("section", "", el("h2", "", icon(name), heading), ...body);
    const cost = (label: string, value: string) =>
      el("div", "", el("span", "", label), el("b", "", value));
    const spent = costs(row);
    const why = {
      recorded: "",
      none: row.customer_messages ? "No AI was needed for this chat, so it cost nothing." : "The customer has not replied, so no AI was used yet.",
      missing: "This chat's cost was not saved. It ran before costs were recorded, or the AI call failed.",
    }[row.cost_state];
    const scrolled = info.scrollTop;
    info.replaceChildren(
      panel(
        "box",
        "Shipment details",
        line("Failure reason", reason(row.reason_code)),
        line("Delivery status", found ? words(found.status) : "Not available yet"),
        line("Payment mode", found ? words(found.payment_mode) : ""),
        line("Next delivery attempt", found ? next || "Not booked" : ""),
        line("City", found?.city ?? ""),
      ),
      panel("clock", "Timeline of actions", el("ol", "timeline", ...events)),
      panel(
        "coins",
        "This chat",
        el(
          "div",
          "costs",
          cost("Model cost", spent.model),
          cost("GPU (calls only)", spent.gpu),
          cost("Messages", found ? `${row.customer_messages} / ${found.message_limit}` : String(row.customer_messages)),
        ),
        ...(why ? [el("p", "cost-note", why)] : []),
      ),
    );
    info.scrollTop = scrolled;
  }

  draw();
  const rest = every(4000, refresh);
  return () => {
    rest();
    guide.stop();
  };
}
