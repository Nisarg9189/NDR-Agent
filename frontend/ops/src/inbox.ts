import { ApiError, ops, type Detail, type Inbox, type Line, type Row, type Shipment } from "./api";
import { FIGURES, change, sparkline, started, type Figure } from "./charts";
import { brandsPage } from "./brands";
import { ago, button, chip, composer, costs, el, every, language, reason } from "./dom";
import { icon, type Icon } from "./icons";
import { reports, shipments } from "./tables";

const TOKEN = "ndr.ops.token";
const FILTERS = [
  ["all", "All"],
  ["open", "Open"],
  ["needs", "Needs you"],
] as const;
type Filter = (typeof FILTERS)[number][0];

const VIEWS = {
  queue: ["Queue", "chats", "AI chats with customers after a failed delivery. Monitor, take over, and resolve."],
  shipments: ["All Shipments", "box", "Every failed delivery the agent has handled."],
  reports: ["Reports", "bars", "Results, costs and performance of AI NDR conversations"],
  brands: ["Brands", "tag", "How the agent speaks for each brand, and what it may do."],
} as const satisfies Record<string, readonly [string, Icon, string]>;
type View = keyof typeof VIEWS;

const HANDOFFS: Record<string, string> = {
  "asked for in the chat": "Asked for a person",
  "no reply": "No reply",
  "message limit": "Message limit",
  "taken over in the console": "Taken over",
  "shipment status unreadable": "Status unreadable",
  "change not confirmed": "Check the change in TMS",
  "the agent could not finish": "Agent could not finish",
};

const ACTIONS: Record<string, string> = {
  customer_contacted: "Customer contacted",
  reminder_sent: "Reminder sent",
  handed_to_ops: "Handed to team",
  opted_out: "Customer opted out",
  closed: "Chat closed",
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
  if (action === "needs_check") return { label: "Change to check in TMS", kind: "bad" };
  if (!action.startsWith("tms.")) return { label, kind: "good" };
  const done = detail.startsWith("DONE") || detail === "done";
  return { label: `${label} ${done ? "saved" : "not saved"} in TMS`, kind: done ? "good" : "bad" };
}

const clock = (at: number) => new Date(at).toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit" });
const day = (at: number) => new Date(at).toLocaleDateString("en-GB", { day: "numeric", month: "short" });

const SENDERS: Record<Line["sender"], string> = { agent: "Agent", customer: "Customer", ops: "Support (You)" };

/** Messages and actions together, in the order they happened. */
function history({ messages, actions }: Detail): HTMLElement[] {
  const said = messages.map((m) => {
    const at = Date.parse(m.at);
    const who = el("div", "who", el("b", "", SENDERS[m.sender]), el("span", "", clock(at)));
    return { at, node: el("div", `bubble ${m.sender}`, who, m.text) };
  });
  // The timeline lists everything; the chat marks only what changed the shipment or who answers.
  const done = actions
    .filter((a) => a.action.startsWith("tms.") || ["handed_to_ops", "needs_check"].includes(a.action))
    .map((a) => {
      const { label, kind } = describe(a);
      const mark = kind === "team" ? icon("person") : el("i", "mark", icon(kind === "good" ? "tick" : "close"));
      return { at: a.at * 1000, node: el("div", `event ${kind}`, mark, el("b", "", label), el("span", "", clock(a.at * 1000))) };
    });
  return [...said, ...done].sort((a, b) => a.at - b.at).map((entry) => entry.node);
}

const logo = () => el("div", "logo", icon("box"), el("div", "", el("b", "", "Dellivery"), el("span", "", "NDR Desk")));

export function inbox(root: HTMLElement): () => void {
  const token = sessionStorage.getItem(TOKEN);
  return token ? board(root, token) : signIn(root);
}

function signIn(root: HTMLElement): () => void {
  const input = el("input", "");
  input.type = "password";
  input.setAttribute("aria-label", "Team token");
  const peek = button(icon("eye"), "peek", () => {
    input.type = input.type === "password" ? "text" : "password";
  });
  peek.setAttribute("aria-label", "Show or hide the token");
  const form = el(
    "form",
    "signin",
    el("label", "", "Team token"),
    el("div", "secret", input, peek),
    el("button", "primary", "Open inbox"),
  );
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    sessionStorage.setItem(TOKEN, input.value.trim());
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  });
  const welcome = el("section", "nothing", icon("lock"), el("h2", "", "Sign in"), el("p", "", "Enter your team token to open the inbox."));
  root.replaceChildren(el("div", "app", el("aside", "side", logo(), form, el("div", "photo")), el("main", "main", welcome)));
  input.focus();
  return () => {};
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
  const signOut = (className: string) => button([icon("exit"), "Sign out"], className, leave);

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
  const demo = button([icon("plus"), "New demo chat"], "primary demo", () =>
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
  const info = el("aside", "info");
  const queue = el(
    "div",
    "columns",
    el("section", "queue", tabs, list),
    el("section", "desk", head, el("div", "chat", thread, reply.form), info),
  );
  const page = el("div", "page");
  const brands = brandsPage(api, failed);

  root.replaceChildren(
    el(
      "div",
      "app",
      side,
      el(
        "main",
        "main",
        el("header", "top", el("div", "", title, subtitle), el("div", "top-right", light, bell, team, topOut)),
        metrics,
        notice,
        filters,
        queue,
        page,
      ),
    ),
  );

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

  function failed(error: unknown) {
    if (error instanceof ApiError && error.status === 401) return leave();
    const code = error instanceof ApiError ? error.code : "";
    notice.textContent =
      code === "NOTHING_TO_START"
        ? "No new failed delivery to start. Set NDR_TMS_KEY if it is not set."
        : code === "OPTED_OUT"
          ? "This customer asked for no more messages."
          : "Could not reach the server. Trying again.";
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
      selected ||= data.conversations[0]?.id ?? "";
      draw();
      if (!selected) drawEmpty();
      else if (view === "queue") show(await api.detail(selected));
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
    metrics.hidden = queue.hidden = view !== "queue";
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

    if (view === "shipments") page.replaceChildren(shipments("All Shipments", matching(), (id) => void open(id)));
    else if (view === "reports") page.replaceChildren(...reports(data, (id) => void open(id)));
    else if (view === "brands") {
      // Built once: the inbox refreshes every few seconds, and must not wipe what is being typed.
      if (page.firstChild !== brands.node) page.replaceChildren(brands.node);
    } else {
      drawMetrics(data);
      drawList();
    }
  }

  function drawMetrics({ metrics: m, conversations: rows }: Inbox) {
    /** `better` is the direction that is good news; `unit` is empty for a percentage change. */
    const stat = (name: Icon, label: string, value: string, figure: Figure, colour: string, better: 1 | -1, unit = "") => {
      const moved = change(rows, figure, !unit);
      let trend = el("span", "trend-note", FIGURES.contacted(started(rows, 7)) ? "New this week" : "No chats this week");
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
        el("div", "", el("span", "label", label), el("b", "", value), trend),
        sparkline(rows, figure, colour),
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
    const rows = matching();
    const inTab = (key: Filter) =>
      rows.filter((r) => key === "all" || (key === "open" ? r.status === "open" : r.state === "needs_person"));
    tabs.replaceChildren(
      ...FILTERS.map(([key, label]) => {
        const size = inTab(key).length;
        const tab = button(`${label} (${size.toLocaleString("en-IN")})`, key === filter ? "on" : "", () => {
          filter = key;
          drawList();
        });
        if (key === "needs" && size) tab.append(el("i", "dot"));
        return tab;
      }),
    );
    const visible = inTab(filter);
    list.replaceChildren(...visible.map(item));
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
    head.replaceChildren(el("p", "empty", "No conversations yet. Use “New demo chat”."));
    thread.replaceChildren();
    info.replaceChildren();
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
    const takeOver = button([icon("person"), "Take over"], "primary", () => void api.takeOver(row.id).then(show).catch(failed));
    takeOver.disabled = row.status === "human" || row.state === "stopped";
    const close = button([icon("close"), "Close"], "", () => void api.close(row.id).then(show).catch(failed));
    close.disabled = row.status === "closed";
    const copy = button(icon("copy"), "copy", () => void navigator.clipboard?.writeText(row.awb));
    copy.setAttribute("aria-label", "Copy AWB");
    copy.title = "Copy AWB";
    // Redrawn only when something was added, so reading older messages is not interrupted.
    const key = `${row.id}:${row.state}:${detail.messages.length}:${detail.actions.length}`;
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
    const human = row.status === "human";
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
    // The two ways a chat can still end, shown grey until one happens.
    for (const action of ["opted_out", "closed"]) {
      if (!detail.actions.some((a) => a.action === action)) {
        events.push(el("li", "later", el("span", "", ACTIONS[action]!), el("time", "", "—")));
      }
    }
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
  return every(4000, refresh);
}
