import { load, opened, say, type Chat, type Line } from "./api";
import "./style.css";

/** One customer's chat, from their link: `/app/chat/#<conversation id>`. */
const QUICK = ["Kal subah", "Another day", "Add a landmark", "Return it"];
const POLL_MS = 4000;

/** Line icons on a 24-unit grid. The markup is fixed here, never built from data. */
const ICONS = {
  box: '<path d="M12 2.5 20.5 7v10L12 21.5 3.5 17V7z"/><path d="M3.5 7 12 11.7 20.5 7M12 11.7v9.8"/>',
  parcel: '<path d="M12 2.5 20.5 7v10L12 21.5 3.5 17V7z"/><path d="M3.5 7 12 11.7 20.5 7M12 11.7v9.8M7.700 4.800l8.500 4.600v3.600"/>',
  person: '<circle cx="12" cy="7.5" r="4"/><path d="M4.5 21v-2a5 5 0 0 1 5-5h5a5 5 0 0 1 5 5v2z"/>',
  info: '<circle cx="12" cy="12" r="9.5"/><path d="M12 11v6M12 7.200h.01"/>',
  alert: '<circle cx="12" cy="12" r="10"/><path d="M12 6.500v7M12 17.300h.01"/>',
  check: '<circle cx="12" cy="12" r="9.5"/><path d="m7.5 12.3 3 3 6-6.3"/>',
  sent: '<path d="m2 12.500 4.500 4.500L16 7M10.500 15.500 12 17l9.500-10"/>',
  plane: '<path fill="currentColor" d="M2.500 11.500 21.500 3l-5.500 18-5-7.500z"/><path class="fold" d="M11 13.500 21 3.500"/>',
} as const;

function icon(name: keyof typeof ICONS): SVGSVGElement {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", `icon ${name}`);
  svg.setAttribute("aria-hidden", "true");
  svg.innerHTML = ICONS[name];
  return svg;
}

/** Builds an element. Text is always set as text, never as HTML. */
function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className = "",
  ...children: (Node | string)[]
): HTMLElementTagNameMap[K] {
  const element = document.createElement(tag);
  element.className = className;
  element.append(...children);
  return element;
}

const clock = (at: string) => new Date(at).toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit" });
const logo = () => el("div", "logo", icon("box"), "Dellivery");

/** What our side said: `content` is a message, or the moving dots. */
function ours(sender: Line["sender"], at: string, content: HTMLElement): HTMLElement {
  const support = sender === "ops";
  const who = el("div", "who", el("b", "", support ? "Support" : "Dellivery"), el("time", "", clock(at)));
  return el("div", "ours", el("span", "face", icon(support ? "person" : "box")), el("div", "", who, content));
}

function mine(text: string, at: string, sending = false): HTMLElement {
  const state = sending ? el("span", "meta", "Sending...", el("i", "spinner")) : el("span", "meta", clock(at), icon("sent"));
  if (!sending) state.setAttribute("aria-label", `Sent ${clock(at)}`);
  return el("div", "mine", el("div", "bubble", text), state);
}

/** A page without a chat. */
function message(root: HTMLElement, ...content: Node[]) {
  root.className = "plain";
  root.replaceChildren(el("header", "side", logo()), el("main", "center", ...content));
}

function open(root: HTMLElement, id: string): () => void {
  let chat: Chat | null = null;
  let pending: { text: string; at: string } | null = null;
  let shown = "";
  let unsent = { text: "", key: "" };
  let timer = 0;
  let stopped = false;

  const avatar = el("span", "avatar");
  const shop = el("b", "");
  const order = el("span", "");
  const side = el("header", "side", logo(), el("div", "shop", avatar, el("div", "", shop, order)));
  const note = el("p", "note", icon("info"), "Your delivery could not be completed. Reply STOP to get no more messages.");
  const thread = el("div", "thread");
  thread.setAttribute("role", "log");
  const failed = el("p", "failed");
  failed.setAttribute("role", "alert");
  const quick = el("div", "quick");
  const input = el("input", "");
  input.maxLength = 2000;
  input.setAttribute("aria-label", "Message");
  const button = el("button", "send", icon("plane"));
  button.setAttribute("aria-label", "Send");
  const form = el("form", "composer", input, button);

  async function send(text: string) {
    if (pending || !text) return;
    // Sending a failed message again keeps its key.
    if (unsent.text !== text) unsent = { text, key: `${Date.now()}-${Math.random().toString(36).slice(2)}` };
    pending = { text, at: new Date().toISOString() };
    input.value = "";
    failed.textContent = "";
    draw();
    try {
      chat = await say(id, text, unsent.key);
      unsent = { text: "", key: "" };
    } catch {
      input.value = text; // nothing is lost: it can be sent again
      failed.textContent = "Your message was not sent. Please try again.";
    } finally {
      pending = null;
      draw();
    }
  }

  function draw() {
    if (!chat) return;
    if (!side.isConnected) {
      root.className = "chat";
      root.replaceChildren(side, el("main", "talk", note, thread, failed, quick, form));
    }
    shop.textContent = chat.brand || "Dellivery";
    avatar.textContent = shop.textContent.charAt(0).toUpperCase();
    order.textContent = `Order: ${chat.awb}`;

    const closed = chat.status === "closed";
    const key = `${chat.messages.length}:${pending ? 1 : 0}:${closed}`;
    if (key !== shown) {
      shown = key;
      thread.replaceChildren(
        ...chat.messages.map((m) =>
          m.sender === "customer" ? mine(m.text, m.at) : ours(m.sender, m.at, el("div", "bubble", m.text)),
        ),
      );
      if (pending) {
        thread.append(mine(pending.text, pending.at, true));
        if (chat.status === "open") {
          const dots = el("div", "bubble dots", el("i", ""), el("i", ""), el("i", ""));
          thread.append(ours("agent", pending.at, el("div", "", dots, el("span", "typing", "typing..."))));
        }
      }
      if (closed) thread.append(el("div", "closed", icon("check"), "Chat closed"));
      thread.scrollTop = thread.scrollHeight;
    }

    // Once a delivery or a return is booked, these no longer fit; the customer can still write.
    const settled = chat.state === "booked" || chat.state === "returned";
    quick.hidden = chat.status !== "open" || settled || pending !== null;
    input.disabled = closed;
    button.hidden = closed;
    button.disabled = pending !== null;
    input.placeholder = closed ? "This chat is closed" : "Message";
  }

  async function poll() {
    if (!pending) {
      try {
        const next = await load(id);
        if (stopped) return;
        if (!pending) chat = next;
        draw();
      } catch {
        if (stopped) return;
        if (!chat) {
          const again = el("button", "again", "Try again");
          again.addEventListener("click", route);
          return message(root, icon("alert"), el("h1", "", "This chat could not be opened."), el("p", "", "Please try again later."), again);
        }
      }
    }
    if (!stopped) timer = window.setTimeout(poll, POLL_MS);
  }

  quick.append(
    ...QUICK.map((text) => {
      const chip = el("button", "chip", text);
      chip.type = "button";
      chip.addEventListener("click", () => void send(text));
      return chip;
    }),
  );
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    void send(input.value.trim());
  });
  opened(id);
  void poll();
  return () => {
    stopped = true;
    window.clearTimeout(timer);
  };
}

const root = document.getElementById("root")!;
let leave = () => {};

function route() {
  leave();
  leave = () => {};
  const id = /^#([\w-]+)$/.exec(location.hash)?.[1];
  if (id) leave = open(root, id);
  else message(root, el("span", "round", icon("parcel")), el("h1", "", "Open the link we sent you to see your delivery."));
}

window.addEventListener("hashchange", route);
route();
