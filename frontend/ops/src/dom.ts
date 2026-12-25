import type { Row, State } from "./api";

type Child = Node | string;

/** Builds an element. Text is always set as text, never as HTML: messages come from strangers. */
export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className = "",
  ...children: Child[]
): HTMLElementTagNameMap[K] {
  const element = document.createElement(tag);
  element.className = className;
  element.append(...children);
  return element;
}

export function button(label: Child | Child[], className: string, onClick: () => void): HTMLButtonElement {
  const element = el("button", className, ...[label].flat());
  element.type = "button";
  element.addEventListener("click", onClick);
  return element;
}

export const REASONS: Record<string, string> = {
  CUSTOMER_NOT_REACHABLE: "Not reachable",
  ADDRESS_ISSUE: "Address issue",
  FUTURE_DELIVERY_REQUESTED: "Asked for later",
  CUSTOMER_REFUSED: "Refused",
  COD_NOT_READY: "Cash not ready",
};

export const STATES: Record<State, string> = {
  waiting: "Waiting",
  replied: "Replied",
  needs_person: "Needs a person",
  booked: "Delivery updated",
  returned: "Returning",
  stopped: "Opted out",
  closed: "Closed",
};

export const LANGUAGES: Record<string, string> = { en: "English", hinglish: "Hinglish", hi: "Hindi", ta: "Tamil" };

export const reason = (code: string) => REASONS[code] ?? code;
export const language = (code: string) => LANGUAGES[code.toLowerCase()] ?? (code || "–");
export const chip = (state: State) => el("span", `chip ${state}`, STATES[state]);

/** Draws `rows` a hundred at a time: thousands at once would make every refresh slow. */
export function paged<T>(rows: T[], limit: number, draw: (row: T) => Node, more: () => void): Node[] {
  const drawn = rows.slice(0, limit).map(draw);
  if (rows.length > limit) drawn.push(button(`Show more (${(rows.length - limit).toLocaleString("en-IN")} left)`, "more", more));
  return drawn;
}

/** What a chat cost. A dash means it is not known, which is not the same as free. */
export function costs(row: Row) {
  return {
    model: row.cost_state === "missing" ? "–" : `₹${row.cost_inr.toFixed(2)}`,
    // Only the model's calls, which cost a paisa or so each. None recorded: an older chat, or the backup answered.
    gpu: row.gpu_inr ? `₹${row.gpu_inr.toFixed(3)}` : "–",
  };
}

export function ago(at: number): string {
  const minutes = Math.max(0, Math.floor((Date.now() - at) / 60_000));
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} min ago`;
  return minutes < 1440 ? `${Math.floor(minutes / 60)} h ago` : `${Math.floor(minutes / 1440)} d ago`;
}

/** Runs `work` now and again `delay` ms after each run ends, until stopped. */
export function every(delay: number, work: () => Promise<void>): () => void {
  let timer = 0;
  let stopped = false;
  const run = async () => {
    await work().catch(() => {});
    if (!stopped) timer = window.setTimeout(run, delay);
  };
  void run();
  return () => {
    stopped = true;
    window.clearTimeout(timer);
  };
}

export function composer(locked: Node, sendIcon: Node, send: (text: string) => Promise<void>) {
  const input = el("input", "");
  input.maxLength = 2000;
  input.setAttribute("aria-label", "Reply to the customer");
  const submit = el("button", "send", sendIcon);
  submit.setAttribute("aria-label", "Send");
  const form = el("form", "composer", locked, input, submit);
  let busy = false;
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const text = input.value.trim();
    if (!text || busy) return;
    busy = submit.disabled = true;
    input.value = "";
    try {
      await send(text);
    } catch {
      input.value = text; // nothing is lost: the person can send it again
    } finally {
      busy = submit.disabled = false;
      input.focus();
    }
  });
  return {
    form,
    enable(on: boolean, hint: string) {
      input.disabled = !on;
      if (!busy) submit.disabled = !on;
      form.classList.toggle("locked", !on);
      input.placeholder = hint;
    },
  };
}
