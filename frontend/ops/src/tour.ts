import { button, el } from "./dom";

type Step = {
  title: string;
  text: string;
  /** What to highlight; the first of these that is on the screen. None: the card stands alone. */
  at?: string[];
  /** Each button there, and what it does. */
  buttons?: [name: string, does: string][];
};

const STEPS: Step[] = [
  {
    title: "Welcome to the NDR Desk",
    text: "When a courier cannot deliver a parcel, our AI agent messages the customer, fixes the problem in chat and saves the change in the TMS. This guide shows what each button does. It takes about a minute.",
  },
  {
    title: "The menu",
    text: "Four pages:",
    at: [".nav"],
    buttons: [
      ["Queue", "every chat, and where your team steps in"],
      ["All Shipments", "every failed delivery the agent has handled"],
      ["Reports", "results and costs"],
      ["Brands", "how the agent speaks for each brand, and what it may do"],
    ],
  },
  {
    title: "Results at a glance",
    text: "Customers contacted, how many deliveries were rescued, how long that took, chats waiting for a person, and the AI cost per rescue. Live demo chats are not counted here.",
    at: [".metrics"],
  },
  {
    title: "Live demo",
    text: "See the agent work on many deliveries at once.",
    at: [".live"],
    buttons: [
      ["Start polling the TMS", "messages every failed delivery in the TMS, then keeps checking for new ones"],
      ["Play 20 customers", "scripted customers answer 20 of those chats"],
      ["Reset demo", "deletes the demo chats; changes already saved in the TMS stay"],
    ],
  },
  {
    title: "Try one chat yourself",
    text: "The quickest way to test the agent.",
    at: [".filters .demo"],
    buttons: [["New chat", "the agent messages the customer of one failed delivery, and the chat opens here"]],
  },
  {
    title: "Find a chat",
    text: "The label on each chat says how it stands, such as Waiting or Delivery updated.",
    at: [".tabs"],
    buttons: [
      ["All", "every chat except the live demo's"],
      ["Open", "the agent is answering"],
      ["Needs you", "waiting for a person"],
      ["Demo", "chats from the live demo"],
    ],
  },
  {
    title: "The open chat",
    text: "These buttons are above a chat once one is open.",
    at: [".head-actions", ".desk"],
    buttons: [
      ["Take over", "the agent stops; you reply, and change the delivery with the buttons that appear under the chat"],
      ["Give to agent", "replaces Take over once you have the chat; hands it back to the agent"],
      ["Customer view", "opens the customer's side in a new tab, where you can answer as the customer"],
      ["Close", "ends the chat: no more agent replies or reminders"],
    ],
  },
  {
    title: "What happened",
    text: "The shipment as the TMS has it now, every action in order, and what this chat cost.",
    at: [".info"],
  },
  {
    title: "You are ready",
    text: "To try it: press New chat, then Customer view, and answer as the customer in English, Hindi, Hinglish or Tamil. Press Guide at the top to see this again.",
    at: [".guide"],
  },
];

const GAP = 12;

/** Points at one part of the desk at a time and says what its buttons do. */
export function tour(desk: HTMLElement, done: () => void) {
  const hole = el("div", "tour-hole");
  const card = el("section", "tour-card");
  card.setAttribute("role", "dialog");
  card.setAttribute("aria-modal", "true");
  card.setAttribute("aria-labelledby", "tour-title");
  const node = el("div", "tour", hole, card);
  let steps: Step[] = [];
  let step = 0;
  let frame = 0;

  // Looked up each time: the desk redraws its parts every few seconds.
  const target = ({ at = [] }: Step) =>
    at.map((selector) => desk.querySelector(selector)).find((found) => found && found.getClientRects().length > 0) ?? null;

  function stop() {
    if (!node.isConnected) return;
    cancelAnimationFrame(frame);
    window.removeEventListener("keydown", key, true);
    node.remove();
    desk.inert = false;
    done();
  }

  function key(event: KeyboardEvent) {
    if (event.key === "Escape") stop();
    else if (event.key === "ArrowRight") show(step + 1);
    else if (event.key === "ArrowLeft") show(step - 1);
    else return;
    event.preventDefault();
  }

  function show(next: number) {
    if (next < 0) return;
    const now = steps[next];
    if (!now) return stop();
    step = next;
    const last = next === steps.length - 1;
    const title = el("h2", "", now.title);
    title.id = "tour-title";
    const forward = button(last ? "Done" : next ? "Next" : "Start", "primary", () => show(step + 1));
    card.replaceChildren(
      title,
      el("p", "", now.text),
      ...(now.buttons ? [el("dl", "", ...now.buttons.map(([name, does]) => el("div", "", el("dt", "", name), el("dd", "", does))))] : []),
      el(
        "footer",
        "",
        el("span", "", `${next + 1} of ${steps.length}`),
        ...(last ? [] : [button("Skip", "skip", stop)]),
        ...(next ? [button("Back", "", () => show(step - 1))] : []),
        forward,
      ),
    );
    target(now)?.scrollIntoView({ block: "nearest" });
    place();
    forward.focus({ preventScroll: true });
  }

  /** Every frame, so the highlight stays put while the desk redraws, scrolls or is resized. */
  function place() {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(place);
    const found = steps[step] && target(steps[step]!);
    const { innerWidth: width, innerHeight: height } = window;
    const { offsetWidth: w, offsetHeight: h } = card;
    const put = (x: number, y: number) => {
      card.style.left = `${Math.max(GAP, Math.min(x, width - w - GAP))}px`;
      card.style.top = `${Math.max(GAP, Math.min(y, height - h - GAP))}px`;
    };
    node.classList.toggle("alone", !found);
    if (!found) return put((width - w) / 2, (height - h) / 2);
    const box = found.getBoundingClientRect();
    const pad = 6;
    Object.assign(hole.style, {
      left: `${box.left - pad}px`,
      top: `${box.top - pad}px`,
      width: `${box.width + 2 * pad}px`,
      height: `${box.height + 2 * pad}px`,
    });
    const space = pad + GAP;
    // Below, then above, then beside it; over its lower end when it fills the screen.
    if (box.bottom + space + h <= height) put(box.left, box.bottom + space);
    else if (box.top - space - h >= 0) put(box.left, box.top - space - h);
    else if (box.right + space + w <= width) put(box.right + space, box.top);
    else if (box.left - space - w >= 0) put(box.left - space - w, box.top);
    else put(box.left, height);
  }

  return {
    start() {
      if (node.isConnected) return;
      steps = STEPS.filter((each) => !each.at || target(each));
      desk.inert = true; // nothing behind it is pressed by accident
      document.body.append(node);
      window.addEventListener("keydown", key, true);
      show(0);
    },
    stop,
  };
}
