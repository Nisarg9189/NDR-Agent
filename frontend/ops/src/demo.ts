import type { Demo, ops } from "./api";
import { button, el } from "./dom";
import { icon } from "./icons";

/** The bar that runs the live demo and says how far it is. */
export function demoBar(api: ReturnType<typeof ops>, changed: () => Promise<void>, failed: (error: unknown) => void) {
  let now: Demo | null = null;
  const act = (action: Parameters<typeof api.liveDemo>[0]) =>
    void api.liveDemo(action).then(changed).catch(failed);

  const poll = button("", "primary", () => act(now?.polling ? "stop" : "poll"));
  const play = button([icon("chats"), "Play 20 customers"], "", () => act("play"));
  play.title = "Scripted customers answer 20 of these chats. The agent's changes are saved in the TMS for real.";
  const reset = button([icon("close"), "Reset demo"], "", () => {
    const question = "Delete all live demo chats? Changes already saved in the TMS stay, and customers who said STOP stay opted out.";
    if (window.confirm(question)) act("reset");
  });
  const doing = el("p", "");
  doing.setAttribute("role", "status");
  const totals = el("div", "totals");
  const node = el("section", "live", el("div", "about", el("h2", "", "Live demo"), doing), totals, el("div", "acts", poll, play, reset));

  return {
    node,
    draw(demo: Demo) {
      now = demo;
      node.hidden = !demo.available;
      poll.replaceChildren(icon(demo.polling ? "close" : "clock"), demo.polling ? "Stop polling" : "Start polling the TMS");
      poll.disabled = demo.resetting;
      play.disabled = demo.playing || demo.resetting || demo.contacted <= demo.replied;
      reset.disabled = demo.resetting || !demo.contacted;
      doing.textContent = words(demo);
      const total = (label: string, value: number) => el("div", "", el("b", "", value.toLocaleString("en-IN")), el("span", "", label));
      totals.replaceChildren(
        total("messaged", demo.contacted),
        total("replied", demo.replied),
        total("saved in TMS", demo.saved),
      );
    },
  };
}

function words(demo: Demo): string {
  const n = (value: number) => value.toLocaleString("en-IN");
  if (demo.resetting) return demo.playing ? "Finishing the open chats, then resetting…" : "Deleting the demo chats…";
  const said: string[] = [];
  if (demo.problem) said.push(demo.problem);
  if (demo.playing) said.push(`Scripted customers: ${demo.played} of ${demo.to_play || 20} finished.`);
  if (demo.loading) {
    said.push(`Reading the TMS: ${n(demo.found)} failed deliveries found, ${n(demo.started)} new, ${n(demo.already)} already messaged…`);
  } else if (demo.polling && demo.next_poll_at) {
    const minutes = Math.max(1, Math.ceil((demo.next_poll_at * 1000 - Date.now()) / 60_000));
    said.push(`Last check: ${n(demo.started)} new, ${n(demo.already)} already messaged. Next check in ${minutes} min.`);
  } else if (!said.length) {
    said.push(
      demo.contacted
        ? "Polling is off. Open a chat below and answer as the customer."
        : "Messages every failed delivery waiting in the TMS, then keeps checking for new ones.",
    );
  }
  return said.join(" ");
}
