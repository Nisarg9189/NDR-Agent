import type { Inbox, Row } from "./api";
import { costChart } from "./charts";
import { ago, button, chip, costs, el, language, reason } from "./dom";
import { icon } from "./icons";

type Cell = Node | string;

function table(className: string, head: string[], rows: Cell[][]): HTMLElement {
  const cells = (tag: "th" | "td", values: Cell[]) => el("tr", "", ...values.map((v) => el(tag, "", v)));
  const body = el("table", className, el("thead", "", cells("th", head)), el("tbody", "", ...rows.map((r) => cells("td", r))));
  return el("div", "scroll", body);
}

/** Shipments the agent has handled, the newest first. */
export function shipments(title: string, rows: Row[], open: (id: string) => void, limit = Infinity): HTMLElement {
  const newest = [...rows].sort((a, b) => Date.parse(b.updated_at) - Date.parse(a.updated_at)).slice(0, limit);
  return el(
    "section",
    "card",
    el("h2", "", title),
    ...(newest.length < rows.length && limit > 5
      ? [el("p", "empty", `The latest ${limit} of ${rows.length.toLocaleString("en-IN")}. Search by AWB to find another.`)]
      : []),
    newest.length
      ? table(
          "shipments",
          ["AWB", "Brand", "Reason", "Language", "Status", "Model cost (₹)", "GPU, calls only (₹)", "Last updated"],
          newest.map((r) => [
            button(r.awb, "link", () => open(r.id)),
            r.brand || "–",
            reason(r.reason_code),
            language(r.language),
            chip(r.state),
            costs(r).model,
            costs(r).gpu,
            ago(Date.parse(r.updated_at)),
          ]),
        )
      : el("p", "empty", "No shipments match."),
  );
}

const BADGES = ["#f59e0b", "#5b3fd6", "#8b3fd6", "#0ea5a4", "#e11d62", "#2563eb"];
function brandName(name: string, place: number): HTMLElement {
  const badge = el("span", "badge", name.charAt(0).toUpperCase());
  badge.style.background = BADGES[place % BADGES.length]!;
  return el("span", "brand", badge, name);
}

/** Outcomes grouped by one column. A shipment is rescued when a delivery was booked again. */
function breakdown(title: string, column: string, rows: Row[], key: (row: Row) => string, name = (k: string, _place: number): Cell => k) {
  const groups = new Map<string, Row[]>();
  for (const row of rows) groups.set(key(row) || "–", [...(groups.get(key(row) || "–") ?? []), row]);
  const body = [...groups]
    .sort((a, b) => b[1].length - a[1].length)
    .map(([group, chats], place) => {
      const count = (test: (r: Row) => boolean) => chats.filter(test).length;
      const booked = count((r) => r.outcome === "booked");
      return [
        name(group, place),
        String(chats.length),
        String(booked),
        String(count((r) => r.outcome === "returned")),
        String(count((r) => r.state === "needs_person")),
        String(count((r) => r.state === "stopped")),
        el("span", "pill", `${((100 * booked) / chats.length).toFixed(1)}%`),
      ];
    });
  const head = [column, "Chats", "Booked", "Returning", "Needs a person", "Opted out", "Rescued (%)"];
  return el("section", "card", el("h2", "", title), table("counts", head, body));
}

export function reports(data: Inbox, open: (id: string) => void): HTMLElement[] {
  const { cost_inr: model, gpu_inr: gpu, gpu_awake_inr: awake } = data.metrics;
  const rupees = (value: number) => `₹${value.toLocaleString("en-IN", { maximumFractionDigits: value < 1000 ? 2 : 0 })}`;
  const banner = el(
    "section",
    "banner",
    el("div", "", el("span", "", "Model cost so far"), el("b", "", rupees(model))),
    el(
      "div",
      "",
      el("span", "", "GPU cost (model calls only)"),
      el("b", "", rupees(gpu), el("small", "", `(${rupees(awake)} with start-up and idle time)`)),
    ),
  );
  const rows = data.conversations;
  if (!rows.length) {
    return [
      banner,
      el(
        "section",
        "nothing",
        icon("report"),
        el("h2", "", "Nothing to report yet"),
        el("p", "", "There are no chats to report on. Start one with “New chat” in the queue."),
      ),
    ];
  }
  return [
    banner,
    el("div", "pair upper", costChart(rows), breakdown("By Failure Reason", "Reason", rows, (r) => reason(r.reason_code))),
    el(
      "div",
      "pair",
      breakdown("By Brand", "Brand", rows, (r) => r.brand, brandName),
      breakdown("By Language", "Language", rows, (r) => language(r.language)),
    ),
    shipments("All Shipments", rows, open, 5),
  ];
}
