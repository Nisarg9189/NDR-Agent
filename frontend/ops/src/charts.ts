import type { Row } from "./api";
import { el } from "./dom";

const DAY = 86_400_000;
const NS = "http://www.w3.org/2000/svg";

function svg(tag: string, attributes: Record<string, string | number>, ...children: Node[]): SVGElement {
  const node = document.createElementNS(NS, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, String(value));
  node.append(...children);
  return node;
}
const text = (x: number, y: number, words: string, anchor = "middle") =>
  svg("text", { x, y, "text-anchor": anchor }, document.createTextNode(words));

const midnight = (at: number) => new Date(at).setHours(0, 0, 0, 0);
/** Chats started in the `days` days that end `back` days before the end of today. */
export function started(rows: Row[], days: number, back = 0): Row[] {
  const end = midnight(Date.now()) + DAY * (1 - back);
  return rows.filter((r) => {
    const at = Date.parse(r.created_at);
    return at < end && at >= end - DAY * days;
  });
}

const booked = (rows: Row[]) => rows.filter((r) => r.outcome === "booked").length;
const sum = (values: number[]) => values.reduce((a, b) => a + b, 0);
/** Each figure over a set of chats; `null` when that set cannot give one. */
export const FIGURES = {
  contacted: (rows: Row[]) => rows.length,
  rescued: (rows: Row[]) => (rows.length ? (100 * booked(rows)) / rows.length : null),
  minutes: (rows: Row[]) => {
    const times = rows.flatMap((r) => (r.resolved_after_seconds === null ? [] : [r.resolved_after_seconds / 60]));
    return times.length ? sum(times) / times.length : null;
  },
  needs: (rows: Row[]) => rows.filter((r) => r.state === "needs_person").length,
  cost: (rows: Row[]) => (booked(rows) ? sum(rows.map((r) => r.cost_inr)) / booked(rows) : null),
};
export type Figure = keyof typeof FIGURES;

/** The last seven days against the seven before; `null` when either has nothing to compare. */
export function change(rows: Row[], figure: Figure, relative: boolean): number | null {
  const before = started(rows, 7, 7);
  const [now, then] = [FIGURES[figure](started(rows, 7)), FIGURES[figure](before)];
  if (now === null || then === null || !before.length || (relative && !then)) return null;
  return relative ? (100 * (now - then)) / then : now - then;
}

/** One value a day for a week. A day without a value repeats the one before. */
export function sparkline(rows: Row[], figure: Figure, colour: string): SVGElement {
  let last = 0;
  const values = [6, 5, 4, 3, 2, 1, 0].map((back) => (last = FIGURES[figure](started(rows, 1, back)) ?? last));
  const top = Math.max(...values) || 1;
  const points = values.map((v, i) => [i * 12, 26 - (22 * v) / top] as const);
  const line = points
    .map(([x, y], i) => {
      if (!i) return `M${x} ${y}`;
      const [px, py] = points[i - 1]!;
      return `C${px + 6} ${py} ${x - 6} ${y} ${x} ${y}`;
    })
    .join("");
  const id = `fade-${figure}`;
  return svg(
    "svg",
    { viewBox: "-1 0 74 32", class: "spark", role: "img", "aria-label": "Last 7 days" },
    svg(
      "linearGradient",
      { id, x1: 0, y1: 0, x2: 0, y2: 1 },
      svg("stop", { offset: 0, "stop-color": colour, "stop-opacity": 0.22 }),
      svg("stop", { offset: 1, "stop-color": colour, "stop-opacity": 0 }),
    ),
    svg("path", { d: `${line}V32H0Z`, fill: `url(#${id})` }),
    svg("path", { d: line, fill: "none", stroke: colour, "stroke-width": 1.5 }),
  );
}

/** A round number at or above `value` that splits into four round steps. */
function ceiling(value: number): number {
  const power = 10 ** Math.floor(Math.log10(value || 1));
  return [1, 2, 4, 6, 8, 10].map((n) => n * power).find((n) => n >= value) ?? 10 * power;
}

const short = (at: number) => new Date(at).toLocaleDateString("en-GB", { day: "numeric", month: "short" });
const rupees = (value: number) => `₹${value.toLocaleString("en-IN", { maximumFractionDigits: 2 })}`;

/** The last four weeks: what the chats started in each one cost, and the share rescued. */
export function costChart(rows: Row[]): HTMLElement {
  const weeks = [3, 2, 1, 0].map((n) => {
    const chats = started(rows, 7, n * 7);
    const end = midnight(Date.now()) - DAY * 7 * n;
    return {
      name: `${short(end - DAY * 6)} – ${short(end)}`,
      cost: sum(chats.map((r) => r.cost_inr)),
      rescued: FIGURES.rescued(chats),
    };
  });
  const top = ceiling(Math.max(...weeks.map((w) => w.cost)));
  const [left, right, up, floor] = [54, 466, 12, 176];
  const y = (share: number) => floor - (floor - up) * share;
  const x = (i: number) => left + ((right - left) * (i + 0.5)) / 4;
  const chart = svg("svg", { viewBox: "0 0 510 200", class: "cost-chart", role: "img", "aria-label": "Cost and rescued share by week" });
  for (const n of [0, 1, 2, 3, 4]) {
    chart.append(
      svg("line", { x1: left, x2: right, y1: y(n / 4), y2: y(n / 4), class: n ? "grid" : "axis" }),
      text(left - 8, y(n / 4) + 4, rupees((top * n) / 4), "end"),
    );
  }
  for (const n of [0, 20, 40, 60, 80, 100]) chart.append(text(right + 10, y(n / 100) + 4, `${n}%`, "start"));
  chart.append(
    svg("line", { x1: left, x2: left, y1: up, y2: floor, class: "axis" }),
    svg("line", { x1: right, x2: right, y1: up, y2: floor, class: "axis" }),
  );
  weeks.forEach((week, i) => {
    const height = floor - y(week.cost / top);
    const bar = svg("rect", { x: x(i) - 36, y: floor - height, width: 72, height, rx: 3, class: "week" });
    bar.append(svg("title", {}, document.createTextNode(`${week.name}: ${rupees(week.cost)}`)));
    chart.append(bar, text(x(i), 193, week.name));
  });
  const known = weeks.flatMap((w, i) => (w.rescued === null ? [] : [{ ...w, at: [x(i), y(w.rescued / 100)] as const }]));
  chart.append(svg("polyline", { points: known.map((w) => w.at.join(",")).join(" "), class: "trend" }));
  for (const week of known) {
    const dot = svg("circle", { cx: week.at[0], cy: week.at[1], r: 4, class: "dot-mark" });
    dot.append(svg("title", {}, document.createTextNode(`${week.name}: ${Math.round(week.rescued!)}% rescued`)));
    chart.append(dot);
  }
  return el(
    "section",
    "card",
    el(
      "div",
      "card-head",
      el("h2", "", "Cost vs ROI"),
      el("div", "legend", el("span", "key blue", "Model Cost (₹)"), el("span", "key green", "ROI (Rescued %)")),
    ),
    chart,
  );
}
