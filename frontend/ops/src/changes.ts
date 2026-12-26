import { ApiError, type Change } from "./api";
import { button, el } from "./dom";

const NAMES: Record<Change["action"], string> = {
  reschedule: "New delivery",
  address: "Address",
  landmark: "Landmark",
  prepaid: "Pay online",
  return: "Return",
};
const ACTIONS = Object.keys(NAMES) as Change["action"][];
/** The server checks again; this only saves the person from picking a day that is refused. */
const DAYS_AHEAD = 3;
/** The hour in India from which a slot can no longer be booked for the same day. */
const LAST_HOUR = { Morning: 12, Afternoon: 16, Evening: 20 };

function slotsLeft(ahead: number): string[] {
  const hour = Number(new Date().toLocaleString("en-GB", { timeZone: "Asia/Kolkata", hour: "2-digit", hourCycle: "h23" }));
  return Object.entries(LAST_HOUR).flatMap(([slot, last]) => (ahead > 0 || hour < last ? [slot] : []));
}

function deliveryDays(): HTMLOptionElement[] {
  const days = [];
  for (let ahead = 0; ahead <= DAYS_AHEAD; ahead++) {
    const at = new Date(Date.now() + ahead * 86_400_000);
    const part = (options: Intl.DateTimeFormatOptions) => at.toLocaleDateString("en-GB", { timeZone: "Asia/Kolkata", ...options });
    if (part({ weekday: "short" }) === "Sun" || !slotsLeft(ahead).length) continue;
    const iso = at.toLocaleDateString("en-CA", { timeZone: "Asia/Kolkata" });
    const name = ahead === 0 ? "Today" : ahead === 1 ? "Tomorrow" : part({ weekday: "long" });
    const day = new Option(`${name}, ${part({ day: "numeric", month: "short" })}`, iso);
    day.dataset.ahead = String(ahead);
    days.push(day);
  }
  return days;
}

/** The changes a person can save in the TMS while they have the chat. */
export function changeBar(save: (change: Change) => Promise<void>) {
  const picks = el("div", "picks");
  const form = el("form", "change-form");
  const node = el("div", "changes", picks, form);
  let chat = "";
  let chosen: Change["action"] | "" = "";
  let busy = false;

  function field(name: string, label: string, hint = "", required = true) {
    const input = el("input", "");
    input.name = name;
    input.placeholder = hint;
    input.required = required;
    if (name === "pincode") {
      input.inputMode = "numeric";
      input.pattern = "[1-9][0-9]{5}";
      input.title = "Six digits";
    }
    return el("label", name, label, input);
  }

  function choice(name: string, label: string, options: HTMLOptionElement[]) {
    const select = el("select", "", ...options);
    select.name = name;
    return el("label", name, label, select);
  }

  function fields(action: Change["action"]): HTMLElement[] {
    if (action === "reschedule") {
      const day = choice("date", "Day", deliveryDays());
      const slot = choice("slot", "Slot", []);
      const days = day.querySelector("select")!;
      const slots = slot.querySelector("select")!;
      const offer = () => {
        const picked = slots.value;
        const left = slotsLeft(Number(days.selectedOptions[0]!.dataset.ahead));
        slots.replaceChildren(...left.map((name) => new Option(name, name.toLowerCase(), false, name.toLowerCase() === picked)));
      };
      days.addEventListener("change", offer);
      offer();
      return [day, slot];
    }
    if (action === "address") {
      return [
        field("line1", "House and street", "Flat 12, Shanti Apartment, MG Road"),
        field("landmark", "Landmark (optional)", "SBI ATM", false),
        field("city", "City", "Pune"),
        field("pincode", "Pincode", "411001"),
      ];
    }
    if (action === "landmark") return [field("landmark", "Landmark", "SBI ATM")];
    const about =
      action === "prepaid"
        ? "Switch this order from cash to online payment. The TMS sends the customer a payment link."
        : "Send this parcel back to the seller. This ends the delivery and cannot be undone.";
    return [el("p", "", about)];
  }

  function choose(action: Change["action"] | "") {
    chosen = action;
    draw();
    form.querySelector<HTMLElement>("input, select")?.focus();
  }

  function draw() {
    picks.replaceChildren(
      el("span", "", "Change:"),
      ...ACTIONS.map((action) => {
        const pick = button(NAMES[action], action === chosen ? "on" : "", () => choose(action === chosen ? "" : action));
        pick.setAttribute("aria-expanded", String(action === chosen));
        return pick;
      }),
    );
    form.hidden = !chosen;
    if (!chosen) return form.replaceChildren();
    const submit = el("button", chosen === "return" ? "danger" : "primary", chosen === "return" ? "Return the parcel" : "Save in TMS");
    const told = el("p", "told", "The customer gets a message about it in this chat.");
    const problem = el("p", "problem");
    problem.setAttribute("role", "alert");
    form.replaceChildren(...fields(chosen), el("div", "form-acts", submit, button("Cancel", "", () => choose(""))), told, problem);
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!chosen || busy) return;
    const submit = form.querySelector<HTMLButtonElement>(".form-acts button")!;
    const problem = form.querySelector<HTMLElement>(".problem")!;
    const label = submit.textContent;
    const from = chat;
    busy = submit.disabled = true;
    submit.textContent = "Saving…";
    problem.textContent = "";
    try {
      await save({ ...Object.fromEntries(new FormData(form)), action: chosen } as Change);
      if (chat === from) choose("");
    } catch (error) {
      // The server says what was wrong in words; a code or no answer gets words here.
      const words = error instanceof ApiError && error.code.includes(" ") ? error.code : "";
      problem.textContent = words || "This could not be saved. Check the details and try again.";
      submit.textContent = label;
      submit.disabled = false;
    } finally {
      busy = false;
    }
  });

  draw();
  return {
    node,
    /** Shown only while a person has the chat. Another chat starts with an empty form. */
    enable(id: string, on: boolean) {
      if (id !== chat || !on) {
        if (chosen) choose("");
        chat = id;
      }
      node.hidden = !on;
    },
  };
}
