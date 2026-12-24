import { ApiError, type Brand, type ops } from "./api";
import { LANGUAGES, ago, button, el } from "./dom";

const TONE_LIMIT = 300;
const ACTIONS: Record<string, [string, string]> = {
  reschedule: ["Reschedule delivery", "Agree a new day and slot"],
  address: ["Change the address", "Save a corrected address"],
  landmark: ["Add a landmark", "Help the courier find the address"],
  prepaid: ["Switch to online payment", "Send a payment link instead of cash"],
  return: ["Return the parcel", "Send it back to the seller"],
};
const ERRORS: Record<number, string> = {
  422: "Not saved. A tone cannot mention refunds, discounts or free delivery.",
  404: "Not saved. This brand is no longer known.",
};

const same = (a: Brand, b: Brand) =>
  a.tone.trim() === b.tone && String(a.actions) === String(b.actions) && String(a.languages) === String(b.languages);

/** In the order the page shows them, so that two equal settings compare as equal. */
const ordered = (b: Brand): Brand => ({
  ...b,
  actions: Object.keys(ACTIONS).filter((a) => b.actions.includes(a)),
  languages: Object.keys(LANGUAGES).filter((l) => b.languages.includes(l)),
});

/** The Brands page. `node` stays in place while the rest of the console refreshes. */
export function brandsPage(api: ReturnType<typeof ops>, failed: (error: unknown) => void) {
  let all: Brand[] = [];
  let saved: Brand | null = null;
  let draft: Brand | null = null;

  const list = el("div", "brand-list");
  const form = el("section", "card brand-form");
  const node = el("div", "brands", el("section", "card", el("h2", "", "Select a brand"), list), form);
  const status = el("span", "brand-status");
  status.setAttribute("role", "status");
  const save = button("Save changes", "primary", () => void send(() => api.saveBrand(draft!), "Saved. Used from the next customer message."));
  const reset = button("Reset to default", "", () => {
    if (window.confirm(`Reset ${saved!.name} to its original settings?`)) void send(() => api.resetBrand(saved!.name), "Reset to the original settings.");
  });

  const changed = () => !!saved && !!draft && !same(draft, saved);
  const mayLeave = () => !changed() || window.confirm("Leave without saving your changes?");

  function check(message = "") {
    const missing = draft && (!draft.actions.length ? "an action" : !draft.languages.length ? "a language" : "");
    save.disabled = !changed() || !!missing;
    reset.hidden = !saved?.saved_at;
    status.className = `brand-status${missing ? " bad" : ""}`;
    status.textContent = missing ? `Choose at least ${missing}.` : message || (changed() ? "Not saved yet" : "");
  }

  async function send(work: () => Promise<Brand>, done: string) {
    save.disabled = reset.disabled = true;
    try {
      const fresh = ordered(await work());
      all = all.map((b) => (b.name === fresh.name ? fresh : b));
      show(fresh, done);
    } catch (error) {
      const known = error instanceof ApiError ? ERRORS[error.status] : "";
      if (!known) failed(error);
      check();
      status.className = "brand-status bad";
      status.textContent = known || "Not saved. Please try again.";
    } finally {
      reset.disabled = false;
    }
  }

  function show(brand: Brand, message = "") {
    saved = brand;
    draft = { ...brand, actions: [...brand.actions], languages: [...brand.languages] };
    list.replaceChildren(
      ...all.map((b) => {
        const item = button(
          [el("b", "", b.name), el("small", "", b.saved_at ? `Changed ${ago(Date.parse(b.saved_at))}` : "Original settings")],
          b.name === brand.name ? "on" : "",
          () => {
            if (b.name !== saved?.name && mayLeave()) show(b);
          },
        );
        item.setAttribute("aria-pressed", String(b.name === brand.name));
        return item;
      }),
    );

    const tone = el("textarea", "");
    tone.id = "tone";
    tone.maxLength = TONE_LIMIT;
    tone.rows = 3;
    tone.value = brand.tone;
    const left = el("small", "", `${brand.tone.length} / ${TONE_LIMIT}`);
    tone.addEventListener("input", () => {
      draft!.tone = tone.value;
      left.textContent = `${tone.value.length} / ${TONE_LIMIT}`;
      check();
    });
    const label = el("label", "", "Tone");
    label.htmlFor = "tone";

    form.replaceChildren(
      el("h2", "", brand.name),
      el("div", "field", label, el("p", "", "Describe the style in a sentence or two. The customer's language does not change."), tone, left),
      choices("What the agent may do", "The agent cannot use an action that is off.", "actions", ACTIONS),
      choices("Languages", "Customers who write another language are answered in English, if it is on.", "languages",
        Object.fromEntries(Object.entries(LANGUAGES).map(([code, name]) => [code, [name, ""]]))),
      el("p", "always", "Always on for every brand: STOP, passing a chat to your team, and never promising refunds, discounts or free delivery."),
      el("div", "brand-end", save, reset, status),
    );
    check(message);
  }

  function choices(title: string, note: string, field: "actions" | "languages", options: Record<string, [string, string]>) {
    const boxes = Object.entries(options).map(([value, [name, hint]]) => {
      const box = el("input", "");
      box.type = "checkbox";
      box.checked = draft![field].includes(value);
      box.addEventListener("change", () => {
        // In the order of the options, so that off and on again is no change.
        draft![field] = Object.keys(options).filter((o) => (o === value ? box.checked : draft![field].includes(o)));
        check();
      });
      return el("label", "choice", box, el("span", "", el("b", "", name), ...(hint ? [el("small", "", hint)] : [])));
    });
    return el("fieldset", field, el("legend", "", title), el("p", "", note), el("div", "choices", ...boxes));
  }

  function load() {
    if (changed()) return;
    void api
      .brands()
      .then((brands) => {
        all = brands.map(ordered);
        const next = all.find((b) => b.name === saved?.name) ?? all[0];
        if (next) show(next);
      })
      .catch(failed);
  }

  return { node, load, mayLeave };
}
