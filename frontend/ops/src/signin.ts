import { ApiError, signIn } from "./api";
import { button, el } from "./dom";
import { icon } from "./icons";

export const logo = () => el("div", "logo", icon("box"), el("div", "", el("b", "", "Dellivery"), el("span", "", "NDR Desk")));

function problemOf(error: unknown): string {
  const status = error instanceof ApiError ? error.status : 0;
  if (status === 401) return "Wrong email or password.";
  if (status === 429) return "Too many wrong tries. Wait five minutes, then try again.";
  // The server has this route only once a login is set.
  if (status === 404 || status === 405) return "No login is set up yet. Set NDR_OPS_EMAIL and NDR_OPS_PASSWORD, then restart the app.";
  return "Could not reach the server. Try again.";
}

export function signInPage(root: HTMLElement, enter: (pass: string) => void): () => void {
  const email = el("input", "");
  Object.assign(email, { id: "email", type: "email", autocomplete: "username", placeholder: "name@company.com", required: true });
  const password = el("input", "");
  Object.assign(password, { id: "password", type: "password", autocomplete: "current-password", required: true });
  const peek = button(icon("eye"), "peek", () => {
    password.type = password.type === "password" ? "text" : "password";
  });
  peek.setAttribute("aria-label", "Show or hide the password");
  const label = (text: string, input: HTMLInputElement) => {
    const node = el("label", "", text);
    node.htmlFor = input.id;
    return node;
  };
  const submit = el("button", "primary", "Sign in");
  const problem = el("p", "problem");
  problem.setAttribute("role", "alert");
  const form = el(
    "form",
    "login-form",
    el("h2", "", "Sign in"),
    el("p", "", "For the Dellivery operations team"),
    label("Work email", email),
    el("div", "box", icon("mail"), email),
    label("Password", password),
    el("div", "box", icon("lock"), password, peek),
    problem,
    submit,
  );
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (submit.disabled) return;
    submit.disabled = true;
    problem.textContent = "";
    try {
      enter(await signIn(email.value, password.value));
    } catch (error) {
      problem.textContent = problemOf(error);
      submit.disabled = false;
      password.select();
    }
  });

  const sample = el(
    "div",
    "sample",
    el("span", "", "Kal subah bhej do"),
    el("span", "ours", "Kal subah delivery book kar doon?"),
    el("span", "", "Haan"),
    el("span", "saved", el("i", "mark", icon("tick")), "New delivery saved in TMS"),
  );
  sample.setAttribute("aria-hidden", "true");
  root.replaceChildren(
    el(
      "div",
      "login",
      el(
        "section",
        "pitch",
        logo(),
        el("h1", "", "Every failed delivery,", el("br"), "on one screen"),
        el("p", "", "Watch the AI agent talk to customers,", el("br"), "and take over any chat."),
        sample,
      ),
      el("main", "gate", el("div", "login-card", el("div", "courier"), form)),
    ),
  );
  email.focus();
  return () => {};
}
