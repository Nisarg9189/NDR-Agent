import { inbox } from "./inbox";
import "./style.css";

const root = document.getElementById("root")!;
let leave = () => {};

function route() {
  leave();
  leave = inbox(root);
}

/** Signing in and out redraws the page through this. */
window.addEventListener("hashchange", route);
route();
