/* Router + store access. Everything the UI shows is a pre-built artifact under
   /store; the server is read-only and this file is the only fetch layer. */
import { el } from "./bits.js";
import { renderMatch } from "./views/match.js";
import { renderSquad } from "./views/squad.js";
import { renderProfile } from "./views/profile.js";
import { renderBook } from "./views/book.js";
import { renderLab } from "./views/lab.js";
import { renderProcess } from "./views/process.js";
import { renderMethod } from "./views/method.js";

const cache = new Map();

export async function data(path) {
  if (!cache.has(path)) {
    cache.set(path, fetch("/store/" + path).then((r) => {
      if (!r.ok) throw new Error(path + ": " + r.status);
      return r.json();
    }));
  }
  return cache.get(path);
}

export async function core() {
  const [match, index, catalogue] = await Promise.all([
    data("match.json"), data("players/index.json"), data("catalogue.json"),
  ]);
  if (!catalogue.byKey) {
    catalogue.byKey = Object.fromEntries(catalogue.metrics.map((m) => [m.key, m]));
  }
  return { match, index, catalogue };
}

const routes = {
  match: renderMatch,
  squad: renderSquad,
  player: renderProfile,
  book: renderBook,
  lab: renderLab,
  process: renderProcess,
  method: renderMethod,
};

async function route() {
  const hash = location.hash.replace(/^#\/?/, "") || "match";
  const [name, arg] = hash.split("/");
  const fn = routes[name] || renderMatch;
  const view = document.getElementById("view");
  view.replaceChildren(el("div", "scrim", el("div", "t", "reading the store"), el("div", "bar", el("i"))));
  document.querySelectorAll("#nav a").forEach((a) => {
    a.classList.toggle("is-on", a.dataset.r === name || (name === "player" && a.dataset.r === "squad"));
  });
  try {
    const node = await fn(arg, { data, core });
    view.replaceChildren(node);
    window.scrollTo(0, 0);
  } catch (e) {
    view.replaceChildren(el("div", "scrim", el("div", "t", "this artifact is missing — " + e.message)));
  }
}

async function boot() {
  try {
    const { match } = await core();
    document.getElementById("slug").textContent =
      `match ${match.match_id} · ${Object.values(match.teams).map((t) => t.label).join(" v ")}`;
    const col = document.getElementById("colophon");
    col.append(
      el("span", "", match.dataset),
      el("span", "", "license " + match.license),
      el("span", "", "identity: team sheet, never a model guess"),
      el("span", "", "every number carries measured / derived / modelled"),
    );
  } catch { /* colophon is decoration; the router will surface real errors */ }
  window.addEventListener("hashchange", route);
  route();
}

boot();
