/* The book — every player priced as a developable asset. The price is
   modelled and says so; each assumption is a live control that reprices the
   book in front of you. */
import { el, frag, fmt, eur, chip, panel, stat } from "../bits.js";

export async function renderBook(_, { data, core }) {
  const { index } = await core();
  const val = await data("valuation.json");
  const idx = Object.fromEntries(index.map((r) => [r.id, r]));

  const A = { ...val.assumptions };
  const base = val.assumptions;

  const out = el("div", "");
  out.append(
    el("div", "kicker", "Ranked as financial assets"),
    el("div", "h-title", "The book"),
    el("div", "h-sub",
      "Value = league base × age curve × position × (physical index / 50)", el("sup", "", "e"),
      " × risk. The physical index is measured; ", el("em", "", "everything else is an assumption you can move"),
      " — drag a control and watch the book reprice. The measured part never changes."),
  );

  /* --------------------------------------------- live repricing */
  const reprice = (p) => {
    // factors ship as {factor, note}; the physical one is recomputed live
    const f = (k) => p.factors?.[k]?.factor ?? 1;
    const phys = Math.pow(Math.max((p.index?.index || 0) / 50, 0.05), A.physical_elasticity);
    return A.league_base_eur * f("age") * f("position") * phys * f("risk");
  };

  const bookStat = el("div", "stats");
  const table = el("div", "");

  const paint = () => {
    const rows = (val.players || []).map((p) => ({ ...p, live: reprice(p) }))
      .sort((a, b) => b.live - a.live);
    const total = rows.reduce((s, p) => s + p.live, 0);
    bookStat.replaceChildren(
      stat("modelled book", eur(total)),
      stat("players priced", String(val.n_priced)),
      stat("league base", eur(A.league_base_eur)),
      stat("elasticity", fmt(A.physical_elasticity, 1)),
    );
    table.replaceChildren(el("div", "tr tr--h book-row",
      el("span", "", "#"), el("span", "hide-s", ""), el("span", "", "player"), el("span", "", "pos"),
      el("span", "hide-s", "index"), el("span", "hide-s", "measured parts"), el("span", "val", "value"), el("span", "", "conf")));
    rows.forEach((p, i) => {
      const r = el("div", "tr is-link book-row");
      const meta = idx[p.player] || {};
      const img = meta.portrait ? Object.assign(el("img"), { src: "/store/" + meta.portrait, loading: "lazy", alt: "" }) : el("span", "hide-s", "");
      const bar = el("span", "idxbar hide-s", Object.assign(el("i"), { style: `width:${Math.min(p.index.index, 100)}%` }));
      const parts = Object.entries(p.index.parts).filter(([, v]) => v.score != null).length;
      r.append(
        el("span", "rank", String(i + 1)),
        img.nodeType ? img : el("span", ""),
        el("span", "name", p.display, meta.name_ja ? el("span", "ja", "  " + meta.name_ja) : null),
        el("span", "", meta.position || "—"),
        el("span", "hide-s", el("b", "", fmt(p.index.index, 0)), " ", bar),
        el("span", "hide-s", `${parts} measured · cov ${fmt(p.coverage * 100, 0)}%`),
        el("span", "val", el("b", "", eur(p.live))),
        el("span", "", (p.confidence?.level || p.confidence || "—")),
      );
      r.addEventListener("click", () => { location.hash = `#/player/${p.player}`; });
      table.append(r);
    });
  };

  /* --------------------------------------------- assumption controls */
  const controls = el("div", "assump");
  const control = (key, label, min, max, step, format) => {
    const wrap = el("div", "");
    const kEl = el("div", "ak", el("span", "", label), el("span", "", "modelled"));
    const vEl = el("div", "av", format(A[key]));
    const input = Object.assign(el("input"), { type: "range", min, max, step, value: A[key] });
    input.addEventListener("input", () => {
      A[key] = Number(input.value);
      vEl.textContent = format(A[key]);
      paint();
    });
    wrap.append(kEl, vEl, input);
    return wrap;
  };
  controls.append(
    control("league_base_eur", "league base", 50000, 3000000, 10000, (v) => eur(v)),
    control("physical_elasticity", "physical elasticity", 0.5, 3, 0.1, (v) => fmt(v, 1)),
    control("peak_age", "peak age (display only)", 24, 29, 0.5, (v) => fmt(v, 1)),
    control("wage_ratio", "wage ratio (display only)", 0.1, 0.4, 0.01, (v) => fmt(v * 100, 0) + "%"),
  );

  const capex = val.lab_capex;
  const capexPanel = panel("the lab that would move these numbers", chip("projected", "accent"),
    el("div", "stats",
      stat("equipment items", String(capex.n_items)),
      stat("capex", "$" + Math.round(capex.capex_usd / 1000) + "k"),
      stat("subscriptions", "$" + Math.round(capex.subscription_usd_pa / 1000) + "k/yr"),
      stat("annualised", "$" + Math.round(capex.annualised_usd / 1000) + "k/yr"),
    ),
    el("div", "kv", el("span", "", "note"), el("span", "why", capex.import_and_vat_note)),
    el("div", "kv", el("span", "", "the case"), el("span", "why", "every blocked protocol in the lab view names the instrument and its price — the training plan is the capital argument")),
  );

  out.append(
    el("div", "section-head", el("span", "t", "The controls"), el("span", "m", "modelled — the first two reprice live; the rest apply on rebuild")),
    controls,
    el("div", "section-head", el("span", "t", "The ledger"), el("span", "m", "click a row for the profile")),
    el("div", "panel", bookStat), table,
    el("div", "section-head", el("span", "t", "Capital"), el("span", "m", "HPX equipment menu")),
    capexPanel,
  );
  paint();
  return out;
}
