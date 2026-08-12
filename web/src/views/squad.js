/* The squad — every tracked player as a card; portraits are segmentation
   cutouts from the footage itself, never a stock photo. */
import { el, frag, fmt, chip, put } from "../bits.js";

let state = { team: "all", sort: "minutes" };

export async function renderSquad(_, { data, core }) {
  const { index } = await core();
  let val = null;
  try { val = await data("valuation.json"); } catch { /* not priced yet */ }
  const valBy = Object.fromEntries((val?.players || []).map((p) => [p.player, p]));

  const out = el("div", "");
  out.append(
    el("div", "kicker", "The book of players"),
    el("div", "h-title", "The squad"),
    el("div", "h-sub",
      "Every profile begins as a track in pitch metres and ends as a person: the team sheet ",
      "supplies the name, a trajectory-verified camera window supplies the body, and every ",
      "number in between carries its provenance."),
  );

  const grid = el("div", "cardgrid");
  const sorts = {
    minutes: (a, b) => b.minutes - a.minutes,
    v_max: (a, b) => (b.v_max ?? -1) - (a.v_max ?? -1),
    value: (a, b) => (valBy[b.id]?.value_eur ?? -1) - (valBy[a.id]?.value_eur ?? -1),
    shirt: (a, b) => (parseInt(a.shirt) || 99) - (parseInt(b.shirt) || 99),
  };

  const paint = () => {
    const rows = index
      .filter((r) => state.team === "all" || r.team === state.team)
      .sort(sorts[state.sort]);
    grid.replaceChildren(...rows.map((r) => {
      const card = el("div", "pcard");
      const ph = el("div", "ph", el("span", "shirtno", `${r.team_label} · ${r.position || "?"}`));
      if (r.portrait) {
        const img = el("img");
        img.src = "/store/" + r.portrait;
        img.alt = r.display;
        img.loading = "lazy";
        ph.append(img);
      } else {
        ph.append(el("div", "noimg", "#" + (r.shirt || "—")));
      }
      const v = valBy[r.id];
      put(card, ph, el("div", "meta",
        el("div", "nm", r.display),
        el("div", "ja", r.name_ja || " "),
        el("div", "mk", el("span", "", `#${r.shirt || "—"} · ${fmt(r.minutes, 0)} min`),
          el("span", "", "vmax ", el("b", "", r.v_max != null ? fmt(r.v_max * 3.6, 1) : "—"))),
        v ? el("div", "mk", el("span", "", "asset value"),
          el("span", "", el("b", "", "€" + Math.round(v.value_eur / 1000) + "k"))) : null,
      ));
      card.addEventListener("click", () => { location.hash = `#/player/${r.id}`; });
      return card;
    }));
  };

  const filters = el("div", "filters");
  const btn = (label, group, key) => {
    const b = el("button", "fbtn" + (state[group] === key ? " is-on" : ""), label);
    b.addEventListener("click", () => {
      state = { ...state, [group]: key };
      filters.querySelectorAll(".fbtn").forEach((x) => x.classList.remove("is-on"));
      filters.querySelectorAll(`[data-g="${group}"]`).forEach((x) => x.classList.toggle("is-on", x.dataset.k === key));
      // re-mark the other group's active button
      filters.querySelectorAll(".fbtn").forEach((x) => {
        x.classList.toggle("is-on", state[x.dataset.g] === x.dataset.k);
      });
      paint();
    });
    b.dataset.g = group; b.dataset.k = key;
    return b;
  };
  filters.append(
    el("span", "kicker", "team"),
    btn("all", "team", "all"), btn("Tsukuba B", "team", "9834"), btn("Tsukuba C1", "team", "30798"),
    el("span", "kicker", "· sort"),
    btn("minutes", "sort", "minutes"), btn("top speed", "sort", "v_max"),
    btn("value", "sort", "value"), btn("shirt", "sort", "shirt"),
  );

  out.append(el("div", "section-head", el("span", "t", "45 tracked players"),
    el("span", "m", "portraits: SAM 3 cutouts from the panorama · sepia is the house grade")), filters,
    el("div", { }.x, ""), grid);
  paint();
  return out;
}
