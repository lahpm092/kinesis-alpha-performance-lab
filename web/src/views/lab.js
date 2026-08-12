/* The lab — a pre-generated training block per player, grounded in the HPX
   equipment menu. A protocol whose instrument the lab does not own is shown
   blocked with its price: the plan doubles as the capital case. */
import { el, frag, fmt, eur, chip, panel, stat, put, swap } from "../bits.js";

export async function renderLab(pid, { data, core }) {
  const { index } = await core();
  const t = await data("training.json");
  let eq = {};
  try {
    const v = await data("valuation.json");
    eq = Object.fromEntries((v.lab_capex?.items || []).map((it) => [it.id, it]));
  } catch { }
  const plans = t.plans || [];
  const byId = Object.fromEntries(plans.map((p) => [p.player, p]));
  const idx = Object.fromEntries(index.map((r) => [r.id, r]));
  const current = byId[pid] ? pid : plans[0]?.player;

  const out = el("div", "");
  out.append(
    el("div", "kicker", "Performance lab · HPX protocol library"),
    el("div", "h-title", "The lab"),
    el("div", "h-sub",
      "Each block is built from the player's own measured gaps — the priorities are the ",
      "qualities the footage shows failing, the doses come from cited protocols, and every ",
      "prescription names the instrument that prescribes it and the one that confirms it. ",
      el("em", "", "Blocked means the lab does not own that instrument yet; the price is attached.")),
  );

  const list = el("div", "lab-list");
  const detail = el("div", "grid");
  detail.style.gap = "14px";

  const paint = (id) => {
    const plan = byId[id];
    if (!plan) { detail.replaceChildren(el("div", "scrim", el("div", "t", "no plan"))); return; }
    list.querySelectorAll("button").forEach((b) => b.classList.toggle("is-on", b.dataset.id === id));

    const prio = el("div", "cells");
    prio.style.gridTemplateColumns = "repeat(auto-fit, minmax(150px, 1fr))";
    for (const q of plan.priorities) {
      prio.append(el("div", "",
        el("div", "ck", q.label),
        el("div", "cv", q.score != null ? fmt(q.score, 0) : "—", el("span", "u", "/100")),
        el("div", "ck", `need ${fmt(q.need, 0)} · bias ×${fmt(q.bias, 2)}`)));
    }

    const week = el("div", "week");
    for (const d of plan.week) {
      const seen = new Set();
      const items = (d.items || []).filter((x) => !seen.has(x.id) && seen.add(x.id));
      week.append(el("div", "",
        el("div", "day", d.day),
        el("div", "focus", d.focus || ""),
        ...items.map((x) => el("div", "it", x.name))));
    }

    const eqName = (e) => (typeof e === "string" ? (eq[e]?.name || e) : e.name || e.id);
    const eqCost = (id) => {
      const it = eq[id];
      if (!it?.cost_usd) return "";
      return ` ($${Math.round(it.cost_usd[0] / 1000)}–${Math.round(it.cost_usd[1] / 1000)}k)`;
    };
    const protoCard = (pr, blocked) => {
      const card = el("div", "proto" + (blocked ? " is-blocked" : ""));
      return put(card,
        el("div", "ph1", el("span", "nm", pr.name),
          frag(chip(pr.quality_label || pr.quality, "dim"),
            blocked ? chip("blocked", "fail") : chip(`${pr.weekly}×/week`, "sage"))),
        el("div", "dose", pr.dose),
        el("div", "why", pr.why),
        el("div", "mrow",
          el("span", "", "prescribes: " + (pr.equipment || []).map(eqName).join(", ")),
          el("span", "", "confirms: " + (pr.confirm_with || []).join(", "))),
        blocked && pr.blocked_by?.length
          ? el("div", "mrow", el("span", "", "missing: " +
            pr.blocked_by.map((id) => eqName(id) + eqCost(typeof id === "string" ? id : id.id)).join(" · ")))
          : null,
        pr.contraindication ? el("div", "mrow", el("span", "", "not when: " + pr.contraindication)) : null,
        el("div", "cite", pr.citation || ""),
      );
    };

    const targets = el("div", "");
    if (plan.targets?.length) {
      const tCols = "minmax(0,1.4fr) 90px 90px 90px";
      const tHead = el("div", "tr tr--h", el("span", "", "metric"), el("span", "", "now"), el("span", "", "target"), el("span", "", "horizon"));
      tHead.style.gridTemplateColumns = tCols;
      targets.append(tHead);
      for (const tg of plan.targets) {
        const r = el("div", "tr");
        r.style.gridTemplateColumns = tCols;
        r.append(el("span", "name", tg.label || tg.metric),
          el("b", "", fmt(tg.current_value ?? tg.from, 2)),
          el("b", "", fmt(tg.target_value ?? tg.to, 2), el("span", "u", tg.unit || "")),
          el("span", "", `${plan.horizon_weeks} wk`));
        targets.append(r);
      }
    }

    const cost = plan.cost || {};
    const up = plan.uplift || {};
    const money = panel("what it costs, what it moves", chip("projected", "accent"),
      el("div", "stats",
        stat("annual / player", eur(cost.annual_per_player_eur)),
        stat("unlock capex", cost.unlock_capex_usd != null ? "$" + Math.round(cost.unlock_capex_usd / 1000) + "k" : "—"),
        stat("value uplift", up.uplift_eur != null ? eur(up.uplift_eur) : "—"),
        stat("roi", up.roi != null ? fmt(up.roi, 0) + "×" : "—"),
      ),
      ...(up.moved || []).map((m) => el("div", "kv", el("span", "", m.metric),
        el("b", "", fmt(m.from, 2), " → ", fmt(m.to, 2)))),
      el("div", "kv", el("span", "", "read this as"),
        el("span", "why", "a planning aid under stated assumptions, never a forecast")),
    );

    swap(detail,
      panel(`${plan.display} · ${plan.horizon_weeks}-week block`, chip(plan.confidence?.level || "low", "dim"), prio,
        el("div", "kv", el("span", "", "read the scores as"),
          el("span", "why", "gaps against a senior professional reference — a university squad sits low by construction, and the gap IS the development case"))),
      panel("the week · relative to match day", null, week),
      el("div", "section-head", el("span", "t", "Prescribed"), el("span", "m", `${plan.protocols.length} protocols the lab can run today`)),
      ...plan.protocols.map((p) => protoCard(p, false)),
      el("div", "section-head", el("span", "t", "Blocked"), el("span", "m", "the capital case, protocol by protocol")),
      ...plan.blocked.map((p) => protoCard(p, true)),
      plan.targets?.length ? panel("targets", chip("projected", "accent"), targets) : null,
      money,
      plan.caveat?.length ? panel("caveats", null,
        ...[].concat(plan.caveat).map((c) => el("div", "kv", el("span", "", "·"), el("span", "why", c)))) : null,
    );
  };

  for (const p of plans) {
    const meta = idx[p.player] || {};
    const b = el("button", "", el("span", "", p.display), el("span", "m", `${meta.position || "?"} · ${fmt(meta.minutes, 0)}′`));
    b.dataset.id = p.player;
    b.addEventListener("click", () => {
      history.replaceState(null, "", "#/lab/" + p.player);
      paint(p.player);
    });
    list.append(b);
  }

  out.append(el("div", "section-head", el("span", "t", `${plans.length} pre-generated blocks`),
    el("span", "m", "protocols cite their sources · equipment from the HPX menu")),
    el("div", "lab-grid", list, detail));
  paint(current);
  return out;
}
