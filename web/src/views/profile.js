/* One player — identity, the measured body of work, the public record, the
   price, and the plan. The profile never hides a hole: what the footage could
   not support is listed with its reason. */
import { el, frag, fmt, eur, chip, panel, stat, metricRow, withheldList,
         heatCanvas, sparkline, stripsChart, put } from "../bits.js";

const GROUPS = {
  speed: ["v_max", "v_max_kmh"],
  load: ["obs_minutes", "distance_p90", "hsr_p90", "sprint_p90"],
  cod: ["cod_count_p90", "cod_speed_loss", "cod_deficit", "cod_asymmetry"],
  spatial: ["nn_dist_mean", "approach_speed_p95", "space_gain_p90", "teammate_spread", "pitch_area"],
  gait: ["stride_freq", "stride_len", "contact_ratio", "gait_asymmetry"],
  joint: ["knee_flex_swing", "knee_ext_vel", "hip_ext_vel", "hip_rom", "trunk_lean_accel", "trunk_lean_max"],
};

export async function renderProfile(pid, { data, core }) {
  const { catalogue } = await core();
  const p = await data(`players/${pid}.json`);
  let val = null, plan = null;
  try {
    const v = await data("valuation.json");
    val = (v.players || []).find((r) => r.player === pid);
  } catch { }
  try {
    const t = await data("training.json");
    plan = (t.plans || []).find((r) => r.player === pid);
  } catch { }

  const out = el("div", "");

  /* ------------------------------------------------ header */
  out.append(el("div", "prof-top",
    Object.assign(el("a", "backlink", "← the squad"), { href: "#/squad" }),
  ));
  const chips = el("div", "prof-chips",
    chip(p.team.label, "dim"), chip(p.position || "position unknown", "dim"),
    chip("shirt " + (p.shirt || "—"), "dim"),
    chip("identity · team sheet", "accent"),
  );
  if (p.identity.verification) {
    chips.append(chip(`camera-verified · ${p.identity.verification.median_err_px}px`, "sage"));
  }
  if (!p.name) chips.append(chip("name not on the published sheet", "fail"));

  put(out,
    el("div", "kicker", `${p.team.label} · ${p.position || "?"} · #${p.shirt || "—"}`),
    el("div", "prof-name", p.display),
    p.name_ja ? el("div", "prof-ja", p.name_ja) : null,
    chips,
  );

  /* ------------------------------------------------ left column */
  const plate = el("div", "plate");
  if (p.portrait) {
    const img = el("img");
    img.src = "/store/" + p.portrait; img.alt = p.display;
    plate.append(img, el("span", "slug", "sam 3 cutout · match footage"));
  } else {
    plate.append(el("div", "noimg-why",
      el("div", "no", "#" + (p.shirt || "—")),
      el("div", "why", p.portrait_why || "no verified camera window")));
  }

  const idPanel = panel("identity", chip("measured", "dim"),
    el("div", "kv", el("span", "", "method"), el("span", "why", p.identity.method)),
    p.identity.verification
      ? frag(
        el("div", "kv", el("span", "", "verified windows"), el("b", "", String(p.identity.verification.windows))),
        el("div", "kv", el("span", "", "trajectory error"), el("b", "", fmt(p.identity.verification.median_err_px, 0), el("span", "u", "px median"))),
        el("div", "kv", el("span", "", "detector agreement"), el("b", "", fmt(p.identity.verification.hit_rate * 100, 0), el("span", "u", "%"))))
      : el("div", "kv", el("span", "", "camera check"), el("span", "why", "no verified window yet — identity rests on the team sheet alone")),
    p.identity.note ? el("div", "kv", el("span", "", "note"), el("span", "why", p.identity.note)) : null,
  );

  const pub = p.public;
  const pubKids = [];
  if (pub && pub.found) {
    if (pub.summary) pubKids.push(el("div", "h-sub", pub.summary));
    const f = pub.facts || {};
    const factRow = (k, label, unit) => {
      if (f[k] == null) return null;
      const long = typeof f[k] === "string" && f[k].length > 18;
      return el("div", "kv", el("span", "", label),
        long ? el("span", "why", f[k])
             : el("b", "", String(f[k]), unit ? el("span", "u", unit) : null));
    };
    pubKids.push(factRow("birth_date", "born"), factRow("height_cm", "height", "cm"),
      factRow("weight_kg", "weight", "kg"), factRow("hometown", "hometown"),
      factRow("previous_team", "previous team"));
    if (f.career_note) pubKids.push(el("div", "kv", el("span", "", "career"), el("span", "why", f.career_note)));
    for (const s of pub.sources || []) {
      const a = Object.assign(el("a", "", s.title || s.url), { href: s.url, target: "_blank", rel: "noreferrer" });
      pubKids.push(el("div", "kv", el("span", "", s.kind), el("span", "why", a)));
    }
  } else {
    pubKids.push(el("div", "kv", el("span", "", "public record"),
      el("span", "why", pub?.note || "searched by name and club; nothing that confirms this person — which is itself recorded")));
  }
  const pubPanel = panel("public record", chip(pub && pub.found ? "sourced" : "none found", pub && pub.found ? "accent" : "dim"), ...pubKids);

  const left = el("div", "grid", plate, idPanel, pubPanel);
  left.style.gap = "14px";

  /* ------------------------------------------------ right column */
  const M = p.metrics;
  const g = (key) => catalogue.byKey[key]?.label || key;
  const groupPanel = (title, keys, extra) => {
    const kids = keys.map((k) => M[k] && M[k].v != null ? metricRow(g(k), M[k], p.bands[k]) : null).filter(Boolean);
    if (!kids.length && !extra) return null;
    return panel(title, null, ...kids, extra || null);
  };

  const zones = p.zones_m;
  const zoneCells = el("div", "cells", );
  zoneCells.style.gridTemplateColumns = "repeat(5, minmax(0,1fr))";
  for (const [k, v] of Object.entries(zones)) {
    zoneCells.append(el("div", "", el("div", "ck", k), el("div", "cv", fmt(v / 1000, 2), el("span", "u", "km"))));
  }

  const speedPanel = panel("speed · measured against the vendor channel", chip("measured", "dim"),
    el("div", "stats",
      stat("top speed", M.v_max.v != null ? fmt(M.v_max.v, 2) : null, "m/s"),
      stat("in km/h", M.v_max_kmh.v != null ? fmt(M.v_max_kmh.v, 1) : null, "km/h"),
      stat("minutes", fmt(p.observed_minutes, 0), "min"),
    ),
    el("div", "strip-lab", "speed per second · dashed line = high-speed threshold 5.5 m/s"),
    sparkline(p.speed_series),
  );

  const heatPanel = panel("where the match happened to them", chip("attack →", "dim"),
    heatCanvas(p.heat),
  );

  const runRows = el("div", "");
  const runCols = "44px minmax(0,1fr) 80px 80px";
  const runHead = el("div", "tr tr--h", el("span", "", "half"), el("span", "", "clock"),
    el("span", "", "peak"), el("span", "", "distance"));
  runHead.style.gridTemplateColumns = runCols;
  runRows.append(runHead);
  for (const r of (p.top_runs || []).slice(0, 6)) {
    const row = el("div", "tr");
    row.style.gridTemplateColumns = runCols;
    row.append(el("span", "", r.half), el("b", "", `${Math.floor(r.t0 / 60)}′${String(Math.floor(r.t0 % 60)).padStart(2, "0")}″`),
      el("b", "", fmt(r.v_peak, 2), el("span", "u", "m/s")), el("b", "", fmt(r.dist_m, 0), el("span", "u", "m")));
    runRows.append(row);
  }
  const runsPanel = panel("fastest efforts", chip("measured", "dim"), runRows);

  const ev = p.events;
  let evPanel = null;
  if (ev && ev.passes) {
    const pa = ev.passes;
    evPanel = panel("technical · dataset event log", chip("measured", "dim"),
      el("div", "stats",
        stat("passes", `${fmt(pa.completed?.v, 0)}/${fmt(pa.attempted?.v, 0)}`),
        stat("completion", pa.pct?.v != null ? fmt(pa.pct.v, 0) : null, "%"),
        stat("receives", fmt(ev.receives?.v, 0)),
        stat("intercepts", fmt(ev.intercepts?.v, 0)),
        ev.shots?.v ? stat("shots", fmt(ev.shots.v, 0)) : null,
      ),
      el("div", "kv", el("span", "", "direction"),
        el("b", "", `${fmt(pa.forward?.v, 0)} fwd · ${fmt(pa.backward?.v, 0)} back`)),
      el("div", "kv", el("span", "", "length"),
        el("b", "", `${fmt(pa.short?.v, 0)} short · ${fmt(pa.medium?.v, 0)} med · ${fmt(pa.long?.v, 0)} long`)),
    );
  }

  let bioPanel;
  if (p.biomech_strips) {
    bioPanel = panel("skeleton · rtmpose on a verified window", chip("measured", "dim"),
      el("div", "strip-lab", "joint angles through the window"),
      stripsChart(p.biomech_strips, ["kneeL", "kneeR", "hipL", "hipR", "trunk"]),
      ...GROUPS.gait.concat(GROUPS.joint).map((k) => M[k] && M[k].v != null ? metricRow(g(k), M[k], p.bands[k]) : null).filter(Boolean),
    );
  } else {
    bioPanel = panel("skeleton", chip("pending", "dim"),
      el("div", "kv", el("span", "", "pose window"),
        el("span", "why", "no trajectory-verified pose window has been processed for this player yet")));
  }

  let valPanel = null;
  if (val) {
    const parts = Object.entries(val.index.parts).filter(([, v]) => v.score != null);
    valPanel = panel("as an asset", chip("modelled", "accent"),
      el("div", "stats",
        stat("value", eur(val.value_eur)),
        stat("physical index", fmt(val.index.index, 1), "/100"),
        stat("coverage", fmt(val.coverage * 100, 0), "%"),
        stat("confidence", val.confidence?.level || val.confidence || "—"),
      ),
      ...parts.map(([k, v]) => el("div", "kv", el("span", "", g(k)),
        el("b", "", fmt(v.score, 0), el("span", "u", `× ${v.weight}`)))),
      el("div", "kv", el("span", "", "caveat"), el("span", "why", val.caveat || "an assumption-driven price, every assumption a visible control — see the book")),
    );
  }

  let planPanel = null;
  if (plan) {
    planPanel = panel("training priorities", chip("projected", "accent"),
      ...plan.priorities.map((q) => el("div", "kv",
        el("span", "", q.label),
        el("b", "", q.score != null ? fmt(q.score, 0) : "—", el("span", "u", "/100")))),
      el("div", "kv", el("span", "", "full plan"),
        el("span", "why", Object.assign(el("a", "", "open in the lab →"), { href: "#/lab/" + pid }))),
    );
  }

  const wl = withheldList(M, catalogue);

  const right = el("div", "grid");
  right.style.gap = "14px";
  put(right,
    speedPanel,
    groupPanel("volume · scaled to 90 minutes", GROUPS.load, zoneCells),
    el("div", "grid grid-2", heatPanel, runsPanel),
    el("div", "grid grid-2", groupPanel("change of direction", GROUPS.cod),
      groupPanel("space · relative to the other 21", GROUPS.spatial)),
    evPanel, bioPanel,
    el("div", "grid grid-2", valPanel, planPanel),
    wl ? panel("the ledger of absences", chip("honesty law", "accent"), wl) : null,
  );

  const grid = el("div", "prof-grid", left, right);
  out.append(grid);
  return out;
}
