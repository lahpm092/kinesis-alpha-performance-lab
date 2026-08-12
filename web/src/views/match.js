/* The match — one processed SoccerTrack fixture: who played, what was
   measured, and what this footage cannot support. */
import { el, frag, fmt, chip, panel, stat, pitchSvg } from "../bits.js";

export async function renderMatch(_, { data, core }) {
  const { match, index } = await core();
  const players = await Promise.all(index.map((r) => data(`players/${r.id}.json`)));
  const byId = Object.fromEntries(players.map((p) => [p.id, p]));

  const teams = Object.entries(match.teams); // [id, {label, side, name_native}]
  const totalMin = players.reduce((s, p) => s + (p.observed_minutes || 0), 0);
  const totalKm = players.reduce((s, p) => {
    const d = p.metrics.distance_p90;
    return s + (d.v != null ? d.v * (p.observed_minutes / 90) : 0);
  }, 0) / 1000;
  const fastest = players.reduce((a, p) => {
    const v = p.metrics.v_max?.v;
    return v != null && v > (a.v ?? -1) ? { v, p } : a;
  }, {});
  const passes = players.reduce((s, p) => s + (p.events?.passes?.attempted?.v || 0), 0);
  const turns = players.reduce((s, p) => {
    const c = p.metrics.cod_count_p90?.v;
    return s + (c != null ? Math.round(c * p.observed_minutes / 90) : 0);
  }, 0);

  const head = frag(
    el("div", "kicker", "Field study · one full match, both halves"),
    el("div", "h-title", teams.map(([, t]) => t.label).join("  v  ")),
    el("div", "h-sub",
      "Two intra-club sides of the University of Tsukuba football club, ",
      "under floodlights on a stitched two-camera panorama. Positions are the dataset's own ",
      "25 fps tracker in pitch metres; identity is its team sheet; events are its pass log. ",
      el("em", "", "Nothing on this page is a model's guess."),
    ),
  );

  const statsRow = el("div", "panel", el("div", "stats",
    stat("players tracked", String(players.length)),
    stat("minutes observed", fmt(totalMin, 0), "min"),
    stat("distance covered", fmt(totalKm, 1), "km"),
    stat("fastest player", fastest.v ? fmt(fastest.v * 3.6, 1) : "—", "km/h"),
    stat("passes annotated", fmt(passes, 0)),
    stat("turns detected", fmt(turns, 0)),
  ));

  // mean-position pitch
  const dots = players.map((p) => ({
    avg: p.avg_pos, team: p.side, shirt: p.shirt,
    label: `${p.display} · ${p.position || "?"} · ${fmt(p.observed_minutes, 0)} min`,
    id: p.id,
  }));
  const pitch = panel("mean positions · attack →", chip("measured", "dim"),
    pitchSvg(dots, { onClick: (d) => { location.hash = `#/player/${d.id}`; } }),
    el("div", "kv",
      el("span", "", teams.map(([, t]) => t.label).join(" / ")),
      el("span", "why", "home draws attacking right, away mirrored; click a shirt to open the profile")),
  );

  // team ledgers
  const ledger = (tid, tinfo) => {
    const rows = players
      .filter((p) => p.team.id === tid)
      .sort((a, b) => (parseInt(a.shirt) || 99) - (parseInt(b.shirt) || 99));
    const table = el("div", "");
    const cols = "26px minmax(0,1.6fr) 44px 50px 64px 64px";
    const head = el("div", "tr tr--h", el("span", "", "#"), el("span", "", "player"),
      el("span", "", "pos"), el("span", "", "min"), el("span", "", "v max"), el("span", "", "km/90"));
    head.style.gridTemplateColumns = cols;
    table.append(head);
    for (const p of rows) {
      const r = el("div", "tr is-link");
      r.style.gridTemplateColumns = cols;
      r.append(
        el("b", "", p.shirt || "—"),
        el("span", "name", p.display, p.name_ja ? el("span", "ja", "  " + p.name_ja) : null),
        el("span", "", p.position || "—"),
        el("b", "", fmt(p.observed_minutes, 0)),
        el("b", "", p.metrics.v_max.v != null ? fmt(p.metrics.v_max.v, 2) : "—"),
        el("b", "", p.metrics.distance_p90.v != null ? fmt(p.metrics.distance_p90.v / 1000, 1) : "—"),
      );
      r.addEventListener("click", () => { location.hash = `#/player/${p.id}`; });
      table.append(r);
    }
    return panel(`${tinfo.label} · ${tinfo.name_native}`, chip(tinfo.side, "dim"), table);
  };

  // what the tracker cannot see — the honest panel
  const withheldStory = panel("what this tracker cannot see", chip("withheld, with reasons", "accent"),
    el("div", "h-sub",
      "The Bepro tracker quantises position to roughly a metre at 25 fps. Its noise floor, ",
      "measured while players stand near-still, is ", el("em", "", "3.7 m/s² RMS"), " — above the ",
      "standard effort thresholds. So peak acceleration, braking slopes and force-velocity ",
      "profiles are withheld for every player rather than published inflated. ",
      "Measuring them takes timing gates, LPS tracking or high-speed video — ",
      "the exact instruments the training plans price out."),
    el("div", "kv", el("span", "", "a_peak · d_peak · τ · F0 · V0 · Pmax · d_capacity · accel/90"),
      el("span", "why", "null with the reason on every profile — absence is data")),
    el("div", "kv", el("span", "", "and one identity"),
      el("span", "why", "shirt-number OCR caught the tracker swapping two bodies in an aerial duel — a body tracked as #13 wearing a legible #40; those windows are quarantined and the profile carries the flag")),
  );

  const align = match.align?.["1st"];
  const method = panel("footage ↔ tracker alignment", chip("measured", "dim"),
    el("div", "kv", el("span", "", "time offset, 1st half"),
      el("b", "", `+${fmt(align?.delta_s, 1)}`, el("span", "u", "s"))),
    el("div", "kv", el("span", "", "method"),
      el("span", "why", align?.method || "—")),
    el("div", "kv", el("span", "", "axis orientation"), el("span", "why", "no flips — settled by detector agreement over 13 probe frames")),
  );

  const grid = el("div", "grid grid-2");
  grid.append(ledger(teams[0][0], teams[0][1]), ledger(teams[1][0], teams[1][1]));

  const grid2 = el("div", "grid grid-2");
  grid2.append(withheldStory, method);

  const out = el("div", "");
  out.append(head,
    el("div", "section-head", el("span", "t", "The numbers of the night"), el("span", "m", `${match.dataset} · ${match.license}`)),
    statsRow,
    el("div", "section-head", el("span", "t", "The pitch"), el("span", "m", "mean position per player, both halves pooled")),
    pitch,
    el("div", "section-head", el("span", "t", "Team sheets"), el("span", "m", "identity: dataset team sheet")),
    grid,
    el("div", "section-head", el("span", "t", "The instrument's edge"), el("span", "m", "the honesty law in practice")),
    grid2,
  );
  return out;
}
