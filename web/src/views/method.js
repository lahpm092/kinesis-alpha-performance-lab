/* Method — the rules the product runs on, in the open. */
import { el, frag, chip, panel } from "../bits.js";

export async function renderMethod(_, { core }) {
  const { match, catalogue } = await core();

  const out = el("div", "");
  out.append(
    el("div", "kicker", "How to read every number"),
    el("div", "h-title", "Method"),
    el("div", "h-sub",
      "The product's credibility is a single law: every number says where it came from, ",
      "and a number the footage cannot support is a null with its reason — ",
      el("em", "", "never an estimate, never silently omitted.")),
  );

  const prov = panel("provenance registers", null,
    ...Object.entries(catalogue.provenance).map(([k, v]) =>
      el("div", "kv", el("span", "", chip(k, k === "modelled" ? "accent" : "dim")), el("span", "why", v))),
    el("div", "kv", el("span", "", chip("withheld", "fail")),
      el("span", "why", "outside human plausibility limits or under an observation gate — published as null, raw value kept under `rejected`")),
  );

  const gates = panel("observation gates", chip("design law", "accent"),
    el("div", "kv", el("span", "", "maximum speed"), el("span", "why", "needs 120 s observed — a ceiling, not a sample")),
    el("div", "kv", el("span", "", "per-90 rates"), el("span", "why", "need 300 s — extrapolating 30 s to a match is fiction")),
    el("div", "kv", el("span", "", "cod deficit"), el("span", "why", "needs 8 turns; asymmetry needs 3 per side")),
    el("div", "kv", el("span", "", "derivatives"), el("span", "why", "never taken across a tracking gap longer than 0.5 s")),
  );

  const ident = panel("identity", null,
    el("div", "kv", el("span", "", "names"), el("span", "why", "only from the dataset team sheet or a cited public source — never read by a model, never guessed")),
    el("div", "kv", el("span", "", "bodies"), el("span", "why", "a camera window counts only when the detected person follows the projected tracker trajectory (median error and agreement shown per profile)")),
    el("div", "kv", el("span", "", "shirt numbers"), el("span", "why", "OCR reads the number off the back in every verified frame and checks it against the team sheet — it confirms or flags, it never renames; one tracker identity swap was caught exactly this way and its windows quarantined")),
    el("div", "kv", el("span", "", "kit audit"), el("span", "why", "every biomech/portrait window's boxes are audited against the side's kit colour (fixed by six legible '15' reads on one verified back); windows showing the other side's kit have their media withheld with the reason")),
    el("div", "kv", el("span", "", "faces"), el("span", "why", "no face recognition anywhere; portraits are segmentation cutouts of the match footage itself, and roster photos are matched by the name text printed beside them")),
    el("div", "kv", el("span", "", "public record"), el("span", "why", "web lookups by name + club only; every fact carries its URL; found-nothing is stored as found-nothing")),
    el("div", "kv", el("span", "", "open APIs"), el("span", "why", "Transfermarkt, Wikidata, Wikipedia and the J.League site queried by name + club; a record is accepted only on exact-kanji match with consistent club context")),
  );

  const align1 = match.align?.["1st"];
  const pipe = panel("pipeline", null,
    ...[
      ["roster", "team sheet + event log → store/roster.json"],
      ["kinematics", "25 fps tracker positions → filtered speed, turns, volume, space (store/build/kinematics)"],
      ["events", "pass log → per-player technical counts (store/build/events)"],
      ["scenes", "near-side panorama crops streamed from the source; detector + trajectory verification (store/build/windows)"],
      ["portraits", "SAM 3 cutouts of verified windows (store/media/portraits)"],
      ["numbers", "EasyOCR digit reads of every verified torso crop vs the team sheet (store/build/numbers)"],
      ["biomech 3d", "SAM 3D Body regresses the full MHR rig per frame → 3D joint angles, angular velocities, ground-plane fit (store/build/biomech3d)"],
      ["biomech 2d", "RTMPose-x on the same windows, kept as the cross-model check (store/build/biomech)"],
      ["photos", "archived official-roster photos matched by printed name, hotlinked with citation (store/build/photos)"],
      ["open APIs", "Transfermarkt / Wikidata / Wikipedia records for the players who have them (store/build/public)"],
      ["profiles", "merge everything; absences keep their reasons (store/players)"],
      ["finance", "measured index × stated assumptions → the book (store/valuation.json)"],
      ["training", "measured gaps × cited protocols × owned equipment → the blocks (store/training.json)"],
    ].map(([k, v]) => el("div", "kv", el("span", "", k), el("span", "why", v))),
  );

  const src = panel("source & alignment", null,
    el("div", "kv", el("span", "", "dataset"), el("span", "why", match.dataset + " · " + match.license)),
    el("div", "kv", el("span", "", "teams"), el("span", "why", Object.values(match.teams).map((t) => `${t.label} (${t.name_native})`).join(" · "))),
    el("div", "kv", el("span", "", "footage"), el("span", "why", "3840×1906 @ 25 fps panoramas, one per half, streamed — the repo ships no raw video")),
    align1 ? el("div", "kv", el("span", "", "tracker ↔ video"), el("span", "why",
      `1st half offset +${align1.delta_s}s by ${align1.method}; every extraction window re-fits the offset locally`)) : null,
  );

  const catRows = [];
  for (const m of catalogue.metrics) {
    catRows.push(el("div", "wrow",
      el("span", "k", m.label),
      el("span", "", `${m.key} · ${m.unit || "—"} · ${m.provenance}` +
        (m.limits ? ` · plausible ${m.limits[0]}–${m.limits[1]}` : "") +
        (m.source ? ` · ${m.source}` : "")),
    ));
  }
  const cat = el("details", "withheld", el("summary", "", `the metric catalogue · ${catalogue.metrics.length} entries`));
  cat.append(...catRows);

  const upload = panel("the upload lane · skeleton cleaning", chip("design law", "accent"),
    el("div", "kv", el("span", "", "bring your own match"),
      el("span", "why", "POST /api/upload stages the file under work/uploads; ./klab process runs SAM 3 segmentation, per-body crops and SAM 3D Body in the ML env — the store is written only by pipeline stages")),
    el("div", "kv", el("span", "", "conf gate"),
      el("span", "why", "a 2D joint below 0.35 detector confidence is absent that frame")),
    el("div", "kv", el("span", "", "bone gate"),
      el("span", "why", "a bone stretched past 1.75× its window-median length drops the child joint — a keypoint caught on the wrong body")),
    el("div", "kv", el("span", "", "jump gate"),
      el("span", "why", "a joint moving more than 0.35× torso length per frame gap is dropped — joints do not teleport")),
    el("div", "kv", el("span", "", "gap fill"),
      el("span", "why", "gaps ≤ 3 frames interpolate linearly; longer gaps stay absent")),
    el("div", "kv", el("span", "", "the rule"),
      el("span", "why", "removed joints are absent, not interpolated beyond 3 frames; every clean run publishes its drop counts")),
  );

  out.append(
    el("div", "section-head", el("span", "t", "The law"), el("span", "m", "shared with the KINESIS deck")),
    el("div", "grid grid-2", prov, gates),
    el("div", "section-head", el("span", "t", "Identity & pipeline"), el("span", "m", "")),
    el("div", "grid grid-2", ident, pipe),
    el("div", "section-head", el("span", "t", "Bring your own match"), el("span", "m", "SAM 3 → SAM 3D Body · cleaned by rule")),
    upload,
    el("div", "section-head", el("span", "t", "Source"), el("span", "m", "")),
    src,
    el("div", "panel", cat),
  );
  return out;
}
