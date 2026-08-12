/* Shared atoms. The rendering law: numbers are serif with tabular figures,
   labels are mono uppercase tracked, null renders as an em dash with its
   reason, never as NaN and never as zero. */

export function el(tag, cls, ...kids) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  for (const k of kids) {
    if (k == null) continue;
    n.append(k.nodeType ? k : document.createTextNode(String(k)));
  }
  return n;
}

export function frag(...kids) {
  const f = document.createDocumentFragment();
  for (const k of kids) if (k != null) f.append(k);
  return f;
}

/** Element.append(null) prints the string "null"; route every direct append
    through this instead. */
export function put(parent, ...kids) {
  for (const k of kids) if (k != null) parent.append(k);
  return parent;
}

export function swap(parent, ...kids) {
  parent.replaceChildren();
  return put(parent, ...kids);
}

export const NBSP = " ";

export function fmt(v, digits = 1) {
  if (v == null || Number.isNaN(v)) return "—";
  const n = Number(v);
  if (Math.abs(n) >= 10000) return n.toLocaleString("en-US", { maximumFractionDigits: 0 });
  return n.toLocaleString("en-US", { minimumFractionDigits: 0, maximumFractionDigits: digits });
}

export function eur(v) {
  if (v == null) return "—";
  return "€" + Math.round(v).toLocaleString("en-US");
}

export function chip(text, kind = "") {
  return el("span", "chip" + (kind ? " chip--" + kind : ""), text);
}

export function panel(title, right, ...kids) {
  const h = el("div", "panel-h", el("span", "", title));
  if (right) h.append(right.nodeType ? right : el("span", "", right));
  return el("div", "panel", h, ...kids);
}

export function stat(k, v, u) {
  const val = el("span", "v", v == null ? "—" : v);
  if (u && v != null) val.append(el("span", "u", u));
  return el("div", "stat", val, el("span", "k", k));
}

export function bandMark(band) {
  if (!band) return null;
  const b = el("span", "band is-" + band, el("i"));
  b.title = band + " against the population reference";
  return b;
}

/** one {v,u,p,n} metric as a kv row; null value renders the dash (reason goes
    to the withheld list, not here) */
export function metricRow(label, m, band) {
  const row = el("div", "kv", el("span", "", label));
  const b = el("b");
  if (m && m.v != null) {
    b.append(fmt(m.v, Math.abs(m.v) < 10 ? 2 : 1), el("span", "u", m.u || ""));
  } else {
    b.append("—");
  }
  const right = el("span", "", b);
  const bm = bandMark(band);
  if (bm) right.append(bm);
  if (m && m.p && m.v != null) right.append(el("span", "ptag" + (m.p === "modelled" ? " is-modelled" : ""), m.p));
  row.append(right);
  return row;
}

export function withheldList(metrics, catalogue) {
  const rows = [];
  for (const [k, m] of Object.entries(metrics)) {
    if (m.v == null && m.n) {
      const label = catalogue?.byKey?.[k]?.label || k;
      rows.push(el("div", "wrow", el("span", "k", label), el("span", "", m.n)));
    }
  }
  if (!rows.length) return null;
  const d = el("details", "withheld", el("summary", "", `withheld, and why · ${rows.length}`));
  d.append(...rows);
  return d;
}

/* ---------------------------------------------------------------- canvas */

export function heatCanvas(heat, opts = {}) {
  const c = el("canvas", "heat");
  const NX = heat[0].length, NY = heat.length;
  const S = opts.scale || 26;
  c.width = NX * S; c.height = NY * S;
  const g = c.getContext("2d");
  g.fillStyle = "#14100A";
  g.fillRect(0, 0, c.width, c.height);
  for (let y = 0; y < NY; y++) {
    for (let x = 0; x < NX; x++) {
      const w = Math.pow(heat[y][x], 0.55);
      if (w <= 0.02) continue;
      g.fillStyle = `rgba(255, 180, 84, ${(0.06 + 0.72 * w).toFixed(3)})`;
      g.fillRect(x * S + 1, y * S + 1, S - 2, S - 2);
    }
  }
  // pitch lines over the grid
  g.strokeStyle = "rgba(179,163,130,0.4)";
  g.lineWidth = 1;
  g.strokeRect(0.5, 0.5, c.width - 1, c.height - 1);
  g.beginPath(); g.moveTo(c.width / 2 + 0.5, 0); g.lineTo(c.width / 2 + 0.5, c.height); g.stroke();
  g.beginPath(); g.arc(c.width / 2, c.height / 2, c.height * 0.13, 0, Math.PI * 2); g.stroke();
  const bx = c.width * (16.5 / 105), by = c.height * (40.3 / 68);
  g.strokeRect(0.5, (c.height - by) / 2 + 0.5, bx, by);
  g.strokeRect(c.width - bx - 0.5, (c.height - by) / 2 + 0.5, bx, by);
  return c;
}

export function sparkline(series, opts = {}) {
  const c = el("canvas", "spark");
  const W = opts.w || 640, H = opts.h || 72;
  c.width = W * 2; c.height = H * 2;
  c.style.height = H + "px";
  const g = c.getContext("2d");
  g.scale(2, 2);
  const halves = Object.entries(series);
  const total = halves.reduce((s, [, v]) => s + v.length, 0);
  if (!total) return c;
  const vmax = Math.max(4, ...halves.flatMap(([, v]) => v));
  let x0 = 0;
  g.fillStyle = "rgba(179,163,130,0.16)";
  for (const [name, v] of halves) {
    const w = (v.length / total) * (W - 6);
    // HSR band line
    g.strokeStyle = "rgba(179,163,130,0.35)";
    g.setLineDash([2, 3]);
    const yh = H - 12 - (5.5 / vmax) * (H - 22);
    g.beginPath(); g.moveTo(x0, yh); g.lineTo(x0 + w, yh); g.stroke();
    g.setLineDash([]);
    g.strokeStyle = "#E89B3E";
    g.lineWidth = 0.8;
    g.beginPath();
    v.forEach((s, i) => {
      const x = x0 + (i / Math.max(v.length - 1, 1)) * w;
      const y = H - 12 - (Math.min(s, vmax) / vmax) * (H - 22);
      i ? g.lineTo(x, y) : g.moveTo(x, y);
    });
    g.stroke();
    g.fillStyle = "rgba(179,163,130,0.9)";
    g.font = "8px ui-monospace, Menlo, monospace";
    g.fillText(name.toUpperCase(), x0 + 2, H - 2);
    g.fillStyle = "rgba(179,163,130,0.16)";
    x0 += w + 6;
  }
  return c;
}

export function stripsChart(strips, keys, opts = {}) {
  const c = el("canvas", "spark");
  const W = opts.w || 640, H = opts.h || 120;
  c.width = W * 2; c.height = H * 2;
  c.style.height = H + "px";
  const g = c.getContext("2d");
  g.scale(2, 2);
  const colors = { kneeL: "#FFB454", kneeR: "#E89B3E", hipL: "#B3A382", hipR: "#8A7D63", trunk: "#7FB98A" };
  const t = strips.t || [];
  if (!t.length) return c;
  let lo = 1e9, hi = -1e9;
  for (const k of keys) for (const v of strips[k] || []) { if (v != null) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }
  if (hi <= lo) return c;
  g.strokeStyle = "rgba(58,47,31,1)";
  g.strokeRect(0.5, 0.5, W - 1, H - 15);
  for (const k of keys) {
    const v = strips[k] || [];
    g.strokeStyle = colors[k] || "#B3A382";
    g.lineWidth = 0.9;
    g.beginPath();
    let started = false;
    v.forEach((val, i) => {
      if (val == null) { started = false; return; }
      const x = (i / Math.max(v.length - 1, 1)) * (W - 2) + 1;
      const y = (H - 18) - ((val - lo) / (hi - lo)) * (H - 24) + 3;
      started ? g.lineTo(x, y) : g.moveTo(x, y);
      started = true;
    });
    g.stroke();
  }
  g.fillStyle = "rgba(179,163,130,0.9)";
  g.font = "8px ui-monospace, Menlo, monospace";
  g.fillText(`${Math.round(lo)}–${Math.round(hi)} deg · ${(t[t.length - 1] - t[0]).toFixed(1)} s`, 3, H - 4);
  let x = 90;
  for (const k of keys) {
    g.fillStyle = colors[k] || "#B3A382";
    g.fillRect(x, H - 10, 7, 2);
    g.fillStyle = "rgba(179,163,130,0.9)";
    g.fillText(k, x + 10, H - 4);
    x += 12 + 8 + k.length * 5;
  }
  return c;
}

/* full-pitch SVG with both teams' mean positions (display frame: home attacks
   right, so home avg_pos (attack-normalised to +x) is drawn as-is and away is
   mirrored) */
export function pitchSvg(players, opts = {}) {
  const W = 105, H = 68, S = 7;
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `-2 -2 ${W * S + 4} ${H * S + 4}`);
  const line = (d) => { const p = document.createElementNS(ns, "path"); p.setAttribute("d", d); p.setAttribute("class", "pitch-line"); svg.append(p); };
  line(`M0 0 H${W * S} V${H * S} H0 Z`);
  line(`M${W * S / 2} 0 V${H * S}`);
  const circ = document.createElementNS(ns, "circle");
  circ.setAttribute("cx", W * S / 2); circ.setAttribute("cy", H * S / 2); circ.setAttribute("r", 9.15 * S);
  circ.setAttribute("class", "pitch-line"); svg.append(circ);
  const box = (x0) => line(`M${x0} ${(H / 2 - 20.16) * S} H${x0 === 0 ? 16.5 * S : (W - 16.5) * S} V${(H / 2 + 20.16) * S} H${x0} Z`);
  box(0); box(W * S);
  for (const p of players) {
    if (!p.avg) continue;
    const flip = p.team === "away";
    const x = (flip ? W - p.avg[0] : p.avg[0]) * S;
    const y = (flip ? H - p.avg[1] : p.avg[1]) * S;
    const g = document.createElementNS(ns, "g");
    g.setAttribute("transform", `translate(${x} ${y})`);
    const c = document.createElementNS(ns, "circle");
    c.setAttribute("r", 9);
    c.setAttribute("class", p.team === "home" ? "pitch-dot-a" : "pitch-dot-b");
    const t = document.createElementNS(ns, "text");
    t.setAttribute("class", "pitch-no");
    t.setAttribute("dy", "2.6");
    t.textContent = p.shirt || "";
    g.append(c, t);
    if (opts.onClick) { g.style.cursor = "pointer"; g.addEventListener("click", () => opts.onClick(p)); }
    const title = document.createElementNS(ns, "title");
    title.textContent = p.label || "";
    g.append(title);
    svg.append(g);
  }
  return el("div", "pitch-wrap", svg);
}
