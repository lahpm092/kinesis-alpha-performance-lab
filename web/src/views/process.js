/* The pipeline — bring your own match. Upload stages a video on this machine;
   the ML lane segments every player with SAM 3, crops each body and
   reconstructs 3D skeletons with SAM 3D Body. While an upload waits, the
   shipped match shows the same stages end to end. Overlays sit only on
   verified identities; a joint the cleaning rules removed is absent, never
   guessed. */
import { el, frag, fmt, chip, panel, swap } from "../bits.js";

const MEDIA_WHY = "this artifact has not been built — ./klab media builds it";
const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const MONO = "ui-monospace, Menlo, monospace";

/* scene t0 can be measured slightly negative (offset fit artifact): the clock
   clamps the display at 0′00″ but ordering keeps the raw value */
const clock = (s) => {
  const t = Math.max(0, s || 0);
  return `${Math.floor(t / 60)}′${String(Math.floor(t % 60)).padStart(2, "0")}″`;
};

const bytesFmt = (b) => b == null ? "—"
  : b >= 1e9 ? fmt(b / 1e9, 2) + " GB"
  : b >= 1e6 ? fmt(b / 1e6, 1) + " MB" : fmt(b / 1e3, 0) + " KB";

const pendingPanel = (title, ...extra) => panel(title, chip("pending", "dim"),
  el("div", "kv", el("span", "", "artifact"), el("span", "why", MEDIA_WHY)),
  ...extra);

export async function renderProcess(_, { data, core }) {
  const { match, index } = await core();
  const meta = Object.fromEntries(index.map((r) => [r.id, {
    side: match.teams[r.team]?.side || null, shirt: r.shirt, name: r.display,
  }]));

  const out = el("div", "");
  out.append(
    el("div", "kicker", "Bring a match · SAM 3 → SAM 3D Body"),
    el("div", "h-title", "The pipeline"),
    el("div", "h-sub",
      "Upload a match video and the pipeline runs the same lane as the shipped fixture: ",
      "SAM 3 segments every player, each body is cropped and tracked, and SAM 3D Body ",
      "reconstructs a 3D skeleton frame by frame — cleaned by rule, never invented. ",
      el("em", "", "What the models cannot support is withheld, with the reason."),
    ),
  );

  /* ============================================== c — 3D reconstruction
     built first so the upload list and scene ticks can call into it */
  let skelIndex = null;
  try { skelIndex = await data("media/showcase/skel3d/index.json"); } catch { }

  let viewerBlock, loadSkel = null, viewerNode = null;
  if (skelIndex && skelIndex.length) {
    const W = 960, H = 600;
    const cv = el("canvas");
    cv.width = W * 2; cv.height = H * 2;
    const g = cv.getContext("2d");
    g.scale(2, 2);
    const box = el("div", "viewer3d", cv);

    let cur = null;              // {frames, bones, fps, n, grid, scale, clean, t0}
    let fi = 0, playing = !REDUCED, yaw = -0.7, pit = 0.42;
    let dragging = false, lastPointer = 0, acc = 0, lastTs = 0, mounted = false;

    const slider = el("input");
    slider.type = "range"; slider.min = "0"; slider.step = "1"; slider.value = "0";
    const rail = el("div", "scenerail", slider);
    const playBtn = el("button", "fbtn", playing ? "pause" : "play");
    playBtn.addEventListener("click", () => {
      playing = !playing; playBtn.textContent = playing ? "pause" : "play";
    });
    slider.addEventListener("input", () => { fi = +slider.value; });
    const pickLab = el("div", "strip-lab", "—");

    const gridLines = (ground) => {
      /* 1 m grid on the fitted plane, root-centred frame, export in metres */
      if (!ground || !ground.n || !ground.p0) return null;
      let [nx, ny, nz] = ground.n;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      const a = Math.abs(ny) < 0.9 ? [0, 1, 0] : [1, 0, 0];
      let ux = ny * a[2] - nz * a[1], uy = nz * a[0] - nx * a[2], uz = nx * a[1] - ny * a[0];
      const ul = Math.hypot(ux, uy, uz) || 1;
      ux /= ul; uy /= ul; uz /= ul;
      const vx = ny * uz - nz * uy, vy = nz * ux - nx * uz, vz = nx * uy - ny * ux;
      const p0 = ground.p0.map((v) => v * 1000);   // m → mm like the joints
      const R = 4, S = 1000, lines = [];
      for (let i = -R; i <= R; i++) {
        lines.push([
          [p0[0] + ux * i * S - vx * R * S, p0[1] + uy * i * S - vy * R * S, p0[2] + uz * i * S - vz * R * S],
          [p0[0] + ux * i * S + vx * R * S, p0[1] + uy * i * S + vy * R * S, p0[2] + uz * i * S + vz * R * S]]);
        lines.push([
          [p0[0] + vx * i * S - ux * R * S, p0[1] + vy * i * S - uy * R * S, p0[2] + vz * i * S - uz * R * S],
          [p0[0] + vx * i * S + ux * R * S, p0[1] + vy * i * S + uy * R * S, p0[2] + vz * i * S + uz * R * S]]);
      }
      return lines;
    };

    const draw = () => {
      g.fillStyle = "#1D1710";
      g.fillRect(0, 0, W, H);
      if (!cur) {
        g.fillStyle = "rgba(179,163,130,0.9)";
        g.font = "10px " + MONO;
        g.textAlign = "center";
        g.fillText("PICK A WINDOW", W / 2, H / 2);
        g.textAlign = "left";
        return;
      }
      const cy = Math.cos(yaw), sy = Math.sin(yaw);
      const cp = Math.cos(pit), sp = Math.sin(pit);
      const s = cur.scale;
      const px = (p) => {
        const x1 = p[0] * cy + p[2] * sy, z1 = -p[0] * sy + p[2] * cy;
        return [W / 2 + x1 * s, H / 2 + (p[1] * cp - z1 * sp) * s];
      };
      if (cur.grid) {
        g.strokeStyle = "#3A2F1F";
        g.lineWidth = 1;
        g.beginPath();
        for (const [a, b] of cur.grid) {
          const pa = px(a), pb = px(b);
          g.moveTo(pa[0], pa[1]); g.lineTo(pb[0], pb[1]);
        }
        g.stroke();
      }
      const F = cur.frames[fi];
      if (F) {
        g.strokeStyle = "#EFE4CB";
        g.lineWidth = 2;
        g.lineCap = "butt";
        g.beginPath();
        for (const [a, b] of cur.bones) {
          const ja = F[a], jb = F[b];
          if (!ja || !jb) continue;               // a removed joint takes its bones with it
          const pa = px(ja), pb = px(jb);
          g.moveTo(pa[0], pa[1]); g.lineTo(pb[0], pb[1]);
        }
        g.stroke();
        g.fillStyle = "#FFB454";
        for (const j of F) {
          if (!j) continue;
          const p = px(j);
          g.beginPath(); g.arc(p[0], p[1], 2.5, 0, Math.PI * 2); g.fill();
        }
      } else {
        g.fillStyle = "rgba(197,107,74,0.9)";
        g.font = "9px " + MONO;
        g.textAlign = "center";
        g.fillText("FRAME WITHHELD — DROPPED BY THE CLEANING RULES", W / 2, H / 2);
        g.textAlign = "left";
      }
      g.fillStyle = "rgba(179,163,130,0.9)";
      g.font = "10px " + MONO;
      g.fillText(
        `t +${(fi / cur.fps).toFixed(2)}s / ${(cur.n / cur.fps).toFixed(1)}s · ${fmt(cur.fps, 1)} fps · ${fmt(cur.clean?.pct_joints_dropped, 1)}% joints removed`,
        10, H - 10);
    };

    const step = (ts) => {
      if (cv.isConnected) mounted = true;       // first frames may precede mount
      else if (mounted) return;                 // view swapped out — stop the loop
      const dt = lastTs ? Math.min((ts - lastTs) / 1000, 0.1) : 0;
      lastTs = ts;
      if (cur) {
        if (playing) {
          acc += dt * cur.fps;
          if (acc >= 1) {
            fi = (fi + Math.floor(acc)) % cur.n;
            acc -= Math.floor(acc);
            slider.value = String(fi);
          }
        }
        if (!REDUCED && !dragging && ts - lastPointer > 2500) yaw += dt * 0.12;
      }
      draw();
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);

    cv.addEventListener("pointerdown", (e) => {
      dragging = true; lastPointer = performance.now();
      cv.setPointerCapture(e.pointerId);
    });
    cv.addEventListener("pointermove", (e) => {
      lastPointer = performance.now();
      if (!dragging) return;
      yaw += e.movementX * 0.008;
      pit = Math.max(-1.2, Math.min(1.2, pit + e.movementY * 0.008));
    });
    cv.addEventListener("pointerup", () => { dragging = false; });
    cv.addEventListener("pointercancel", () => { dragging = false; });

    const alignUp = (d) => {
      /* re-reference display space to the fitted pitch: the RANSAC ground
         normal becomes straight up, so the skeleton stands relative to the
         pitch instead of the ~12deg-tilted camera. Pure display transform of
         measured data; no ground plane -> camera space unchanged. */
      const g0 = d.ground;
      if (!g0 || !g0.n || !g0.p0) return d;
      let [nx, ny, nz] = g0.n;
      const nl = Math.hypot(nx, ny, nz) || 1;
      nx /= nl; ny /= nl; nz /= nl;
      const p0 = g0.p0.map((v) => v * 1000);
      if (-(p0[0] * nx + p0[1] * ny + p0[2] * nz) < 0) { nx = -nx; ny = -ny; nz = -nz; }
      const c = -ny;                       // cos to display up (0,-1,0): y is down
      let ax = -nz, ay = 0, az = nx;       // n x up
      const al = Math.hypot(ax, ay, az);
      if (al < 1e-6) return d;
      ax /= al; ay /= al; az /= al;
      const s = al;
      const rot = (p) => {
        const [x, y, z] = p;
        const dd = ax * x + ay * y + az * z;
        return [x * c + (ay * z - az * y) * s + ax * dd * (1 - c),
                y * c + (az * x - ax * z) * s + ay * dd * (1 - c),
                z * c + (ax * y - ay * x) * s + az * dd * (1 - c)];
      };
      return {
        ...d,
        frames: d.frames.map((F) => F && F.map((j) => j && rot(j))),
        ground: { ...g0, n: [0, -1, 0], p0: rot(p0).map((v) => v / 1000) },
      };
    };

    loadSkel = async (file, label) => {
      try {
        const d = alignUp(await data(file));
        let maxR = 600;
        for (const F of d.frames) {
          if (!F) continue;
          for (const j of F) {
            if (!j) continue;
            const r = Math.max(Math.abs(j[0]), Math.abs(j[1]), Math.abs(j[2]));
            if (r > maxR) maxR = r;
          }
        }
        cur = {
          frames: d.frames, bones: d.bones, fps: d.fps || 25, n: d.n,
          grid: gridLines(d.ground), clean: d.clean,
          scale: (H * 0.40) / maxR,
        };
        fi = 0; acc = 0;
        slider.max = String(d.n - 1); slider.value = "0";
        rail.querySelectorAll(".tick").forEach((t) => t.remove());
        d.frames.forEach((F, i) => {
          if (F != null) return;
          const t = el("span", "tick tick--fail");
          t.style.left = ((i / Math.max(d.n - 1, 1)) * 100).toFixed(2) + "%";
          rail.append(t);
        });
        pickLab.textContent = label + (d.ground
          ? ` · ground plane ${Math.round(d.ground.inlier_frac * 100)}% inliers`
          : " · no ground plane fitted");
      } catch (e) {
        cur = null;
        pickLab.textContent = "this reconstruction is missing — " + e.message;
      }
    };

    /* picker table */
    const cols = "36px minmax(0,1.5fr) 44px 64px 74px";
    const pickRows = el("div", "");
    const pickHead = el("div", "tr tr--h", el("span", "", "#"), el("span", "", "player"),
      el("span", "", "half"), el("span", "", "window"), el("span", "", "v peak"));
    pickHead.style.gridTemplateColumns = cols;
    pickRows.append(pickHead);
    let selRow = null;
    for (const r of skelIndex) {
      const row = el("div", "tr is-link");
      row.style.gridTemplateColumns = cols;
      row.append(
        el("b", "", r.shirt || "—"),
        el("span", "name", r.name || r.pid),
        el("span", "", r.half),
        el("b", "", fmt(r.seconds, 0), el("span", "u", "s")),
        el("b", "", r.v_peak != null ? fmt(r.v_peak, 2) : "—", el("span", "u", "m/s")),
      );
      row.addEventListener("click", () => {
        if (selRow) selRow.classList.remove("is-sel");
        selRow = row; row.classList.add("is-sel");
        loadSkel(r.file, `#${r.shirt || "—"} ${r.name || r.pid} · ${r.half} half · ${r.side}`);
      });
      pickRows.append(row);
    }
    const first = skelIndex[0];
    selRow = pickRows.children[1];
    selRow.classList.add("is-sel");
    loadSkel(first.file, `#${first.shirt || "—"} ${first.name || first.pid} · ${first.half} half · ${first.side}`);

    const viewerPanel = panel("the reconstruction",
      frag(chip("measured · 3d", "dim"), chip(`${skelIndex.length} windows`, "dim")),
      pickLab, box,
      el("div", "timerow", playBtn, rail),
      el("div", "kv", el("span", "", "drag to orbit"),
        el("span", "why", "monocular depth is model-inferred; angular velocities at 25 fps are floor estimates; a red tick is a frame the cleaning rules withheld")),
    );
    const grid = el("div", "grid grid-side");
    grid.append(panel("published windows", chip("kit-audit survivors only", "dim"), pickRows), viewerPanel);
    viewerBlock = grid;
    viewerNode = viewerPanel;
  } else {
    viewerBlock = pendingPanel("the reconstruction");
  }

  /* ============================================== b — scene overlays */
  let scenes = null;
  try { scenes = (await data("media/showcase/scenes.json")).scenes || null; } catch { }

  let sceneBlock, selectScene = null;
  if (scenes && scenes.length) {
    const video = el("video", "scenevid");
    video.controls = true; video.playsInline = true; video.loop = true;
    video.preload = "metadata";
    const capTop = el("div", "strip-lab", "—");
    const capWhy = el("div", "kv", el("span", "", "overlays"),
      el("span", "why", "masks drawn only on trajectory-verified identities; joints removed by the cleaning rules are absent, not guessed"));

    const cols = "minmax(0,1.2fr) 64px 70px 50px 64px";
    const rows = el("div", "");
    const head = el("div", "tr tr--h", el("span", "", "scene"), el("span", "", "clock"),
      el("span", "", "verified"), el("span", "", "fps"), el("span", "", "length"));
    head.style.gridTemplateColumns = cols;
    rows.append(head);
    let selRow = null;
    const select = (s, row) => {
      if (selRow) selRow.classList.remove("is-sel");
      selRow = row || selRow;
      if (selRow) selRow.classList.add("is-sel");
      video.src = "/store/" + s.video;
      capTop.textContent =
        `${s.name} · ${s.half} half ${clock(s.t0)} · ${s.players.length} verified identities · sam 3 masks + rtmpose skeletons`;
    };
    scenes.forEach((s, i) => {
      const row = el("div", "tr is-link");
      row.style.gridTemplateColumns = cols;
      row.append(
        el("span", "name", s.name),
        el("b", "", clock(s.t0)),
        el("b", "", String(s.players.length), el("span", "u", "players")),
        el("b", "", fmt(s.fps, 1)),
        el("b", "", fmt(s.dur_s, 0), el("span", "u", "s")),
      );
      row.addEventListener("click", () => select(s, row));
      rows.append(row);
      if (i === 0) select(s, row);
    });
    const playerPanel = panel("the footage, annotated",
      frag(chip("measured", "dim"), chip(`${scenes.length} scenes`, "dim")),
      capTop, video, capWhy);
    selectScene = (name) => {
      const i = scenes.findIndex((s) => s.name === name);
      if (i < 0) return;
      select(scenes[i], rows.children[i + 1]);
      playerPanel.scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "center" });
    };
    const grid = el("div", "grid grid-side");
    grid.append(panel("scenes", chip("verified identities only", "dim"), rows), playerPanel);
    sceneBlock = grid;
  } else {
    sceneBlock = pendingPanel("segmentation and pose overlays");
  }

  /* ============================================== a — the whole match */
  const pos = {};
  try { pos["1st"] = await data("media/showcase/positions_1st.json"); } catch { }
  try { pos["2nd"] = await data("media/showcase/positions_2nd.json"); } catch { }
  const halvesAvail = Object.keys(pos);

  const monoA = el("span", "m", "tracker positions · 1 Hz");
  const headA = el("div", "section-head", el("span", "t", "The whole match"), monoA);

  let pitchBlock;
  if (halvesAvail.length) {
    const PW = 105, PH = 68, S = 7;
    const W = PW * S, H = PH * S;
    const cv = el("canvas", "pitchanim");
    cv.width = W * 2; cv.height = H * 2;
    const g = cv.getContext("2d");
    g.scale(2, 2);

    let half = halvesAvail[0];
    let entries = [];                     // [series, side] with a known team side
    let ph = 0, playing = !REDUCED, speed = 10, lastTs = 0, mounted = false;

    const slider = el("input");
    slider.type = "range"; slider.min = "0"; slider.step = "any"; slider.value = "0";
    slider.addEventListener("input", () => { ph = +slider.value; });
    const rail = el("div", "scenerail", slider);

    const buildTicks = () => {
      rail.querySelectorAll(".tick").forEach((t) => t.remove());
      if (!scenes || !selectScene) return;   // no scenes.json — no ticks
      const P = pos[half];
      for (const s of scenes) {
        if (s.half !== half) continue;
        const t = el("span", "tick");
        t.style.left =
          (Math.max(0, Math.min(1, (s.t0 - P.t0) / Math.max(P.n - 1, 1))) * 100).toFixed(2) + "%";
        t.title = `${s.name} · ${clock(s.t0)}`;
        t.addEventListener("click", () => selectScene(s.name));
        rail.append(t);
      }
    };

    const setHalf = (h) => {
      half = h;
      const P = pos[h];
      entries = Object.entries(P.players)
        .map(([pid, series]) => [series, meta[pid]?.side])
        .filter(([, side]) => side);
      ph = 0;
      slider.max = String(P.n - 1);
      slider.value = "0";
      halfBtns.forEach((b) => b.classList.toggle("is-on", b.textContent === h));
      buildTicks();
    };

    const lerp = (s, i, f) => {
      const a = s[i], b = s[i + 1];
      if (a && b) return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
      return a || null;                    // a gap stays a gap — no dot invented
    };

    const draw = () => {
      const P = pos[half];
      g.fillStyle = "#14100A";
      g.fillRect(0, 0, W, H);
      g.strokeStyle = "rgba(179,163,130,0.35)";
      g.lineWidth = 1;
      g.strokeRect(0.5, 0.5, W - 1, H - 1);
      g.beginPath(); g.moveTo(W / 2 + 0.5, 0); g.lineTo(W / 2 + 0.5, H); g.stroke();
      g.beginPath(); g.arc(W / 2, H / 2, 9.15 * S, 0, Math.PI * 2); g.stroke();
      const bx = 16.5 * S, by = 40.32 * S;
      g.strokeRect(0.5, (H - by) / 2 + 0.5, bx, by);
      g.strokeRect(W - bx - 0.5, (H - by) / 2 + 0.5, bx, by);

      const i = Math.min(Math.floor(ph), P.n - 1), f = ph - i;
      for (const [series, side] of entries) {
        const v = lerp(series, i, f);
        if (!v) continue;
        /* decimetres → metres; away attack-normalised like avg_pos → mirror,
           exactly as pitchSvg does */
        let x = v[0] / 10, y = v[1] / 10;
        if (side === "away") { x = PW - x; y = PH - y; }
        g.fillStyle = side === "home" ? "#EFE6D2" : "#7C8B96";
        g.beginPath(); g.arc(x * S, y * S, 4.5, 0, Math.PI * 2); g.fill();
      }
      const bv = lerp(P.ball, i, f);       // ball is exported in the home frame
      if (bv) {
        g.fillStyle = "#FFB454";
        g.beginPath(); g.arc((bv[0] / 10) * S, (bv[1] / 10) * S, 3, 0, Math.PI * 2); g.fill();
      }
      g.fillStyle = "rgba(179,163,130,0.9)";
      g.font = "10px " + MONO;
      g.textAlign = "right";
      g.fillText(`${half.toUpperCase()} ${clock(P.t0 + ph)}`, W - 10, 16);
      g.textAlign = "left";
    };

    const step = (ts) => {
      if (cv.isConnected) mounted = true;   // first frames may precede mount
      else if (mounted) return;             // view swapped out — stop the loop
      const dt = lastTs ? Math.min((ts - lastTs) / 1000, 0.1) : 0;
      lastTs = ts;
      if (playing) {
        ph += dt * speed;
        if (ph >= pos[half].n - 1) ph = 0;
        slider.value = String(ph);
      }
      draw();
      requestAnimationFrame(step);
    };

    const playBtn = el("button", "fbtn", playing ? "pause" : "play");
    playBtn.addEventListener("click", () => {
      playing = !playing; playBtn.textContent = playing ? "pause" : "play";
    });
    const speeds = [1, 10, 30];
    const spBtn = el("button", "fbtn", "×10");
    spBtn.title = "playback speed against the match clock";
    spBtn.addEventListener("click", () => {
      speed = speeds[(speeds.indexOf(speed) + 1) % speeds.length];
      spBtn.textContent = "×" + speed;
    });
    const halfBtns = halvesAvail.map((h) => {
      const b = el("button", "fbtn", h);
      b.addEventListener("click", () => setHalf(h));
      return b;
    });
    setHalf(half);
    requestAnimationFrame(step);

    pitchBlock = panel("both teams, every second", chip("measured", "dim"),
      cv,
      el("div", "timerow", playBtn, ...halfBtns, spBtn, rail),
      el("div", "kv",
        el("span", "", Object.values(match.teams).map((t) => t.label).join(" / ")),
        el("span", "why", "dataset tracker at 1 Hz, interpolated for display; home attacks right, away mirrored — the same frame as the mean-position pitch; ball amber, absent when out of play"
          + (scenes ? "; amber ticks on the rail are the annotated scenes" : ""))),
    );
  } else {
    pitchBlock = pendingPanel("both teams, every second");
  }

  /* ============================================== upload panel */
  const fileInput = el("input");
  fileInput.type = "file";
  fileInput.accept = "video/*,.mkv";
  fileInput.style.display = "none";
  const dz = el("div", "dropzone", "drop a match video — or click to choose", fileInput);
  const barI = el("i");
  const bar = el("div", "upbar", barI);
  const upStatus = el("div", "");

  const queueBody = el("div", "");
  const refreshUploads = async () => {
    try {
      const r = await fetch("/api/uploads");
      if (!r.ok) throw new Error("http " + r.status);
      const { queue = [], processed = [] } = await r.json();
      const kids = [];
      if (queue.length) {
        const cols = "minmax(0,1.3fr) 70px 56px 64px 72px";
        const h = el("div", "tr tr--h", el("span", "", "staged"), el("span", "", "size"),
          el("span", "", "format"), el("span", "", "length"), el("span", "", "status"));
        h.style.gridTemplateColumns = cols;
        kids.push(h);
        for (const q of queue) {
          const row = el("div", "tr");
          row.style.gridTemplateColumns = cols;
          row.append(
            el("span", "name", q.name),
            el("b", "", bytesFmt(q.bytes)),
            el("span", "", q.container || "—"),
            el("b", "", q.duration_s != null ? clock(q.duration_s) : "—"),
            el("span", "", chip(q.status || "staged", "dim")),
          );
          kids.push(row);
        }
      } else {
        kids.push(el("div", "kv", el("span", "", "staged"),
          el("span", "why", "nothing waiting — a staged file lives in work/uploads, never in the store")));
      }
      if (processed.length) {
        kids.push(el("div", "rule"));
        for (const id of processed) {
          let res = null;
          try { res = await data(`uploads/${id}/result.json`); } catch { }
          if (!res) {
            kids.push(el("div", "kv", el("span", "", id),
              el("span", "why", "processed, but its result.json is missing from the store")));
            continue;
          }
          kids.push(el("div", "kv", el("span", "", id),
            el("b", "", String(res.n_tracks), el("span", "u", "tracks"))));
          for (const t of res.tracks || []) {
            const link = el("span", "why",
              `track ${t.k} · ${fmt(t.seconds, 0)} s — open in the 3D viewer →`);
            const row = el("div", "kv is-link", el("span", "", ""), link);
            row.style.cursor = "pointer";
            row.addEventListener("click", () => {
              if (!loadSkel) return;
              loadSkel(t.skel3d || `uploads/${id}/skel3d/track${t.k}.json`,
                `upload ${id} · track ${t.k} — no identity, monocular, unverified`);
              if (viewerNode) viewerNode.scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "center" });
            });
            kids.push(row);
          }
        }
      }
      swap(queueBody, ...kids);
    } catch {
      swap(queueBody, el("div", "kv", el("span", "", "queue"),
        el("span", "why", "the queue is served by the lab server — ./klab serve")));
    }
  };
  refreshUploads();

  let uploading = false;
  const send = (file) => {
    if (!file || uploading) return;
    uploading = true;
    barI.style.width = "0%";
    swap(upStatus, el("div", "kv", el("span", "", "uploading"),
      el("span", "why", `${file.name} · ${bytesFmt(file.size)} — the file goes to work/uploads on this machine, nowhere else`)));
    const fd = new FormData();
    fd.append("video", file, file.name);
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/upload");
    xhr.upload.addEventListener("progress", (e) => {
      if (e.lengthComputable) barI.style.width = ((e.loaded / e.total) * 100).toFixed(1) + "%";
    });
    xhr.addEventListener("error", () => {
      uploading = false;
      swap(upStatus, el("div", "kv", el("span", "", "failed"),
        el("span", "why", "the upload did not reach the server — is ./klab serve running?")));
    });
    xhr.addEventListener("load", () => {
      uploading = false;
      let j = null;
      try { j = JSON.parse(xhr.responseText); } catch { }
      if (xhr.status !== 200 || !j || !j.ok) {
        barI.style.width = "0%";
        swap(upStatus, el("div", "kv", el("span", "", "rejected"),
          el("span", "why", (j && j.error) || `server said ${xhr.status}`)));
        return;
      }
      barI.style.width = "100%";
      const e = j.entry;
      swap(upStatus,
        el("div", "kv", el("span", "", "file"), el("b", "", e.name)),
        el("div", "kv", el("span", "", "size"), el("b", "", bytesFmt(e.bytes))),
        el("div", "kv", el("span", "", "container"),
          el("b", "", e.container || "—", e.codec ? el("span", "u", e.codec) : null)),
        el("div", "kv", el("span", "", "duration"),
          el("b", "", e.duration_s != null ? clock(e.duration_s) : "—")),
        el("div", "kv", el("span", "", "status"), el("span", "", chip(e.status, "dim"))),
        el("div", "kv", el("span", "", "next"),
          el("span", "why", "processing runs in the ML env — " + (j.next || "./klab process"))),
      );
      refreshUploads();
      monoA.textContent = "while your match waits — the shipped match, end to end";
      headA.scrollIntoView({ behavior: REDUCED ? "auto" : "smooth" });
    });
    xhr.send(fd);
  };

  dz.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("click", (e) => e.stopPropagation()); // its own click bubbling to dz would recurse
  fileInput.addEventListener("change", () => { send(fileInput.files[0]); fileInput.value = ""; });
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("is-drag"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("is-drag"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("is-drag");
    send(e.dataTransfer.files && e.dataTransfer.files[0]);
  });

  const uploadPanel = panel("stage a video", chip("local only", "dim"),
    dz, bar, upStatus,
    el("div", "kv", el("span", "", "what happens"),
      el("span", "why", "the server stages the file and probes it; segmentation and 3D run offline via ./klab process — the store is written only by pipeline stages")),
  );
  const queuePanel = panel("staged · processed", chip("work/uploads", "dim"), queueBody);

  /* ============================================== assembly */
  const upGrid = el("div", "grid grid-2", uploadPanel, queuePanel);
  out.append(
    el("div", "section-head", el("span", "t", "Bring your own match"),
      el("span", "m", "mp4 · mov · mkv — stays on this machine")),
    upGrid,
    headA,
    pitchBlock,
    el("div", "section-head", el("span", "t", "Segmentation and pose, on footage"),
      el("span", "m", "SAM 3 masklets · RTMPose · verified identities only")),
    sceneBlock,
    el("div", "section-head", el("span", "t", "3D reconstruction"),
      el("span", "m", "SAM 3D Body · MHR rig · monocular")),
    viewerBlock,
  );
  return out;
}
