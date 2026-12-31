// The drawing tools: wall, door, window, fixture, dimension, measure and erase.
// Loaded after edit.js and shares its globals. Like there, everything is in mm with y up until it is drawn or sent.
//
// Each tool in TOOLS has: at(p, free), what a click at p would do, as an object that the others get back; paint(g, ghost), the
// preview; click(ghost); and hint(ghost). A length that is being typed is part of at(): the preview shows it, and Enter is a click.
"use strict";

let ghost = null;          // what a click would do now
let mouse = null;          // {p, free}: where the pointer was last, in mm, and whether Shift was held
let flipped = false;       // Space: hinge on the other side, or the fixture turned
let lenbox = null;         // the box a length is typed in

const OPENING_CHOICES = { door: ["door", "sliding_door", "garage_door", "opening"], window: ["window"] };
const FIXTURE_SIZES = { wardrobe_row: [1800, 600], counter: [2400, 600], appliance_row: [1200, 600], stair: [2600, 900], chimney: [600, 600], sanitary: [600, 600] };
toolCfg.fixSizes = FIXTURE_SIZES;
const COLORS = { new: "var(--accent)", bad: "#dc2626", guide: "#7c3aed" };
const JOIN = 150;          // mm; the server joins a wall's end to a wall this near, see _fit_end() in plan_edit.py

const level = (w) => w.way !== "a";
const typedMm = () => lenbox ? lengthMm(lenbox.value) : null;
const lineAt = (w, c, lo, hi) => [at(w, lo, c), at(w, hi, c)];

// ---------- where a wall starts and ends ----------
function crossingWalls(i, c) {  // walls that a wall along i with its centre at c can meet
  return job.items.walls.filter(o => level(o) && along(o) !== i && band(o).lo - JOIN <= c && c <= band(o).hi + JOIN);
}

function wallNodes() {  // the middle of every corner, and the loose ends
  return job.items.walls.flatMap(w => [w.a, w.b].map((p, n) => {
    const other = level(w) && w.joints[n] && wallOf(w.joints[n].wall);
    return other && level(other) ? at(w, band(other).c, band(w).c) : p;
  }));
}

function nearestNode(p, nodes, within = 10) {
  let best = null, near = reach(within);
  for (const q of nodes) { const d = Math.hypot(...minus(p, q)); if (d < near) { near = d; best = q; } }
  return best;
}

function wallUnder(p, screenPx) {
  let best = null, near = reach(screenPx);
  for (const w of job.items.walls) { const d = offWall(p, w); if (d < near) { near = d; best = w; } }
  return best;
}

const project = (p, w) => { const u = unit(w.a, w.b), s = dot(minus(p, w.a), u); return plus(w.a, u, Math.max(0, Math.min(Math.hypot(...minus(w.b, w.a)), s))); };

// In line with another wall: its middle, or one of its faces with the same face of the new wall.
function lineUp(v, i, thickness, guides) {
  const found = job.items.walls.filter(w => level(w) && along(w) !== i).flatMap(w => { const b = band(w); return [[b.c, b.c, w], [b.low + thickness / 2, b.low, w], [b.high - thickness / 2, b.high, w]]; });
  const to = snapTo(v, found.map(f => f[0]), reach(6));
  if (to === null) return null;
  const [, c, w] = found.find(f => f[0] === to), b = band(w);
  guides.push(lineAt(w, c, b.lo - 100000, b.hi + 100000));
  return to;
}

// How much of a wall that leaves p in direction u is hidden inside the wall it stands on, so that lengths are what can be measured
// in the room. Nothing at a corner: there it is measured from the middle.
function hiddenIn(p, u, thickness) {
  let most = 0;
  for (const w of job.items.walls) {
    const v = unit(w.a, w.b), d = minus(p, w.a), s = dot(d, v), lean = Math.abs(v[0] * u[1] - v[1] * u[0]);
    if (lean > 0.1 && Math.abs(v[0] * d[1] - v[1] * d[0]) < 1 && s > thickness && s < Math.hypot(...minus(w.b, w.a)) - thickness) most = Math.max(most, w.thickness / 2 / lean);
  }
  return most;
}

function wallStart(p, free, thickness) {
  if (free) return { p, guides: [] };
  const node = nearestNode(p, wallNodes());
  if (node) return { p: node, node: true, guides: [] };
  const w = wallUnder(p, 6);
  if (w) return { ...besideOnWall(p, w, thickness, free), guides: [] };
  const guides = [], q = [0, 1].map(i => lineUp(p[i], i, thickness, guides) ?? p[i]);
  return { p: q, guides };
}

function wallEnd(from, p, free, thickness) {
  const typed = typedMm(), node = free || typed !== null ? null : nearestNode(p, wallNodes());
  let d = minus(node || p, from), degrees = Math.atan2(d[1], d[0]) * 180 / Math.PI;
  const square = Math.round(degrees / 90) * 90, half = Math.round(degrees / 45) * 45, guides = [];
  if (!free) degrees = Math.abs(degrees - square) < 10 ? square : node ? degrees : Math.abs(degrees - half) < 4 ? half : Math.round(degrees);
  const straight = degrees % 90 === 0;
  if (!straight) {
    const u = [Math.cos(degrees * Math.PI / 180), Math.sin(degrees * Math.PI / 180)], start = hiddenIn(from, u, thickness);
    if (node) return { q: node, guides, mm: Math.hypot(...d) - start - hiddenIn(node, u, thickness), degrees: round(degrees), meets: true };
    let s = dot(d, u), meets = false;
    const w = typed === null && !free && wallUnder(plus(from, u, s), 6), i = w && level(w) ? along(w) : null;
    if (i !== null && Math.abs(u[1 - i]) > 0.1) { s = (band(w).c - from[1 - i]) / u[1 - i]; meets = true; }
    else if (typed !== null) s = start + typed;
    else if (!free) s = start + Math.round((s - start) / STEP) * STEP;
    const q = plus(from, u, s);
    return { q, guides, mm: s - start - (meets ? hiddenIn(q, u, thickness) : 0), degrees, meets };
  }
  const i = square % 180 === 0 ? 0 : 1, out = Math.sign(d[i]) || 1, u = i ? [0, out] : [out, 0], start = hiddenIn(from, u, thickness);
  let v = typed !== null ? from[i] + out * (start + typed) : from[i] + d[i];
  const near = (o) => Math.min(Math.abs(v - band(o).c), Math.abs(v - (band(o).c - out * o.thickness / 2)));
  const wall = crossingWalls(i, from[1 - i]).filter(o => (band(o).c - from[i]) * out > thickness)
    .filter(o => typed !== null ? Math.abs(v - band(o).c) <= o.thickness / 2 + 1  // a typed length stays as it is, also just short of a wall
      : near(o) <= Math.max(JOIN, o.thickness / 2 + 50, free ? 0 : reach(8))).sort((a, b) => near(a) - near(b))[0];
  if (wall) v = band(wall).c;
  else if (typed === null && !free) v = lineUp(v, i, thickness, guides) ?? from[i] + out * (start + Math.round((Math.abs(v - from[i]) - start) / STEP) * STEP);
  const q = i ? [from[0], v] : [v, from[1]];
  return { q, guides, mm: Math.abs(v - from[i]) - start - (wall ? hiddenIn(q, u, thickness) : 0), meets: !!wall, straight: true, exact: typed !== null };
}

// ---------- something on a wall, with its distances along it ----------
// It never sticks out past the walls beside it. A typed length is the distance on the nearest side.
function besideOnWall(p, w, width, free) {
  const u = unit(w.a, w.b), o = { wall: w.id, width };
  let q = project(p, w), found = openingGaps(o, w, q);
  const room = found[0].mm + found[1].mm, typed = typedMm(), fits = room >= -1;
  if (fits) {
    const over = found.find(g => g.mm < 0), side = found[0].mm <= found[1].mm ? found[0] : found[1];
    q = plus(q, u, typed !== null ? (side.mm - Math.min(typed, room)) * side.side : over ? over.mm * over.side : free ? 0 : toStep(found));
    found = openingGaps(o, w, q);
  }
  return { p: q, wall: w, gaps: found, fits, near: found[0].mm <= found[1].mm ? found[0] : found[1] };
}

// ---------- the sizes that can be typed ----------
function openingWidth(text, kind) {  // as parse_module_width() in scene.py: 910, 90 cm, 9M, 10/21
  const door = kind === "door", code = /(\d{1,2})\s*\/\s*\d{1,2}/.exec(text) || /(\d{1,2})\s*M\b/i.exec(text.replace(/\d+\s*mm/i, "")) || /^\s*(\d{1,2})\s*$/.exec(text);
  if (/\d\s*m\s*$/.test(text) && !/\//.test(text)) return lengthMm(text);  // 1,2 m is a length, 9M is a size
  if (code) return +code[1] * 100 + (door && +code[1] <= (/\//.test(text) ? 12 : 14) ? 10 : 0);
  return lengthMm(text);
}

function usualThickness(exterior) {  // the one most walls of the plan have
  const metres = {};
  for (const w of job?.items.walls || []) if (w.exterior === exterior) metres[round(w.thickness)] = (metres[round(w.thickness)] || 0) + Math.hypot(...minus(w.b, w.a));
  return +(Object.keys(metres).sort((a, b) => metres[b] - metres[a])[0] ?? (exterior ? 350 : 95));
}

const wallThickness = () => toolCfg.exterior ? toolCfg.outer : toolCfg.inner;

// ---------- dimensions and measuring ----------
function dimBetween(a, b, p) {
  const [v, w] = band(a).c <= band(b).c ? [a, b] : [b, a], [q, r] = [band(v), band(w)], faces = toolCfg.dimFaces;
  const names = { inside: ["max", "min"], center: ["center", "center"], outside: ["min", "max"] }[faces];
  const ends = { inside: [q.high, r.low], center: [q.c, r.c], outside: [q.low, r.high] }[faces];
  const across = along(a), span = [Math.max(q.lo, r.lo), Math.min(q.hi, r.hi)].sort((x, y) => x - y);
  const others = job.overlay.dimension.filter(o => o.across === across && o.shown).map(o => o.line);
  const line = mouse.free ? p[across] : snapTo(p[across], others, reach(6)) ?? Math.round(p[across] / STEP) * STEP;
  return { a: v, b: w, names, dim: { across, ends, span, line, mm: typedMm() ?? ends[1] - ends[0], shown: true } };
}

function measureNodes() {  // the corners of the walls, doors and windows as they are drawn
  const out = [];
  for (const w of job.items.walls) {
    out.push(...box4(w.a, w.b, w.thickness));
    if (!level(w)) continue;
    const b = band(w);
    for (const j of w.joints) {
      const o = j && wallOf(j.wall);
      if (o && level(o)) for (const s of [band(o).low, band(o).high]) out.push(at(w, s, b.low), at(w, s, b.high));
    }
  }
  for (const o of job.items.openings) out.push(...box4(...openingEnds(o), o.thickness));
  return out;
}

function measurePoint(p, from, free) {
  if (free) return p;
  const node = nearestNode(p, measureNodes());
  if (node) return node;
  const d = from && minus(p, from), i = d && (Math.abs(d[1]) < 0.1 * Math.abs(d[0]) ? 0 : Math.abs(d[0]) < 0.1 * Math.abs(d[1]) ? 1 : null);
  if (from && i !== null) {  // straight across, up to the nearest face
    const faces = job.items.walls.filter(w => level(w) && along(w) !== i && band(w).lo - 1 <= from[1 - i] && from[1 - i] <= band(w).hi + 1).flatMap(w => [band(w).low, band(w).high]);
    const v = snapTo(p[i], faces, reach(10)) ?? p[i];
    return i ? [from[0], v] : [v, from[1]];
  }
  let best = p, near = reach(8);
  for (const w of job.items.walls) {
    const [a, b, c, e] = box4(w.a, w.b, w.thickness);
    for (const side of [{ a, b }, { a: c, b: e }]) { const q = project(p, side), off = Math.hypot(...minus(p, q)); if (off < near) { near = off; best = q; } }
  }
  return best;
}

// ---------- the tools ----------
const LOOK = { fill: COLORS.new, "fill-opacity": 0.3, stroke: COLORS.new }, BAD = { fill: COLORS.bad, "fill-opacity": 0.3, stroke: COLORS.bad };
const KEYS = { v: "select", w: "wall", d: "door", n: "window", f: "fixture", i: "dim", m: "measure", x: "delete" };

const onWall = {  // doors and windows
  once: true,
  at(p, free) {
    const w = wallUnder(p, 30), kind = tool === "window" ? "window" : toolCfg.doorKind, width = openingWidth(toolCfg.sizes[kind], kind);
    if (!w || !width) return null;
    const place = besideOnWall(p, w, width, free), u = unit(w.a, w.b), n = [-u[1], u[0]], side = dot(minus(p, place.p), n) >= 0 ? 1 : -1;
    const taken = job.items.openings.some(o => o.wall === w.id && Math.abs(dot(minus(o.at, place.p), u)) < (o.width + width) / 2 - 1);
    return { ...place, u, kind, width, bad: !place.fits || taken, swing: [n[0] * side, n[1] * side], hinge: place.near.side * (flipped ? -1 : 1), types: true };
  },
  paint(g, x) {
    const o = { width: x.width }, t = x.wall.thickness, look = x.bad ? BAD : LOOK;
    g.poly(box4(...openingEnds(o, x.p, x.u), t), look);
    if (x.kind === "door") {  // the leaf and the arc it follows
      const hinge = plus(plus(x.p, x.u, x.hinge * x.width / 2), x.swing, t / 2), arc = [];
      for (let k = 0; k <= 12; k++) { const a = k / 12 * Math.PI / 2; arc.push(plus(plus(hinge, x.u, -x.hinge * x.width * Math.sin(a)), x.swing, x.width * Math.cos(a))); }
      g.line(hinge, arc[0], { stroke: look.stroke, "stroke-width": 2.5 / view.k });
      for (let k = 1; k < arc.length; k++) g.line(arc[k - 1], arc[k], { stroke: look.stroke });
    }
    x.gaps.forEach(g.measure);
  },
  async click(x) {
    const [px, py] = toPx(x.p), size = toolCfg.sizes[x.kind], act = { op: "add_opening", kind: x.kind, x: px, y: py, wall_id: x.wall.id };
    if (lengthMm(size) >= 100) act.width_mm = x.width; else act.module = size;
    if (x.kind === "door") {
      [act.swing_x, act.swing_y] = toPx(plus(x.p, x.swing, 500));
      [act.hinge_x, act.hinge_y] = toPx(plus(x.p, x.u, x.hinge * x.width / 2));
    }
    await runEdit([act]);
  },
  hint(x) {
    if (!x) return openingWidth(toolCfg.sizes[tool === "window" ? "window" : toolCfg.doorKind], "door") ? "Point at a wall." : "Write a width, for example 910, 9M or 10/21.";
    if (x.bad) return x.fits ? "There is already a door or window here." : "There is no room for it here.";
    return `Click to place it, or type the distance to the nearest wall and press Enter.${x.kind === "door" ? " It opens to the side where you point; Space moves the hinge." : ""}`;
  },
};

const TOOLS = {
  wall: {
    at(p, free) {
      const thickness = wallThickness();
      if (!draft) return { ...wallStart(p, free, thickness), thickness, types: true };
      return { ...wallEnd(draft.from, p, free, thickness), thickness, free, types: true };
    },
    paint(g, x) {
      for (const l of x.guides) g.line(...l, { stroke: COLORS.guide, "stroke-dasharray": `${6 / view.k},${4 / view.k}` });
      if (!draft) { g.dot(x.p); x.gaps?.forEach(g.measure); return; }
      if (x.mm < 1) return g.dot(draft.from);
      g.poly(box4(draft.from, x.q, x.thickness), LOOK);
      g.dot(draft.from);
      g.dot(x.q, x.meets);
      const u = unit(draft.from, x.q), mid = [(draft.from[0] + x.q[0]) / 2, (draft.from[1] + x.q[1]) / 2], n = Math.abs(u[0]) > 0.7 ? [0, 1] : [1, 0];
      g.label(plus(mid, n, x.thickness / 2 + reach(n[0] ? 30 : 14)), `${spaced(x.mm)}${x.straight ? "" : `  ${round(Math.abs(x.degrees))}°`}`);
    },
    async click(x) {
      if (!draft) { draft = { from: x.p, steered: x.node || x.wall || x.guides.length || x.free }; return; }
      const from = draft.from;
      if (Math.hypot(...minus(x.q, from)) < Math.max(x.thickness, reach(5))) { draft = null; return; }  // twice at the same place ends the row
      const [a, b] = [toPx(from), toPx(x.q)], known = new Set(job.items.walls.map(w => w.id)), was = draft;
      // The drawn line below may move the wall a little sideways, but not when it is placed against something else or by hand.
      const out = await runEdit([{ op: "add_wall", x0: a[0], y0: a[1], x1: b[0], y1: b[1], thickness_mm: x.thickness, exterior: toolCfg.exterior,
                                   orthogonal: !!x.straight, exact_end: !!x.exact, snap_to_ink: !was.steered && !x.free && !x.meets }]);
      if (tool !== "wall") return;
      if (!out) { draft = was; return; }
      const made = job.items.walls.find(w => !known.has(w.id));
      if (x.meets || !made) return;
      draft = { from: !level(made) ? x.q : at(made, x.q[along(made)], band(made).c), steered: true };
    },
    hint: () => !draft ? "Click where the wall starts. It takes hold of corners and walls nearby; hold Shift to place it freely."
      : "Click where the wall ends, or type its length and press Enter. It goes on from there until it meets a wall. Esc stops.",
  },
  door: onWall,
  window: onWall,
  fixture: {
    once: true,
    at(p, free) {
      const [length, depth] = toolCfg.fixSizes[toolCfg.fixKind], [l, d] = flipped ? [depth, length] : [length, depth];
      const w = free ? null : job.items.walls.reduce((m, v) => !m || offWall(p, v) < offWall(p, m) ? v : m, null), u = w && unit(w.a, w.b);
      const near = w && offWall(p, w) < Math.max(reach(30), 0.8 * d);
      const place = near && besideOnWall(p, w, l, free), n = near && [-u[1], u[0]], side = near && dot(minus(p, w.a), n) >= 0 ? 1 : -1;
      const c = near ? plus(place.p, n, side * (w.thickness + d) / 2) : p, dir = near ? u : [1, 0], across = [-dir[1], dir[0]];
      const box = box4(plus(c, dir, -l / 2), plus(c, dir, l / 2), d);
      return { c, box, gaps: near && place.fits ? place.gaps.map(q => ({ ...q, from: plus(q.from, n, side * (w.thickness + d) / 2), to: plus(q.to, n, side * (w.thickness + d) / 2) })) : [],
               length, depth, angle: Math.atan2(...(flipped ? across : dir).toReversed()) * 180 / Math.PI, types: !!near };
    },
    paint(g, x) { g.poly(x.box, LOOK); x.gaps.forEach(g.measure); g.label(x.c, `${round(x.length)} × ${round(x.depth)}`); },
    async click(x) {
      const [px, py] = toPx(x.c), row = /_row$/.test(toolCfg.fixKind);
      await runEdit([{ op: "place_fixture", kind: toolCfg.fixKind, x: px, y: py, length_mm: x.length, depth_mm: x.depth, angle_deg: -x.angle, count: row ? Math.max(1, round(x.length / 600)) : 1 }]);
    },
    hint: (x) => `Click to place it${x?.types ? ", or type the distance to the nearest wall and press Enter" : ""}. Space turns it.`,
  },
  dim: {
    at(p) {
      if (draft?.b) return { ...dimBetween(draft.a, draft.b, p), types: true };
      const over = wallUnder(p, 12);
      if (!over) return draft?.a ? {} : null;
      const fits = level(over) && (!draft?.a || over.id !== draft.a.id && over.way === draft.a.way);
      return { over, fits, ...(draft?.a && fits ? dimBetween(draft.a, over, p) : {}) };
    },
    paint(g, x) {
      const mark = (w, look) => w && g.poly(box4(w.a, w.b, w.thickness), look);
      mark(draft?.a, LOOK); mark(draft?.b, LOOK);
      if (x.over && x.over.id !== draft?.a?.id) mark(x.over, x.fits ? LOOK : BAD);
      if (x.dim) drawDim(g.layer, x.dim, x.dim.line, COLORS.new, false);
    },
    async click(x) {
      if (!draft?.b) {
        if (x.over && x.fits) {
          if (draft && x.dim.ends[1] - x.dim.ends[0] < 1) return toast("These walls have no space between them.", true);
          draft = draft ? { ...draft, b: x.over } : { a: x.over };
        }
        return;
      }
      const was = draft, act = { op: "add_constraint", kind: "distance", wall_a: x.a.id, face_a: x.names[0], wall_b: x.b.id, face_b: x.names[1], mm: x.dim.mm, at_mm: x.dim.line, fixed: fixedSide };
      if (!await runEdit([act])) draft = was;
    },
    hint: (x) => !draft ? "Click the first wall." : !draft.b ? (x?.over && !x.fits && x.over.id !== draft.a.id ? "That wall is not parallel to the first one." : "Click a wall parallel to it.")
      : "Click where the dimension should be. Type another length first to move the walls.",
  },
  measure: {
    at(p, free) { const q = measurePoint(p, draft && !draft.to ? draft.from : null, free); return { q }; },
    paint(g, x) {
      const from = draft?.from, to = draft?.to || x.q;
      if (!draft?.to || x.q) g.dot(x.q);
      if (!from) return;
      const d = minus(to, from), mm = Math.hypot(...d);
      g.dot(from); g.dot(to);
      if (mm < 1) return;
      const thin = { stroke: "#b45309", "stroke-dasharray": `${3 / view.k},${3 / view.k}`, "stroke-width": 1 / view.k };
      const slanting = Math.min(Math.abs(d[0]), Math.abs(d[1])) >= 1;
      if (slanting) { const c = [to[0], from[1]]; g.line(from, c, thin); g.line(c, to, thin); g.label([(from[0] + c[0]) / 2, c[1]], spaced(Math.abs(d[0]))); g.label([c[0], (c[1] + to[1]) / 2], spaced(Math.abs(d[1]))); }
      g.line(from, to, { stroke: "#b45309", "stroke-width": 2 / view.k });
      g.label([(from[0] + to[0]) / 2, (from[1] + to[1]) / 2], `${spaced(mm)} mm`);
    },
    click(x) { draft = !draft || draft.to ? { from: x.q } : { ...draft, to: x.q }; },
    hint: () => !draft ? "Click two points to measure between them. Nothing is added to the plan." : draft.to ? "Click to measure again." : "Click the second point.",
  },
  delete: {
    at(p) { const over = hit(p); return over && over.type !== "room" ? over : null; },
    paint(g, x) {
      const it = item(x);
      if (x.type === "dim") return drawDim(g.layer, it, it.line, COLORS.bad, false);
      g.poly(x.type === "wall" ? box4(it.a, it.b, it.thickness) : x.type === "opening" ? box4(...openingEnds(it), it.thickness) : it.ring, BAD);
    },
    async click(x) { await runEdit([removal(x)]); },
    hint: (x) => x?.type === "dim" ? "Click to hide this dimension." : x?.type === "wall" && job.items.openings.some(o => o.wall === x.id) ? "Click to erase this wall and its doors and windows." : "Click what you want to erase. Undo brings it back.",
  },
};

// ---------- the pointer and the keys ----------
function toolMove(p, e) { if (TOOLS[tool] && !calib) { mouse = { p: toMm(p), free: e.shiftKey }; drawTool(); } }

async function toolClick() {
  if (working || !mouse) return;
  const x = TOOLS[tool].at(mouse.p, mouse.free);
  if (lenbox && typedMm() === null) return toast(`"${lenbox.value}" is not a length. Write for example 3500, 3,5 m or 350 cm.`, true);
  if (!x) return;
  if (x.bad) return toast(TOOLS[tool].hint(x), true);
  const done = TOOLS[tool].click(x);
  if (!working) closeLength();
  await done;
  closeLength();
  if (TOOLS[tool]?.once) mouse = null;  // no preview on top of what was just placed, until the pointer moves
  drawTool();
}

function closeLength() { lenbox?.remove(); lenbox = null; }

function openLength(first) {
  lenbox = document.createElement("input");
  Object.assign(lenbox, { id: "lenbox", type: "text", value: first, title: "Enter places it, Esc leaves it", ariaLabel: "Length" });
  viewer.append(lenbox);
  lenbox.focus();
  lenbox.oninput = drawTool;
  lenbox.onkeydown = (e) => {
    e.stopPropagation();
    if (e.key === "Escape") { closeLength(); drawTool(); }
    if (e.key === "Enter") { e.preventDefault(); toolClick(); }
  };
  drawTool();
}

function placeLength() {
  if (!lenbox || !mouse) return;
  const [x, y] = toPx(mouse.p);
  lenbox.style.left = `${x * view.k + view.x + 18}px`;
  lenbox.style.top = `${y * view.k + view.y + 18}px`;
}

function toolBack() {  // Esc: one step back; false when there is nothing left to stop
  if (lenbox) closeLength(); else if (draft) draft = null; else return false;
  drawTool();
  return true;
}

window.addEventListener("keydown", (e) => {
  if (!job || on3d || working || atHome() || e.ctrlKey || e.metaKey || e.altKey || e.target.closest?.("input, select, textarea")) return;
  const next = KEYS[e.key.toLowerCase()];
  if (e.key === "Shift" && mouse) { mouse.free = true; drawTool(); }
  else if (/^\d$/.test(e.key) && ghost?.types) { e.preventDefault(); openLength(e.key); }
  else if (e.key === " " && TOOLS[tool]) { e.preventDefault(); flipped = !flipped; drawTool(); }
  else if (next && !e.repeat) setTool(next);
});
window.addEventListener("keyup", (e) => { if (e.key === "Shift" && mouse) { mouse.free = false; drawTool(); } });
viewer.addEventListener("pointerleave", () => { if (!draft && !lenbox) { mouse = null; drawTool(); } });

// ---------- drawing ----------
function drawTool() {
  const svg = $("svg"), my = TOOLS[tool];
  svg.querySelector("#toollayer")?.remove();
  ghost = null;
  if (!job || on3d) return;
  if (my && mouse && !calib) {
    ghost = my.at(mouse.p, mouse.free);
    const g = el("g", { id: "toollayer", "pointer-events": "none" }, svg);
    if (ghost) my.paint(painter(g), ghost);
    placeLength();
  }
  const text = calib ? "" : my ? my.hint(ghost) : sel ? "" : "Click something to select it, then drag it or type its measurements. Drag the empty paper to move the view.";
  $("hint").textContent = text;
  $("hint").classList.toggle("hidden", !text);
}

// ---------- the options of a tool, beside the buttons ----------
function renderToolOpts() {
  const box = $("toolopts"), choose = (id, name, all, now) => `<select id="${id}" aria-label="${name}">${Object.entries(all).map(([k, n]) => `<option value="${k}" ${k === now ? "selected" : ""}>${n}</option>`).join("")}</select>`;
  const field = (id, name, value, title = "") => `<label title="${title}">${name} <input type="text" id="${id}" value="${esc(value)}"></label>`;
  const number = (id, set) => { $(id).onchange = (e) => { const mm = lengthMm(e.target.value); if (mm >= 10) set(mm); else toast(`"${e.target.value}" is not a length. Write for example 120 or 12 cm.`, true); renderToolOpts(); drawTool(); }; };
  toolCfg.inner ??= usualThickness(false);
  toolCfg.outer ??= usualThickness(true);
  box.innerHTML = "";
  if (tool === "wall") {
    box.innerHTML = choose("optwall", "Kind of wall", { inner: "Inner wall", outer: "Outer wall" }, toolCfg.exterior ? "outer" : "inner") + field("optthick", "Thickness", round(wallThickness()));
    $("optwall").onchange = (e) => { toolCfg.exterior = e.target.value === "outer"; renderToolOpts(); drawTool(); };
    number("optthick", mm => { toolCfg[toolCfg.exterior ? "outer" : "inner"] = mm; });
  } else if (tool === "door" || tool === "window") {
    const kind = tool === "window" ? "window" : toolCfg.doorKind;
    box.innerHTML = (tool === "door" ? choose("optkind", "Kind of door", Object.fromEntries(OPENING_CHOICES.door.map(k => [k, KIND_NAMES[k]])), kind) : "")
      + field("optsize", "Width", toolCfg.sizes[kind], "In mm, or as a size such as 9M or 10/21");
    if ($("optkind")) $("optkind").onchange = (e) => { toolCfg.doorKind = e.target.value; renderToolOpts(); drawTool(); };
    $("optsize").onchange = (e) => {
      const text = e.target.value.trim();
      if (openingWidth(text, kind) >= 100) toolCfg.sizes[kind] = text; else toast(`"${text}" is not a width. Write for example 910, 9M or 10/21.`, true);
      renderToolOpts(); drawTool();
    };
  } else if (tool === "fixture") {
    const size = toolCfg.fixSizes[toolCfg.fixKind];
    box.innerHTML = choose("optfix", "Kind of fixture", FIXTURE_NAMES, toolCfg.fixKind) + field("optlength", "Length", size[0]) + field("optdepth", "Depth", size[1]);
    $("optfix").onchange = (e) => { toolCfg.fixKind = e.target.value; renderToolOpts(); drawTool(); };
    number("optlength", mm => { size[0] = mm; });
    number("optdepth", mm => { size[1] = mm; });
  } else if (tool === "dim") {
    box.innerHTML = choose("optfaces", "Measure", { inside: "Between the walls", center: "Middle to middle", outside: "Over the walls" }, toolCfg.dimFaces);
    $("optfaces").onchange = (e) => { toolCfg.dimFaces = e.target.value; drawTool(); };
  }
  box.querySelectorAll("input").forEach(i => i.onkeydown = (e) => { e.stopPropagation(); if (e.key === "Enter" || e.key === "Escape") i.blur(); });
  box.querySelectorAll("select").forEach(i => i.addEventListener("change", () => i.blur()));  // so that the keys reach the drawing
}

function setTool(t) {
  tool = t;
  draft = null;
  flipped = false;
  closeLength();
  if (t !== "select") {
    if (calib) { calib = null; viewer.classList.remove("calibrating"); renderSide(); }
    if (sel) select(null);
  }
  viewer.classList.toggle("editing", t !== "select");
  viewer.style.cursor = "";
  $("editbar").querySelectorAll("button[data-tool]").forEach(b => { b.classList.toggle("active", b.dataset.tool === t); b.setAttribute("aria-pressed", b.dataset.tool === t); });
  document.activeElement?.blur?.();
  renderToolOpts();
  renderSelection();
  draw();
}
$("editbar").querySelectorAll("button[data-tool]").forEach(b => b.onclick = () => setTool(b.dataset.tool));
