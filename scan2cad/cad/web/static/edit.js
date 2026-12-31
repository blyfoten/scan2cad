// Changing the plan by hand: select a wall, door, window, fixture, room or dimension, then drag it, type a distance or press a key.
// Loaded after the script in index.html and shares its globals (job, view, tool, draw, show, el, esc, $).
// Everything here is in mm with y up, like the plan; only what is drawn is turned into page pixels.
"use strict";

let sel = null;            // {type: "wall" | "opening" | "fixture" | "room" | "dim", id}
let grip = null;           // the drag in progress
let together = true;       // walls in line with the selected one move along
let blamed = new Set();    // ids named in the last refusal, shown in red
let working = false;

const STEP = 10;           // mm; dragged distances are rounded to this, unless Shift is held
const KIND_NAMES = { door: "Door", window: "Window", sliding_door: "Sliding door", garage_door: "Garage door", opening: "Opening" };
const FIXTURE_NAMES = { wardrobe_row: "Wardrobes", counter: "Counter", appliance_row: "Appliances", stair: "Stair", chimney: "Chimney", sanitary: "Sanitary" };

const toPx = ([x, y]) => [x / job.scale.sx, job.items.height - y / job.scale.sy];
const toMm = ([x, y]) => [x * job.scale.sx, (job.items.height - y) * job.scale.sy];
const reach = (screenPx) => screenPx / view.k * job.scale.sx;  // screen pixels in mm
const dimOf = (id) => job.overlay.dimension.find(d => d.id === id);
const markOf = (id) => (job.datum?.marks || []).find(m => m.id === id && (m.kind === "distance" || m.kind === "angle"));  // in the constraints layer
const item = (s = sel) => !s || !job ? null : s.type === "room" ? job.overlay.room.find((_, i) => i === s.id)
  : s.type === "dim" ? dimOf(s.id) || markOf(s.id)
  : job.items[s.type + "s"].find(x => x.id === s.id);
const wallOf = (id) => job.items.walls.find(w => w.id === id);
const round = (v) => Math.round(v);

// ---------- geometry ----------
const along = (w) => w.way === "h" ? 0 : 1;
const at = (w, s, c) => w.way === "h" ? [s, c] : [c, s];  // from along and across to x, y

// A level or plumb wall as a range along, a range across, and its centre.
function band(w) {
  const i = along(w), c = w.a[1 - i];
  return { lo: Math.min(w.a[i], w.b[i]), hi: Math.max(w.a[i], w.b[i]), c, low: c - w.thickness / 2, high: c + w.thickness / 2 };
}

const unit = (p, q) => { const n = Math.hypot(q[0] - p[0], q[1] - p[1]) || 1; return [(q[0] - p[0]) / n, (q[1] - p[1]) / n]; };
const dot = (p, q) => p[0] * q[0] + p[1] * q[1];
const minus = (p, q) => [p[0] - q[0], p[1] - q[1]];
const plus = (p, u, s) => [p[0] + u[0] * s, p[1] + u[1] * s];

function box4(p, q, thickness) {
  const u = unit(p, q), n = [-u[1] * thickness / 2, u[0] * thickness / 2];
  return [plus(p, n, 1), plus(q, n, 1), plus(q, n, -1), plus(p, n, -1)];
}

function inside(p, ring) {
  let odd = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [ax, ay] = ring[i], [bx, by] = ring[j];
    if ((ay > p[1]) !== (by > p[1]) && p[0] < (bx - ax) * (p[1] - ay) / (by - ay) + ax) odd = !odd;
  }
  return odd;
}

function offWall(p, w) {  // how far a point is outside a wall
  const u = unit(w.a, w.b), s = Math.max(0, Math.min(Math.hypot(...minus(w.b, w.a)), dot(minus(p, w.a), u)));
  return Math.hypot(...minus(p, plus(w.a, u, s))) - w.thickness / 2;
}

function openingEnds(o, centre = o.at, u = o.along) { return [plus(centre, u, -o.width / 2), plus(centre, u, o.width / 2)]; }

// ---------- dimensions ----------
// A dimension measures between ends[0] and ends[1]; across is the coordinate (0: x, 1: y) that says where its line is.
const onDim = (d, v, c) => toPx(d.across ? [v, c] : [c, v]);
const spaced = (mm) => `${round(mm)}`.replace(/\B(?=(\d{3})+$)/g, " ");
const dimText = () => Math.max(job.dim_style.text_mm / job.scale.sx, 9 / view.k);  // as high as in the DXF, but always readable

function dimPlace(d, line = d.line) {  // where the number is, in page pixels, and half its size
  const [x, y] = onDim(d, (d.ends[0] + d.ends[1]) / 2 + (d.text || 0), line), size = dimText(), up = 0.74 * size, half = [spaced(d.mm).length * 0.3 * size, 0.55 * size];
  return d.across ? { x, y: y - up, half } : { x: x - up, y, half: [half[1], half[0]] };
}

function drawDim(g, d, line = d.line, color = "var(--dimension)", faint = !d.shown) {
  const sw = 1.6 / view.k, size = dimText(), [p, q] = d.ends.map(v => onDim(d, v, line));
  g = el("g", { opacity: faint ? 0.45 : 1 }, g);
  const stroke = { stroke: color, "stroke-width": sw * 0.8, ...(faint ? { "stroke-dasharray": `${5 / view.k},${3 / view.k}` } : {}) };
  el("line", { x1: p[0], y1: p[1], x2: q[0], y2: q[1], ...stroke }, g);
  const from = Math.min(Math.max(line, d.span[0]), d.span[1]);
  if (Math.abs(from - line) >= 1) for (const v of d.ends) {  // the extension lines, a little past the dimension line
    const a = onDim(d, v, from), b = onDim(d, v, line + Math.sign(line - from) * 0.48 * size * job.scale.sx);
    el("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], ...stroke, "stroke-width": sw * 0.6 }, g);
  }
  const u = unit(p, q), n = [-u[1], u[0]];
  for (const [e, way] of [[p, 1], [q, -1]]) {
    if (job.dim_style.marks === "arrow") {
      const back = plus(e, u, way * 0.8 * size);
      el("polygon", { points: [e, plus(back, n, 0.14 * size), plus(back, n, -0.14 * size)].map(c => c.join(",")).join(" "), fill: color }, g);
    } else el("line", { x1: e[0] - 0.24 * size, y1: e[1] + 0.24 * size, x2: e[0] + 0.24 * size, y2: e[1] - 0.24 * size, stroke: color, "stroke-width": sw * 1.3 }, g);
  }
  const at = dimPlace(d, line);
  const t = el("text", { x: at.x, y: at.y, "text-anchor": "middle", "dominant-baseline": "central", fill: color, "font-size": size, "font-weight": 600,
                         transform: d.across ? "" : `rotate(-90 ${at.x} ${at.y})` }, g);
  t.textContent = spaced(d.mm);
}

function dimAt(p, part) {  // p in page pixels; part: "text" or "line"
  if (!visible.has("dimension")) return null;
  const tol = 5 / view.k;
  const found = job.overlay.dimension.filter(d => {
    if (part === "text") { const at = dimPlace(d); return Math.abs(p[0] - at.x) <= at.half[0] + tol && Math.abs(p[1] - at.y) <= at.half[1] + tol / 2; }
    const [a, b] = d.ends.map(v => onDim(d, v, d.line)), i = d.across ? 0 : 1;
    return Math.abs(p[1 - i] - a[1 - i]) <= tol && p[i] >= Math.min(a[i], b[i]) && p[i] <= Math.max(a[i], b[i]);
  });
  return found.find(d => sel?.type === "dim" && d.id === sel.id) || found.find(d => d.shown) || found[0] || null;
}

const inMarks = (m) => visible.has("dimension") && job.overlay.dimension.some(d => d.id === m.id || d.constraint === m.id);  // drawn already

// Type over the number itself. Enter changes it, Escape or a click elsewhere leaves it.
let typing = null;
function stopTyping() { const t = typing; typing = null; t?.box.remove(); }
function placeTyping() {
  if (!typing) return;
  const m = item(), at = !m ? null : dimOf(m.id) ? dimPlace(m) : (([x, y]) => ({ x, y }))(labelPlace(m));
  if (!at) return stopTyping();
  typing.box.style.left = `${at.x * view.k + view.x}px`;
  typing.box.style.top = `${at.y * view.k + view.y}px`;
}
function startTyping() {
  stopTyping();
  const m = item(), box = document.createElement("input"), now = m.kind === "angle" ? valueText("angle", m.deg) : `${round(m.mm)}`;
  Object.assign(box, { id: "dimbox", type: "text", value: now, title: "Enter changes it, Esc leaves it as it is" });
  viewer.append(box);
  typing = { box };
  placeTyping();
  box.focus();
  box.select();
  box.onblur = stopTyping;
  box.onkeydown = (e) => {
    e.stopPropagation();
    if (e.key === "Escape") stopTyping();
    if (e.key !== "Enter") return;
    const text = box.value.trim();
    stopTyping();
    if (text && text !== now) changeDim(m, text);
  };
}

function changeDim(m, text) {
  if (m.kind && m.kind !== "distance") return runDatumEdit({ op: "set_constraint_value", id: m.id, value: text, fixed: fixedSide });  // doors, angles, loose ends
  const mm = /['"]/.test(text) ? text : lengthMm(text);
  if (mm === null) return toast(`"${text}" is not a length. Write for example 3500, 3,5 m or 350 cm.`, true);
  runEdit([{ op: "set_dimension", id: m.id, value: mm, fixed: fixedSide }]);
}

function dragDim(d, by, free) {
  let line = d.line + by[d.across];
  if (!free) {
    const others = job.overlay.dimension.filter(o => o.across === d.across && o.id !== d.id && o.shown).map(o => o.line);
    const beside = snapTo(line, others, reach(6));
    const edge = Math.abs(line - d.span[0]) < Math.abs(line - d.span[1]) ? d.span[0] : d.span[1];
    line = beside ?? edge + Math.round((line - edge) / STEP) * STEP;
  }
  grip.line = line;
}

// ---------- the cursor ----------
function cursorAt(p, touch) {
  if (calib || on3d) return "";
  const at = toMm(p);
  if (tool !== "select" && tool !== "delete") return "";
  if (tool === "select" && endAt(at, touch) != null) return "move";
  if (tool === "select" && !dimAt(p, "text") && markAt(p)) return "text";
  const over = hit(at);
  if (!over) return "";
  if (over.type === "room") {  // rooms are everywhere, and dragging in one moves the view: only at its name
    const r = item(over);
    return tool === "select" && Math.abs(p[0] - r.at[0]) < 40 / view.k && Math.abs(p[1] - r.at[1]) < 16 / view.k ? "pointer" : "";
  }
  if (tool === "delete") return "pointer";
  if (over.type === "dim") return over.text ? "text" : item(over).across ? "ns-resize" : "ew-resize";
  if (over.type !== sel?.type || over.id !== sel.id) return "pointer";
  const x = item();
  return over.type === "wall" && x.way !== "a" ? (x.way === "h" ? "ns-resize" : "ew-resize") : "move";
}

function hover(p, e) { viewer.style.cursor = working || !job || atHome() || !$("stage").contains(e.target) && e.target !== viewer ? "" : cursorAt(p, e.pointerType === "touch"); }

function hit(p) {
  const tol = reach(5), q = toPx(p), number = dimAt(q, "text");
  if (number) return { type: "dim", id: number.id, text: true };
  for (const o of job.items.openings) {
    const d = minus(p, o.at), s = Math.abs(dot(d, o.along)), c = Math.abs(dot(d, [-o.along[1], o.along[0]]));
    if (s <= o.width / 2 && c <= o.thickness / 2 + tol) return { type: "opening", id: o.id };
  }
  let best = null, near = tol;
  for (const w of job.items.walls) { const d = offWall(p, w); if (d < near) { near = d; best = w; } }
  if (best) return { type: "wall", id: best.id };
  const f = job.items.fixtures.find(f => inside(p, f.ring));
  if (f) return { type: "fixture", id: f.id };
  const d = dimAt(q, "line");
  if (d) return { type: "dim", id: d.id };
  const r = job.overlay.room.findIndex(r => inside(q, r.ring));
  return r >= 0 ? { type: "room", id: r } : null;
}

// The clear distance from a wall to the nearest wall alongside, below or to the left (-1) and above or to the right (1).
function gaps(w, shift = 0) {
  if (w.way === "a") return [];
  const b = band(w), out = [];
  for (const side of [-1, 1]) {
    let best = null;
    for (const o of job.items.walls) {
      if (o.way !== w.way || o.id === w.id) continue;
      const q = band(o), lo = Math.max(b.lo, q.lo), hi = Math.min(b.hi, q.hi);
      const mm = side < 0 ? b.low + shift - q.high : q.low - b.high - shift, still = side < 0 ? b.low - q.high : q.low - b.high;
      if (hi - lo > 1 && still > -1 && (!best || mm < best.mm)) best = { mm, side, from: at(w, (lo + hi) / 2, side < 0 ? q.high : q.low), to: at(w, (lo + hi) / 2, (side < 0 ? b.low : b.high) + shift) };
    }
    if (best) out.push(best);
  }
  return out;
}

// The distance from a door or window to what comes first along its wall on each side.
function openingGaps(o, w = wallOf(o.wall), centre = o.at) {
  const u = unit(w.a, w.b), s = dot(minus(centre, w.a), u), length = Math.hypot(...minus(w.b, w.a));
  const stops = { [-1]: 0, [1]: length };
  if (w.way !== "a") {
    const b = band(w), i = along(w), way = u[i] >= 0 ? 1 : -1;
    for (const v of job.items.walls) {
      if (v.way === "a" || v.way === w.way) continue;
      const q = band(v);
      if (q.lo > b.high - 1 || q.hi < b.low + 1) continue;  // does not reach this wall
      const faces = [q.low, q.high].map(c => (c - w.a[i]) * way).sort((x, y) => x - y);
      if (faces[1] <= s && faces[1] > stops[-1]) stops[-1] = faces[1];
      if (faces[0] >= s && faces[0] < stops[1]) stops[1] = faces[0];
    }
  }
  return [-1, 1].map(side => ({ side, mm: side * (stops[side] - s) - o.width / 2, from: plus(w.a, u, stops[side]), to: plus(w.a, u, s + side * o.width / 2), u }));
}

const sideName = (g, way) => way === "h" ? (g.side < 0 ? "Below" : "Above") : (g.side < 0 ? "To the left" : "To the right");
const gapName = (g) => { const d = minus(g.from, g.to), v = Math.hypot(...d) > 1 ? d : [g.u[0] * g.side, g.u[1] * g.side];
  return Math.abs(v[0]) > Math.abs(v[1]) ? (v[0] < 0 ? "To the left" : "To the right") : (v[1] < 0 ? "Below" : "Above"); };

// ---------- drawing ----------
function painter(g) {  // draws things given in mm; also for the tools
  const px = 1 / view.k;
  const poly = (ring, attrs) => el("polygon", { points: ring.map(p => toPx(p).join(",")).join(" "), "stroke-width": 2 * px, ...attrs }, g);
  const line = (p, q, attrs) => { const [a, b] = [toPx(p), toPx(q)]; el("line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], "stroke-width": 1.4 * px, ...attrs }, g); };
  const label = (p, text) => {
    const [x, y] = toPx(p);
    const t = el("text", { x, y, "text-anchor": "middle", "dominant-baseline": "middle", fill: "#b45309", stroke: "#fff", "stroke-width": 4 * px,
                           "paint-order": "stroke", "font-size": 13 * px, "font-weight": 700 }, g);
    t.textContent = text;
  };
  const measure = (gap) => {
    if (gap.mm < 1) return;
    line(gap.from, gap.to, { stroke: "#b45309" });
    label([(gap.from[0] + gap.to[0]) / 2, (gap.from[1] + gap.to[1]) / 2], round(gap.mm));
  };
  const dot = (p, joined) => { const [cx, cy] = toPx(p); el("circle", { cx, cy, r: 5 * px, fill: joined ? "var(--accent)" : "#fff", stroke: "var(--accent)", "stroke-width": 2.5 * px }, g); };
  return { layer: g, poly, line, label, measure, dot };
}

function drawEdit() {
  const svg = $("svg");
  svg.querySelector("#editlayer")?.remove();
  if (!job || on3d) return;
  const away = grip?.moved && sel?.type === "wall" ? 0.3 : 1;  // the old place fades while the new one is shown
  svg.querySelectorAll('[data-layer^="wall_"]').forEach(l => l.setAttribute("opacity", away));
  const g = el("g", { id: "editlayer" }, svg), px = 1 / view.k, { poly, line, label, measure } = painter(g);
  for (const id of blamed) {
    const w = wallOf(id), o = job.items.openings.find(o => o.id === id);
    if (w) poly(box4(w.a, w.b, w.thickness), { fill: "#dc2626", "fill-opacity": 0.35, stroke: "#dc2626" });
    if (o) poly(box4(...openingEnds(o), o.thickness), { fill: "#dc2626", "fill-opacity": 0.35, stroke: "#dc2626" });
  }
  const x = item();
  if (!x) return;
  const look = { fill: "var(--accent)", "fill-opacity": 0.3, stroke: "var(--accent)" };
  const d = grip?.moved ? grip : null;
  if (sel.type === "wall") {
    const changed = d && x.way !== "a" ? preview() : [], me = changed.find(w => w.id === x.id) || x;
    const [a, b] = d && x.way === "a" ? [d.a, d.b] : [me.a, me.b];
    for (const w of changed) if (w.id !== x.id) poly(box4(w.a, w.b, w.thickness), { ...look, "fill-opacity": 0.15 });
    poly(box4(a, b, x.thickness), look);
    for (const guide of d?.guides || []) line(...guide, { stroke: "#7c3aed", "stroke-dasharray": `${6 * px},${4 * px}` });
    if (d?.stretch || x.way === "a") label([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], round(Math.hypot(...minus(b, a))));
    else {
      if (!d?.crossing || d.shift) gaps(x, d ? d.shift : 0).forEach(measure);
      if (d?.crossing) gaps(wallOf(x.joints[d.end].wall), d.crossing).forEach(measure);
    }
    [a, b].forEach((p, n) => {  // an end that is joined to nothing is amber
      const [cx, cy] = toPx(p);
      el("circle", { cx, cy, r: 6 * px, fill: "#fff", stroke: x.way === "a" || x.joints[n] ? "var(--accent)" : "#d97706", "stroke-width": 2.5 * px }, g);
    });
  } else if (sel.type === "dim") {
    if (!dimOf(x.id)) return;  // drawn by the constraints layer
    drawDim(g, x, d ? d.line : x.line, "var(--accent)", false);
  } else if (sel.type === "opening") {
    const wall = d ? d.wall : wallOf(x.wall), u = d ? unit(wall.a, wall.b) : x.along, centre = d ? d.at : x.at;
    poly(box4(...openingEnds(x, centre, u), wall.thickness), look);
    openingGaps(x, wall, centre).forEach(measure);
  } else if (sel.type === "fixture") {
    poly(d ? x.ring.map(p => plus(p, d.by, 1)) : x.ring, look);
  } else {
    el("polygon", { points: pts(x.ring), fill: "var(--accent)", "fill-opacity": 0.14, stroke: "var(--accent)", "stroke-width": 2 * px }, g);
  }
}

// ---------- selecting and dragging ----------
function select(s) {
  sel = s && { type: s.type, id: s.id };
  stopTyping();
  blamed.clear();
  draw();
  renderSelection();
}

// Called after every new version of the plan: rooms have no id of their own, and other things may be gone.
function keepSelection() {
  if (sel && (sel.type === "room" || !item())) sel = null;
  grip = null;
}

function endAt(p, touch) {
  const w = sel?.type === "wall" && item();
  if (!w) return null;
  const d = [w.a, w.b].map(q => Math.hypot(...minus(p, q))), i = d[0] <= d[1] ? 0 : 1;
  return d[i] <= reach(touch ? 18 : 10) ? i : null;
}

// Only what is selected can be dragged, so that moving the view never moves a wall by accident.
function gripStart(p, e) {
  if (tool !== "select" || calib || working) return false;
  p = toMm(p);
  const over = hit(p);
  if (over?.type !== "dim" && (!sel || sel.type === "room")) return false;
  const end = endAt(p, e.pointerType === "touch");
  if (over?.type === "dim" && end == null) {  // these only change place on the drawing, so they need not be selected first
    grip = { p, dim: over, x: e.clientX, y: e.clientY, moved: false };
    return true;
  }
  if (end == null && !(over && over.type === sel.type && over.id === sel.id)) return false;
  grip = { p, end, loose: end != null && (e.ctrlKey || e.metaKey), x: e.clientX, y: e.clientY, moved: false };
  return true;
}

function snapTo(v, candidates, within) {
  let best = null;
  for (const c of candidates) if (Math.abs(c - v) <= within && (best === null || Math.abs(c - v) < Math.abs(best - v))) best = c;
  return best;
}

// Rounds the nearest of the distances to a whole step; returns how much further to go.
function toStep(found) {
  const g = found.filter(g => g.mm >= 0).sort((a, b) => a.mm - b.mm)[0];
  return g ? (Math.round(g.mm / STEP) * STEP - g.mm) * -g.side : 0;
}

function gripMove(p, e) {
  if (!grip.moved && Math.hypot(e.clientX - grip.x, e.clientY - grip.y) <= 3) return;
  if (!grip.moved && grip.dim && (sel?.type !== "dim" || sel.id !== grip.dim.id)) select(grip.dim);
  grip.moved = true;
  p = toMm(p);
  const x = item(), by = minus(p, grip.p), free = e.shiftKey;
  if (sel.type === "wall") dragWall(x, p, by, free);
  else if (sel.type === "dim") dragDim(x, by, free);
  else if (sel.type === "opening") dragOpening(x, p, by, free);
  else {
    grip.by = by;
    if (!free) for (const i of [0, 1]) {  // against the walls
      const v = x.ring.map(q => q[i] + by[i]), lo = Math.min(...v), hi = Math.max(...v);
      const faces = job.items.walls.filter(w => w.way === (i ? "h" : "v")).flatMap(w => [band(w).low, band(w).high]);
      const shifts = faces.flatMap(f => [f - lo, f - hi]), s = snapTo(0, shifts, reach(8));
      if (s !== null) by[i] += s;
    }
  }
  drawEdit();
}

// How far a wall goes when it is pulled sideways: in line with another wall, or to a round distance.
function sideways(w, shift, free) {
  if (free) return { shift };
  if (Math.abs(shift) < reach(5)) return { shift: 0 };  // an unsteady hand
  const b = band(w), others = job.items.walls.filter(o => o.way === w.way && o.id !== w.id && !(mates(w) && o.axis === w.axis)).map(o => band(o));
  const near = (q) => [q.c - b.c, q.low - b.low, q.high - b.high];
  const line = snapTo(shift, others.flatMap(near), reach(6));
  if (line !== null) {
    const q = others.find(q => near(q).includes(line)), c = [q.c, q.low, q.high][near(q).indexOf(line)];
    return { shift: line, guide: [at(w, Math.min(b.lo, q.lo) - 300, c), at(w, Math.max(b.hi, q.hi) + 300, c)] };
  }
  return { shift: w.exterior ? Math.round(shift / STEP) * STEP  // keeps the length of the house round
    : shift + toStep(gaps(w, shift)) };
}

const lineOf = (w) => w.axis ?? w.id;  // walls in line share an axis
const mates = (w) => together || w.id !== sel.id;  // the checkbox is about the selected wall

// The walls as they will be: those that move, and those joined to them, which get longer or shorter.
function preview() {
  const shiftOf = (w) => together || w.id === sel.id || lineOf(w) !== lineOf(item()) ? grip.moves[lineOf(w)] || 0 : 0;
  const out = [];
  for (const w of job.items.walls) {
    if (w.way === "a") continue;
    const i = along(w), side = shiftOf(w);
    const by = w.joints.map((j, n) => (j ? shiftOf(wallOf(j.wall)) : 0) + (w.id === sel.id && grip.end === n ? grip.stretch : 0));
    if (side || by[0] || by[1]) out.push({ ...w, a: at(w, w.a[i] + by[0], w.a[1 - i] + side), b: at(w, w.b[i] + by[1], w.b[1 - i] + side) });
  }
  return out;
}

function dragWall(w, p, by, free) {
  grip.guides = [];
  if (w.way === "a") {
    [grip.a, grip.b] = [w.a, w.b].map((q, i) => grip.end == null || grip.end === i ? plus(q, by, 1) : q);
    return;
  }
  const i = along(w), joint = grip.end == null ? null : w.joints[grip.end];
  const pull = (v, shift) => {
    const to = sideways(v, shift, free);
    if (to.guide && to.shift) grip.guides.push(to.guide);
    if (to.shift) grip.moves[lineOf(v)] = to.shift;
    return to.shift;
  };
  grip.moves = {};
  grip.stretch = grip.shift = grip.crossing = 0;
  if (!grip.loose) grip.shift = pull(w, by[1 - i]);
  if (grip.end == null) return;
  // A corner takes the crossing wall along. An end somewhere on a wall stays on it. A loose end makes the wall longer or shorter.
  if (joint && !grip.loose) { if (joint.corner) grip.crossing = pull(wallOf(joint.wall), by[i]); }
  else grip.stretch = stretched(w, by[i], free);
}

function stretched(w, by, free) {
  const i = along(w), b = band(w), ends = [w.a[i], w.b[i]], other = ends[1 - grip.end], out = Math.sign(ends[grip.end] - other);
  let v = ends[grip.end] + by;
  if (!free) {
    if (Math.abs(by) < reach(5)) return 0;
    const crossing = job.items.walls.filter(o => o.way !== "a" && o.way !== w.way && band(o).lo - 150 <= b.c && b.c <= band(o).hi + 150);
    const wall = crossing.find(o => Math.abs(v - band(o).c) <= o.thickness / 2 + reach(8));
    v = wall ? band(wall).c : other + out * Math.round(Math.abs(v - other) / STEP) * STEP;
  }
  if ((v - other) * out < w.thickness) v = other + out * w.thickness;
  return v - ends[grip.end];
}

function dragOpening(o, p, by, free) {
  let w = wallOf(o.wall), centre = plus(o.at, o.along, dot(by, o.along));
  const off = offWall(p, w);
  if (off > reach(6)) {  // pulled off its wall: onto another one
    const next = job.items.walls.reduce((m, v) => offWall(p, v) < offWall(p, m) ? v : m), far = offWall(p, next);
    if (far <= 0 || off > reach(25) && far < reach(12)) {
      w = next;
      const u = unit(w.a, w.b);
      centre = plus(w.a, u, dot(minus(p, w.a), u));
    }
  }
  if (!free) centre = plus(centre, unit(w.a, w.b), toStep(openingGaps(o, w, centre)));
  grip.wall = w;
  grip.at = centre;
}

function gripEnd() {
  const g = grip, x = item();
  if (!g.moved) {
    grip = null;
    if (g.dim) { select(g.dim); if (g.dim.text) startTyping(); }
    return;
  }
  if (sel.type === "dim") {
    if (Math.abs(g.line - x.line) >= 0.5) return runEdit([{ op: "place_dimension", id: x.id, at_mm: g.line }]);
    return gripCancel();
  }
  // The preview stays until the answer is here.
  if (sel.type === "wall" && x.way !== "a" && !g.loose) {
    if (g.end == null) { if (Math.abs(g.shift) >= 0.5) return runEdit([moveWall(x, g.shift)]); }
    else if (g.shift || g.crossing || g.stretch) return runEdit([{ op: "move_end", id: x.id, end: g.end, along_mm: g.crossing || g.stretch, across_mm: g.shift, alone: !together }]);
  } else if (sel.type === "wall") {
    if (x.way !== "a") ({ a: g.a, b: g.b } = preview()[0] || x);
    const [a, b] = [toPx(g.a), toPx(g.b)], act = { op: "modify_wall", id: x.id };
    if (g.end !== 1) Object.assign(act, { x0: a[0], y0: a[1] });
    if (g.end !== 0) Object.assign(act, { x1: b[0], y1: b[1] });
    return runEdit([act]);
  } else if (sel.type === "opening") return runEdit([moveOpening(x, g.at, g.wall.id)]);
  else return runEdit([moveFixture(x, g.by)]);
  grip = null;
  drawEdit();
}

function gripCancel() { grip = null; drawEdit(); }

const moveWall = (w, mm) => ({ op: "move_wall", id: w.id, delta_mm: mm, alone: !together });
function moveOpening(o, centre, wall = o.wall) { const [x, y] = toPx(centre); return { op: "modify_opening", id: o.id, wall_id: wall, x, y }; }
function moveFixture(f, by) {
  const c = [0, 1].map(i => f.ring.reduce((s, p) => s + p[i], 0) / f.ring.length + by[i]), [x, y] = toPx(c);
  return { op: "modify_fixture", id: f.id, x, y };
}

function removal(s) {
  return s.type === "room" ? null : s.type === "dim" ? { op: "show_dimension", id: s.id, shown: false } : { op: { wall: "remove_walls", opening: "remove_openings", fixture: "remove_fixtures" }[s.type], ids: [s.id] };
}

window.addEventListener("keydown", (e) => {
  if (!job || on3d || working || atHome() || e.target.closest?.("input, select, textarea")) return;
  const x = item(), move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
  if (!x || sel.type === "room" || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); if (sel.type !== "dim" || x.shown) runEdit([removal(sel)]); }
  else if (move) {
    e.preventDefault();
    if (sel.type === "dim") return;
    const mm = e.shiftKey ? 100 : STEP;
    if (sel.type === "fixture") return runEdit([moveFixture(x, move.map(v => v * mm))]);
    if (sel.type === "opening") {
      const s = dot(move, x.along);
      if (Math.abs(s) > 0.5) runEdit([moveOpening(x, plus(x.at, x.along, Math.sign(s) * mm))]);
    } else if (x.way !== "a" && move[1 - along(x)]) runEdit([moveWall(x, move[1 - along(x)] * mm)]);
  }
});

// ---------- the panel for what is selected ----------
function lengthMm(text) {  // 3500, 3,5 m, 350 cm; not 9M, which is a size of door
  const m = /^\s*(\d+(?:[.,]\d+)?)\s*(mm|cm|m)?\s*$/.exec(text.replace(/(\d)[ \u00a0](?=\d)/g, "$1"));
  return m ? +m[1].replace(",", ".") * { mm: 1, cm: 10, m: 1000 }[m[2] || "mm"] : null;
}

function renderSelection() {
  const box = $("selpanel");
  if (!box) return;
  const x = item();
  box.classList.toggle("hidden", !x && tool !== "select");
  if (!x) {
    box.innerHTML = `<h3>Edit by hand</h3><div class="small muted">Click a wall, door, window, fixture or room to select it. Then drag it, or type exact measurements here. Click the number of a dimension to change it, or drag it to another place. Faint dimensions are not in the DXF and DWG.</div>`
      + (job.changed ? `<div class="row" style="margin-top:8px"><button id="startover" title="Undo brings your changes back">Start over from the plan as first read</button></div>` : "");
    if ($("startover")) $("startover").onclick = () => send("reset-scale", {}, "Starting over…");
    return;
  }
  const field = (key, name, value, unitText = "mm") => `<label class="segrow"><span>${name}</span><span class="row" style="gap:4px">
    <input type="text" class="dinput" data-sel="${key}" value="${esc(value)}" title="Press Enter to change it"> <span class="muted">${unitText}</span></span></label>`;
  let title, rows, buttons = `<button data-act="delete" title="Delete key">Delete</button>`, hint = "";
  if (sel.type === "wall") {
    const mates = x.axis ? job.items.walls.filter(w => w.axis === x.axis && w.id !== x.id).length : 0;
    title = `${x.exterior ? "Outer" : "Inner"} wall`;
    rows = field("thickness", "Thickness", round(x.thickness)) + gaps(x).map((g, i) => field(`gap${i}`, sideName(g, x.way), round(g.mm))).join("")
      + (mates ? `<label class="toggle small" style="margin-top:6px"><input type="checkbox" id="seltogether" ${together ? "checked" : ""}> Move ${mates === 1 ? "the wall" : `the ${mates} walls`} in line with it too</label>` : "");
    buttons = `<button data-act="exterior">Make it an ${x.exterior ? "inner" : "outer"} wall</button>` + buttons;
    hint = x.way === "a" ? "Drag the wall or the round handles at its ends." : "Drag the wall sideways, or drag a corner by its round handle: joined walls follow. An amber handle is an end that is joined to nothing; drag it to make the wall longer or shorter, and onto a wall to join them. Hold Ctrl when you start to pull a joined end loose, or Shift to place it freely. Arrow keys move the wall 10 mm, with Shift 100 mm.";
  } else if (sel.type === "opening") {
    title = KIND_NAMES[x.kind] || "Opening";
    rows = `<label class="segrow"><span>Type</span><select data-sel="kind">${Object.entries(KIND_NAMES).map(([k, n]) => `<option value="${k}" ${k === x.kind ? "selected" : ""}>${n}</option>`).join("")}</select></label>`
      + field("width", "Width", round(x.width)) + openingGaps(x).map((g, i) => field(`gap${i}`, `Wall ${gapName(g).toLowerCase()}`, round(g.mm))).join("");
    if (x.kind === "door") buttons = `<button data-act="side">Open to the other side</button><button data-act="hinge">Hinge on the other side</button>` + buttons;
    hint = "Drag it along the wall, or onto another wall. Hold Shift to place it freely.";
  } else if (sel.type === "fixture") {
    title = FIXTURE_NAMES[x.kind] || "Fixture";
    rows = field("length", "Length", round(x.length)) + field("depth", "Depth", round(x.depth));
    buttons = `<button data-act="turn">Turn 90°</button>` + buttons;
    hint = "Drag it. It stops against walls, unless you hold Shift.";
  } else if (sel.type === "dim") {
    const drawn = dimOf(x.id), c = job.datum?.constraints.find(c => c.id === (drawn ? x.constraint : x.id));
    title = drawn ? "Dimension" : x.kind === "angle" ? "Angle" : "Construction dimension";
    rows = x.kind === "angle" ? field("dim", "To level", valueText("angle", x.deg), "") : field("dim", "Length", round(x.mm));
    if (drawn && x.role) rows += `<div class="segrow"><span class="muted">${x.role === "decides" ? "The plan is built from this dimension." : x.role === "derived" ? "It follows from the other dimensions. Change it and it decides instead."
      : `The sheet says ${round(c?.values_mm[0] ?? x.mm)}, which does not fit the other dimensions.`}</span></div>`;
    if (drawn) rows += `<label class="toggle small" style="margin-top:6px"><input type="checkbox" id="dimshown" ${x.shown ? "checked" : ""}> Show it in the DXF and DWG</label>`;
    buttons = drawn || c?.kind !== "distance" ? "" : `<button data-act="draw">Show it on the drawing and in the DXF</button>`;
    hint = drawn ? "Click the number to change it: the walls follow. Drag it to put it somewhere else, with Shift to place it freely. Which side stays in place is set under Dimensions below."
      : "Click the number to change it: the walls follow.";
  } else {
    title = "Room";
    rows = field("name", "Name", x.name, "").replace('class="dinput"', 'class="dinput" style="width:150px"') + `<div class="segrow"><span>Area</span><span class="muted">${x.area.toString().replace(".", ",")} m²</span></div>`;
    buttons = "";
  }
  box.innerHTML = `<h3>${title}</h3>${rows}<div class="row" style="margin-top:8px">${buttons}</div>${hint ? `<div class="small muted" style="margin-top:8px">${hint}</div>` : ""}`;
  if ($("seltogether")) $("seltogether").onchange = (e) => { together = e.target.checked; };
  if ($("dimshown")) $("dimshown").onchange = (e) => runEdit([{ op: "show_dimension", id: sel.id, shown: e.target.checked }]);
  box.querySelectorAll("input[data-sel]").forEach(i => i.onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); typed(i.dataset.sel, i.value); } });
  box.querySelectorAll("select[data-sel]").forEach(i => i.onchange = () => typed(i.dataset.sel, i.value));
  box.querySelectorAll("[data-act]").forEach(b => b.onclick = () => {
    const id = sel.id;
    if (b.dataset.act === "draw") return runEdit([{ op: "show_dimension", id, shown: true }]);
    runEdit([{ delete: () => removal(sel), exterior: () => ({ op: "modify_wall", id, exterior: !x.exterior }), side: () => ({ op: "modify_opening", id, flip: "side" }),
               hinge: () => ({ op: "modify_opening", id, flip: "hinge" }), turn: () => ({ op: "modify_fixture", id, turn_deg: 90 }) }[b.dataset.act]()]);
  });
}

function typed(key, text) {
  const x = item(), id = sel.id;
  if (key === "name") { if (text.trim()) runEdit([{ op: "rename_room", x: x.at[0], y: x.at[1], name: text.trim() }]); return; }
  if (key === "kind") return runEdit([{ op: "modify_opening", id, kind: text }]);
  if (key === "dim") return changeDim(x, text.trim());
  const mm = lengthMm(text);
  if (key === "width" && mm === null && text.trim()) return runEdit([{ op: "modify_opening", id, module: text.trim() }]);  // 9M, 10/21
  if (mm === null) return toast(`"${text}" is not a length. Write for example 3500, 3,5 m or 350 cm.`, true);
  if (key === "thickness") return runEdit([{ op: "modify_wall", id, thickness_mm: mm }]);
  if (key === "width") return runEdit([{ op: "modify_opening", id, width_mm: mm }]);
  if (key === "length" || key === "depth") return runEdit([{ op: "modify_fixture", id, [`${key}_mm`]: mm }]);
  const g = (sel.type === "wall" ? gaps(x) : openingGaps(x))[+key.slice(3)], shift = (g.mm - mm) * g.side;
  if (Math.abs(shift) < 0.05) return;
  if (sel.type === "wall") runEdit([moveWall(x, shift)]);
  else { const w = wallOf(x.wall); runEdit([moveOpening(x, plus(x.at, unit(w.a, w.b), shift))]); }
}

// ---------- sending edits ----------
let toastTimer = null;
function toast(text, bad) {
  const t = $("toast");
  t.textContent = text;
  t.className = `note ${bad ? "err" : "info"}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.add("hidden"), bad ? 9000 : 6000);
}

async function send(path, body, slowText) {
  if (!job || working) return null;
  working = true;
  blamed.clear();
  $("toast").classList.add("hidden");
  const slow = setTimeout(() => busy(true, slowText), 700);  // most edits are quicker than that
  try {
    const r = await fetch(`/api/jobs/${job.id}/${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const out = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(out.detail || r.statusText);
    clearTimeout(slow);
    working = false;
    draft = null;
    show(out, false);
    return out;
  } catch (err) {
    clearTimeout(slow);
    working = false;
    busy(false);
    gripCancel();
    refuse(err.message);
    renderSelection();
    return null;
  }
}

function refuse(message) {
  const known = new Set([...job.items.walls, ...job.items.openings].map(x => x.id));
  blamed = new Set((message.match(/[A-Za-z_]+\d+/g) || []).filter(id => known.has(id)));
  drawEdit();
  toast(message.charAt(0).toUpperCase() + message.slice(1), true);
}

async function runEdit(actions) {
  const out = await send("edit", { actions }, "Updating the plan…");
  if (!out) return false;
  const notes = out.edit_notes || [], refused = notes.filter(n => n.includes("NOT done"));
  if (refused.length) { refuse(refused.map(n => n.replace(/^.*?NOT done: /, "Not done: ").replace(/; use .*$|; list_items.*$/, "")).join(" ")); return false; }
  const now = notes.map(n => /^dimension (\w+) is shown/.exec(n)?.[1]).find(Boolean);  // a construction dimension gets a new id
  if (now) select({ type: "dim", id: now });
  const followed = notes.map(n => /these dimensions followed: (.*)$/.exec(n)?.[1]).filter(Boolean);
  if (followed.length) toast(`Dimensions on the drawing that changed with it: ${followed.join(", ").replaceAll("->", "→")}`);
  return true;
}

const runDatumEdit = (payload) => send("datum/edit", payload, "Updating the plan…");
