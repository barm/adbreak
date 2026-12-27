// @ts-nocheck
// The labelling page's editing engine: the recording's labels and suggestions, the canvas timeline (drawing,
// scrubbing, dragging edges, zoom), keyboard editing, undo and saving. Ported from the plain-JS page; the app (React,
// Astryx) owns everything around it and passes the hooks in `env`.

import Hls from "hls.js";

export const KINDS = ["ad", "double_box", "ad_read", "bumper", "credits", "paid_programming"];
/** The marks on the Game track: their field, their name and their colour. They may lie over each other and over the
 *  labels on screen (a lead-in runs into its break, an intermission has breaks inside). */
const LAYERS = {
  intermissions: { name: "intermission", rgb: "176,132,255" },
  lead_ins: { name: "lead-in", rgb: "96,190,160" },
};
const BREAKS = ["ad", "double_box"];
export const KIND_NAME = { ad: "commercial break", double_box: "double box", ad_read: "ad read", bumper: "bumper", credits: "credits", paid_programming: "paid programming" };
/** Kinds labelled only in newer recordings: a recording lists the ones it has labelled throughout (labelled_kinds). */
export const OPTIONAL_KINDS = ["bumper", "credits"];

export function fmt(t) {
  // In tenths first, so 179.96 s reads 0:03:00.0, not 0:02:60.0.
  const d = Math.round(Math.max(0, t) * 10), h = Math.floor(d / 36000), m = Math.floor(d / 600) % 60, s = (d % 600) / 10;
  return `${h}:${String(m).padStart(2, "0")}:${s.toFixed(1).padStart(4, "0")}`;
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error((await r.text()) || r.statusText);
  return r.json();
}

/** env: { canvas, video, timeEl?, capEl?, zoomEl?, status(msg, err), render(), toggleLayout(), kindTag(tag|null),
 *  crumb(text), active(): boolean } */
export function createEngine(env) {
  const v = env.video, tl = env.canvas;
  let alive = true, hls = null;
  const offs = [];
  function on(target, type, fn, opts) { target.addEventListener(type, fn, opts); offs.push(() => target.removeEventListener(type, fn, opts)); }
  function renderList() { env.render(); }
  const KIND_RGB = { double_box: [76, 177, 245], ad_read: [245, 165, 36], bumper: [214, 64, 159], credits: [151, 131, 101] };
  const KIND_COLOR = { ad: "var(--ad)", double_box: "var(--double)", ad_read: "var(--adread)", bumper: "var(--bumper)", credits: "var(--credits)", paid_programming: "var(--paid)" };
  const SOURCE_COLOR = { captions: "#12a594" };
  // The visible stretch of the timeline: from vs, vspan seconds long (continuous zoom; see zoomAt).
  const MIN_SPAN = 5;
  let vs = 0, vspan = 1;
  // Pointer state: scrubbing (dragging the playhead), the time under the pointer (skim line), and play state to restore.
  let scrubbing = false, hoverT = null, resume = false;
  let S = null; // { id, labels, sources, cues, covered, dur }
  let sel = null, pending = null, saveTimer = null, drag = null, dragMate = null;
  // A stretch chosen with [ and ] or a drag along the time ruler: X excludes it, ⌫ includes it again.
  let range = null, rangeFrom = null, rangeMark = null;
  // A new label being dragged out on the labels row: where the drag began, and where it is now.
  let newFrom = null, newTo = null, newTrack = "screen";
  // Whether the edge being dragged has moved.
  let dragged = false;

  function status(msg, err) { env.status(msg, !!err); }
  const VARS = { "--ad": "#e5484d", "--double": "#4cb1f5", "--adread": "#f5a524", "--paid": "#8e4ec6", "--bumper": "#d6409f", "--credits": "#978365", "--dim": "#9a9aa6", "--line": "#2c2c34", "--warn": "#f5a524", "--accent": "#3e63dd" };
  function cssVar(c) { const m = /^var\((--[a-z]+)\)$/.exec(c); if (m) return VARS[m[1]] || c; return c; }
  function cssVarOld(c) { return c.startsWith("var(") ? getComputedStyle(document.documentElement).getPropertyValue(c.slice(4, -1)).trim() : c; }

  function cueAt(t) {
    const c = S.cues; let lo = 0, hi = c.length - 1, found = null;
    while (lo <= hi) { const mid = (lo + hi) >> 1; if (c[mid].start <= t) { found = c[mid]; lo = mid + 1; } else hi = mid - 1; }
    return found && t < found.end ? found : null;
  }

  // ---- timeline ----
  const ROW = 28, NAME = 136, TOP = 18;
  // What each timeline row is, for its ⓘ popover.
  const ROW_INFO = {
    labels: ["On screen", "Your labels of what is on screen, one at a time: red commercial break (the programme is gone), blue double box (the programme shrunk beside an ad), amber ad read (advertising over the full-screen programme), pink bumper, brown credits, purple paid programming. Drag on empty space for a new one, drag an edge to move it. A dashed outline: Claude's, until you confirm it (C)."],
    model: ["The model: on screen", "What the model finds on screen, coloured like the labels above it. Select one and press A to take it as a label. Scored on a model that has not seen this recording, once you have labelled it."],
    game: ["Game", "Your marks in a game. Violet: the intermission (halftime, the break between periods). Green: a lead-in, from the end of the last play before a break to the break. They lie over the labels on screen, which are placed as usual. Drag on empty space for a new one: a lead-in if it ends where a commercial break starts, otherwise an intermission. P marks a lead-in from the playhead to the next break."],
    "game-model": ["The model: game", "What the installed model finds, as a recorder would: intermissions (violet), and around the breaks what can be offered to skip, before one (green) and after one (grey-green). It may have learned from this recording, so it can look better here than on a new one. Select one and press A to take it as a mark."],
    show: ["Show", "The show the recording is of: from where it starts, after whatever was on before, to where it ends and something else begins (the postgame show, the news, the next show). Drag its ends, or press B (beginning) and E (end) at the playhead; ⇧B if it was already on when the recording started, ⇧E if it was still on when it stopped. Dashed: not marked yet."],
    cuts: ["Cuts and edges", "Grey: shot cuts, where one frame is unlike the one before. White: moments both black and silent, which networks put between ads and around breaks. Snapping (N) goes to them, and ↑ ↓ jump between them."],
    break: ["break", "Output: how likely each second is a commercial break (brighter is more likely), from every input: the picture, captions, black, silence and edges. Its runs, snapped to black-and-silent edges, are the model's commercial breaks."],
    "double box": ["double box", "Output: how likely each second is a double box (the programme shrunk beside an ad), from the picture alone averaged over ±5 s. Weak until more double boxes are labelled."],
    "ad read": ["ad read", "Output: how likely each second is an ad read (advertising over the full-screen programme), from the picture alone averaged over ±5 s. Weak until more ad reads are labelled."],
    picture: ["picture", "Input: how much each second's picture looks like an ad, from the image model (MobileCLIP2) and a classifier trained on the labels. One picture a second; brighter is more ad-like."],
    captions: ["captions", "Input: captions on screen each second (filled), roll-up captions as live shows use them (taller), and a new cue starting (tick). Ads are captioned less, and pop on rather than roll up."],
    black: ["black", "Input: how much of each second the picture was black."],
    silence: ["silence", "Input: how much of each second the sound was silent."],
  };
  // Whether the model's details (its outputs and inputs, each second) are shown: for looking into why, not to label.
  let details = localStorage.getItem("adbreak.details") === "on";
  function setDetails(on) { details = on; localStorage.setItem("adbreak.details", on ? "on" : "off"); env.render(); draw(); }
  // The Game track's marks, and what the model finds of the same: intermissions first, so lead-ins are drawn over them.
  function gameSpans() {
    return Object.entries(LAYERS).flatMap(([layer, { name, rgb }]) => (S.labels[layer] || []).map((x, i) => ({ start: x.start, end: x.end, author: x.author, layer, i, name, rgb })));
  }
  function foundSpans() {
    const f = S.found || {};
    return [
      ...(f.intermissions || []).map((x) => ({ ...x, layer: "intermissions", ...LAYERS.intermissions })),
      ...(f.around || []).map((x) => (x.after ? { ...x, layer: null, name: "after a break", rgb: "132,150,146" } : { ...x, layer: "lead_ins", ...LAYERS.lead_ins })),
    ];
  }
  // The timeline's rows, top to bottom, each with its y and height: the labels in three tracks, each over what the
  // model finds of the same, the cuts, then the model's details when open. `gap`: space above.
  function rows() {
    const model = S.sources.find((x) => x.name === "model");
    const r = [
      { id: "labels", name: "On screen", type: "spans", track: "screen", label: true, spans: S.labels.breaks, h: ROW },
      { id: "model", name: "model", type: "spans", spans: model ? model.breaks : [], source: model ? "model" : null, sub: true, h: 19 },
      { id: "game", name: "Game", type: "spans", track: "game", spans: gameSpans(), h: ROW, gap: 8 },
      { id: "game-model", name: "model", type: "spans", found: true, spans: foundSpans(), sub: true, h: 19 },
      { id: "show", name: "Show", type: "show", track: "show", h: ROW, gap: 8 },
      { id: "cuts", name: "cuts, edges", type: "cuts", h: 12, gap: 8 },
      { id: "details", name: "", type: "toggle", h: 20, gap: 4 },
    ];
    if (details) {
      // The outputs each second: commercial break, then the other kinds the model has.
      r.push({ name: "break", type: "heat", track: null, data: "probability", color: [229, 72, 77], h: 10 });
      for (const k of ["double_box", "ad_read", "bumper", "credits"]) if (S.tracks && S.tracks.kinds && S.tracks.kinds[k]) r.push({ name: KIND_NAME[k], type: "heat", kindTrack: k, color: KIND_RGB[k], h: 10 });
      r.push({ name: "picture", type: "heat", data: "picture", color: [229, 72, 77], h: 14, gap: 8 });
      r.push({ name: "captions", type: "captions", h: 14 });
      r.push({ name: "black", type: "heat", data: "black", color: [200, 200, 210], h: 12 });
      r.push({ name: "silence", type: "heat", data: "silent", color: [62, 99, 221], h: 12 });
    }
    let y = TOP;
    for (const row of r) { row.id = row.id || row.name; y += row.gap || 0; row.y = y; y += row.h + 2; }
    return r;
  }
  function clampView() {
    vspan = Math.min(Math.max(vspan, MIN_SPAN), Math.max(S.dur, MIN_SPAN));
    vs = Math.min(Math.max(vs, 0), Math.max(S.dur - vspan, 0));
  }
  function view() {
    clampView();
    // While playing (not scrubbing), page along so the playhead stays in view.
    const t = v.currentTime || 0;
    if (!v.paused && !scrubbing && (t > vs + vspan * 0.95 || t < vs)) { vs = t - vspan * 0.1; clampView(); }
    return [vs, vs + vspan];
  }
  // Show the stretch a..b on the timeline (zoom and pan), with a margin either side.
  function focusSpan(a, b) {
    const len = Math.max(b - a, 1), pad = Math.max(len * 0.15, 10);
    vspan = len + 2 * pad; vs = a - pad; clampView(); draw();
  }
  // Zoom by `factor` (<1 in, >1 out) keeping time `anchor` where it is on screen.
  function zoomAt(factor, anchor) {
    const old = vspan;
    vspan = old * factor; clampView();
    vs = anchor - (anchor - vs) * (vspan / old); clampView();
    draw();
  }
  function geometry() {
    const w = tl.clientWidth, all = rows(), last = all[all.length - 1];
    const h = last.y + last.h + 6;
    return { w, h, x: (t, [a, b]) => NAME + (t - a) / (b - a) * (w - NAME - 6), t: (x, [a, b]) => a + (x - NAME) / (w - NAME - 6) * (b - a) };
  }

  function draw() {
    if (!S) return;
    const g = geometry(), dpr = devicePixelRatio || 1, vw = view();
    if (tl.width !== g.w * dpr || tl.height !== g.h * dpr) { tl.width = g.w * dpr; tl.height = g.h * dpr; tl.style.height = g.h + "px"; }
    const c = tl.getContext("2d"); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, g.w, g.h);
    c.font = "12px -apple-system, system-ui, sans-serif"; c.textBaseline = "middle";
    // ticks
    const span = vw[1] - vw[0], steps = [1, 5, 10, 30, 60, 300, 600, 1800, 3600];
    const step = steps.find((s) => span / s <= 12) || 3600;
    c.fillStyle = cssVar("var(--dim)"); c.strokeStyle = cssVar("var(--line)");
    for (let t = Math.ceil(vw[0] / step) * step; t <= vw[1]; t += step) {
      const x = g.x(t, vw); c.beginPath(); c.moveTo(x, TOP - 4); c.lineTo(x, g.h); c.stroke();
      c.fillText(fmt(t).replace(/\.\d$/, ""), x + 3, 8);
    }
    const px = (g.w - NAME - 6) / span;
    const secs = (fn) => { for (let t = Math.max(0, Math.floor(vw[0])); t < Math.min(S.dur, vw[1]); t++) fn(t, g.x(t, vw)); };
    const T = S.tracks || {};
    for (const r of rows()) {
      if (r.type === "toggle") continue; // a button, which the app draws
      const y = r.y, mid = y + r.h / 2;
      if (r.track) { c.fillStyle = "rgba(255,255,255,0.05)"; c.fillRect(0, y - 1, g.w, r.h + 2); }
      const stale = r.source && isStale(r.source);
      c.fillStyle = r.track ? "#fff" : cssVar("var(--dim)");
      c.font = (r.track ? "600 12px" : "11px") + " -apple-system, system-ui, sans-serif";
      c.fillText(r.name + (stale ? " ⚠︎" : ""), r.sub ? 18 : 6, mid); c.font = "12px -apple-system, system-ui, sans-serif";
      // The rest stays right of the names.
      c.save(); c.beginPath(); c.rect(NAME, 0, g.w - NAME, g.h); c.clip();

      if (r.type === "heat") {
        const v = r.kindTrack ? T.kinds[r.kindTrack] : T[r.data], col = r.color;
        if (v) secs((t, x) => { const a = (v[t] || 0) / 100; if (a > 0.02) { c.fillStyle = `rgba(${col[0]},${col[1]},${col[2]},${a})`; c.fillRect(x, y, Math.max(1, px), r.h); } });
        else { c.fillStyle = cssVar("var(--dim)"); c.fillText("run adbreak features / adbreak-ml evaluate", NAME + 6, mid); }
      }
      if (r.type === "captions") {
        const vis = T.caption_visible, roll = T.caption_roll_up, nw = T.caption_new;
        if (vis) secs((t, x) => {
          if (vis[t]) { const tall = roll && roll[t]; c.fillStyle = SOURCE_COLOR.captions; c.fillRect(x, tall ? y : y + 4, Math.max(1, px), tall ? r.h : r.h - 8); }
          if (nw && nw[t] && px > 2) { c.fillStyle = "#fff"; c.fillRect(x, y, 1, 3); }
        });
        else secs((t, x) => { if (S.covered[t]) { c.fillStyle = SOURCE_COLOR.captions; c.fillRect(x, y + 4, Math.max(1, px), r.h - 8); } });
      }
      if (r.type === "cuts") for (const [list, colour, w, hh] of [[T.cuts, "rgba(255,255,255,0.35)", 1, r.h - 4], [T.edges, "#fff", 1.5, r.h]]) {
        c.fillStyle = colour;
        for (const e of list || []) if (e >= vw[0] && e <= vw[1]) c.fillRect(g.x(e, vw) - w / 2, y + r.h - hh, w, hh);
      }
      if (r.type === "show") drawShow(c, g, vw, y, r.h);
      if (r.spans) r.spans.forEach((sp, j) => {
        if (sp.end < vw[0] || sp.start > vw[1]) return;
        const x0 = Math.max(NAME, g.x(sp.start, vw)), x1 = Math.min(g.w - 6, g.x(sp.end, vw));
        const top = y + (r.track ? 3 : 2), hh = r.h - 2 * (top - y);
        c.fillStyle = sp.rgb ? `rgb(${sp.rgb})` : cssVar(KIND_COLOR[sp.kind || "ad"]);
        c.globalAlpha = r.track ? 0.9 : 0.65; c.fillRect(x0, top, Math.max(2, x1 - x0), hh); c.globalAlpha = 1;
        if (r.track || r.sub) {
          // Labels that touch: a dark gap at the join, so two kinds side by side read as two labels.
          if (r.track && j > 0 && Math.abs(r.spans[j - 1].end - sp.start) < 0.05 && x0 > NAME) { c.fillStyle = "#111114"; c.fillRect(x0 - 1, top, 2, hh); }
          // Its kind written on it, where it fits (the selected one shows its kind with a menu caret instead).
          const name = sp.name || KIND_NAME[sp.kind || "ad"], tw = c.measureText(name).width;
          if (!(r.label && sel && sel.label && sel.i === j) && x1 - x0 > tw + 12) {
            c.fillStyle = r.sub ? "rgba(255,255,255,0.85)" : "rgba(0,0,0,0.75)"; c.font = "11px -apple-system, system-ui, sans-serif";
            c.fillText(name, x0 + 6, top + hh / 2 + 0.5); c.font = "12px -apple-system, system-ui, sans-serif";
          }
        }
        // Claude's labels, until a person confirms or edits them: a dashed outline.
        if (r.track && sp.author === "claude") { c.strokeStyle = "rgba(255,255,255,0.85)"; c.setLineDash([3, 3]); c.strokeRect(x0 + 0.5, top + 0.5, Math.max(2, x1 - x0) - 1, hh - 1); c.setLineDash([]); }
        const isSel = sel && ((sel.label && r.label && sel.i === j) || (sel.source && sel.source === r.source && sel.i === j) || (sel.layer && r.track === "game" && sel.layer === sp.layer && sel.i === sp.i) || (sel.found && r.found && sel.i === j));
        if (isSel) { c.strokeStyle = "#fff"; c.lineWidth = 2; c.strokeRect(x0, top - 1, Math.max(2, x1 - x0), hh + 2); c.lineWidth = 1; }
      });
      c.restore();
    }
    // A label being dragged out: its span on the labels row.
    if (newFrom !== null && newTo !== null && newTo !== newFrom) {
      const lr = rows().find((r) => r.track === newTrack), x0 = Math.max(NAME, g.x(Math.min(newFrom, newTo), vw)), x1 = Math.min(g.w - 6, g.x(Math.max(newFrom, newTo), vw));
      c.globalAlpha = 0.55; c.fillStyle = newTrack === "game" ? `rgb(${LAYERS[stretchLayer(newFrom, newTo)].rgb})` : cssVar(KIND_COLOR.ad); c.fillRect(x0, lr.y + 3, Math.max(2, x1 - x0), lr.h - 6); c.globalAlpha = 1;
      c.strokeStyle = "#fff"; c.setLineDash([4, 3]); c.strokeRect(x0, lr.y + 3, Math.max(2, x1 - x0), lr.h - 6); c.setLineDash([]);
    }
    // Before and after the show, the tracks above it are dimmed: what is there isn't it.
    const show = rows().find((r) => r.track === "show"), { from, to } = showSpan();
    for (const [a, b] of [[0, from], [to, S.dur]]) {
      const x = Math.max(NAME, g.x(a, vw)), x1 = Math.min(g.w - 6, g.x(b, vw));
      if (b - a > 0.5 && x1 > x) { c.fillStyle = "rgba(17,17,20,0.5)"; c.fillRect(x, TOP, x1 - x, show.y - TOP - 4); }
    }
    // Excluded parts: hatched grey over the whole timeline, so it's clear nothing there counts.
    for (const x of S.labels.excluded || []) {
      const x0 = Math.max(NAME, g.x(x.start, vw)), x1 = Math.min(g.w - 6, g.x(x.end, vw));
      if (x1 <= x0) continue;
      const hh = g.h - TOP;
      c.fillStyle = "rgba(20,20,24,0.55)"; c.fillRect(x0, TOP, x1 - x0, hh);
      c.strokeStyle = "rgba(255,255,255,0.12)"; c.beginPath();
      for (let hx = x0 - hh; hx < x1; hx += 8) { c.moveTo(Math.max(hx, x0), TOP + Math.max(0, x0 - hx)); c.lineTo(Math.min(hx + hh, x1), TOP + Math.min(hh, x1 - hx)); }
      c.stroke();
      c.fillStyle = cssVar("var(--dim)"); c.font = "11px -apple-system, system-ui, sans-serif";
      if (x1 - x0 > 90) c.fillText("excluded", x0 + 6, TOP + 10);
      c.font = "12px -apple-system, system-ui, sans-serif";
    }
    // The chosen stretch: a band over the whole timeline, with its edges.
    if (range) {
      const x0 = Math.max(NAME, g.x(range.a, vw)), x1 = Math.min(g.w - 6, g.x(range.b, vw));
      if (x1 > x0) {
        c.fillStyle = "rgba(120,170,255,0.16)"; c.fillRect(x0, TOP, x1 - x0, g.h - TOP);
        c.strokeStyle = "rgba(120,170,255,0.9)"; c.beginPath(); c.moveTo(x0, TOP); c.lineTo(x0, g.h); c.moveTo(x1, TOP); c.lineTo(x1, g.h); c.stroke();
      }
    }
    // A stretch's one marked end, waiting for the other.
    if (rangeMark && !range) { c.strokeStyle = "rgba(120,170,255,0.9)"; c.setLineDash([4, 3]); const mx = g.x(rangeMark.t, vw); c.beginPath(); c.moveTo(mx, TOP); c.lineTo(mx, g.h); c.stroke(); c.setLineDash([]); }
    // pending start, playhead
    if (pending !== null) { c.strokeStyle = cssVar("var(--ad)"); c.setLineDash([4, 3]); const x = g.x(pending.t, vw); c.beginPath(); c.moveTo(x, TOP); c.lineTo(x, g.h); c.stroke(); c.setLineDash([]); }
    const x = g.x(v.currentTime || 0, vw); c.strokeStyle = "#fff"; c.beginPath(); c.moveTo(x, 0); c.lineTo(x, g.h); c.stroke();
    placeKindMenu(g, vw);
    // Skim line: where the pointer is, with its time.
    if (hoverT !== null && !scrubbing && hoverT >= vw[0] && hoverT <= vw[1]) {
      const hx = g.x(hoverT, vw);
      c.strokeStyle = "rgba(255,255,255,0.35)"; c.beginPath(); c.moveTo(hx, TOP - 4); c.lineTo(hx, g.h); c.stroke();
      const label = fmt(hoverT), w = c.measureText(label).width + 8, lx = Math.min(hx + 4, g.w - w);
      c.fillStyle = "rgba(0,0,0,0.75)"; c.fillRect(lx, 0, w, 16); c.fillStyle = "#fff"; c.fillText(label, lx + 4, 8);
    }
    if (env.zoomEl) env.zoomEl.textContent = vspan >= S.dur - 0.5 ? "whole recording · scroll over the timeline to zoom" : `showing ${fmt(vspan).replace(/\.\d$/, "")} · scroll to zoom, sideways to move along`;
  }

  // The show, as far as it is marked: from the recording's start and to its end until then.
  function showSpan() {
    const { show_start: start, show_end: end } = S.labels;
    return { start, end, from: start ? start.at : 0, to: end ? end.at : S.dur };
  }
  // The show's bar, from where it starts to where it ends; dashed until both are marked, each end saying what it is.
  function drawShow(c, g, vw, y, h) {
    const { start, end, from, to } = showSpan(), marked = start || end;
    const xs = g.x(from, vw), xe = g.x(to, vw), x0 = Math.max(NAME, xs), x1 = Math.min(g.w - 6, xe);
    const inView = (x) => x >= NAME - 1 && x <= g.w, clock = (t) => fmt(t).replace(/\.\d$/, "");
    c.font = "11px -apple-system, system-ui, sans-serif";
    if (x1 > x0) {
      if (marked) { c.fillStyle = "rgba(255,214,102,0.32)"; c.fillRect(x0, y + 3, x1 - x0, h - 6); }
      c.strokeStyle = marked ? "rgba(255,214,102,0.9)" : "rgba(255,255,255,0.3)";
      c.setLineDash([start, end].some((e) => !e || e.author === "claude") ? [3, 3] : []); c.strokeRect(x0 + 0.5, y + 3.5, x1 - x0 - 1, h - 7); c.setLineDash([]);
      const left = !start ? (inView(xs) ? "starts? drag, or press B" : "starts? press B there") : start.at < 0.5 ? "already on when the recording starts" : `starts ${clock(start.at)}`;
      const right = !end ? (inView(xe) ? "ends? drag, or press E" : "ends? press E there") : end.at >= S.dur - 0.5 ? "still on when the recording stops" : `ends ${clock(end.at)}`;
      const lw = c.measureText(left).width, rw = c.measureText(right).width, room = x1 - x0;
      // Each where it fits: both, else the one that is marked (or in view).
      const both = room > lw + rw + 40, one = room > Math.max(lw, rw) + 24, leftFirst = inView(xs) && (!inView(xe) || (start && !end));
      const text = (words, x, on) => { c.fillStyle = on ? "#fff" : cssVar("var(--dim)"); c.fillText(words, x, y + h / 2 + 0.5); };
      if (both || (one && leftFirst)) text(left, x0 + 10, start);
      if (both || (one && !leftFirst)) text(right, x1 - rw - 10, end);
    }
    // The ends' handles, when they are in view.
    for (const [x, on, dx] of [[xs, start, 0], [xe, end, -3]]) if (inView(x)) { c.fillStyle = on ? "rgb(255,214,102)" : "rgba(255,255,255,0.5)"; c.fillRect(Math.min(Math.max(x, NAME), g.w - 6) + dx, y + 1, 3, h - 2); }
    // The selected end: a white one.
    const chosen = sel && (sel.layer === "show_start" ? xs : sel.layer === "show_end" ? xe : null);
    if (typeof chosen === "number" && inView(chosen)) { c.fillStyle = "#fff"; c.fillRect(Math.min(Math.max(chosen, NAME + 1), g.w - 7) - 2, y, 5, h); }
    c.font = "12px -apple-system, system-ui, sans-serif";
  }

  function hit(ev) {
    const g = geometry(), vw = view(), r = tl.getBoundingClientRect();
    const x = ev.clientX - r.left, y = ev.clientY - r.top;
    const t = Math.min(S.dur, Math.max(0, g.t(x, vw)));
    const row = rows().find((r) => y >= r.y && y < r.y + r.h + 2);
    const tol = 5 * (vw[1] - vw[0]) / (g.w - NAME);
    // The time ruler along the top: where stretches are chosen.
    return { t, x, row, tol, ruler: y < TOP };
  }

  // Pointer: drag a selected break's edge to move it; otherwise press and drag anywhere to scrub. Clicking a span
  // selects it. Hovering shows a skim line with the time under the pointer.
  // The label edge under the pointer, in the labels row: where two labels meet, the side the pointer is on picks
  // which (left: the earlier one's end; right: the later one's start).
  function edgeAt(h) {
    if (!h.row || !h.row.track) return null;
    if (h.row.track === "show") {
      const { from, to } = showSpan(), a = Math.abs(h.t - from), b = Math.abs(h.t - to);
      if (Math.min(a, b) >= 1.5 * h.tol) return null;
      return a < b ? { layer: "show_start", i: 0, edge: "start" } : { layer: "show_end", i: 0, edge: "end" };
    }
    let best = null;
    h.row.spans.forEach((b, i) => {
      // On the Game track, where marks lie over each other: not one too narrow to see it move (zoom in for that), and
      // the selected one's edges first.
      if (b.layer && b.end - b.start < 3 * h.tol) return;
      const chosen = b.layer && sel && sel.layer === b.layer && sel.i === b.i;
      for (const edge of ["start", "end"]) {
        const d = Math.abs(h.t - b[edge]);
        if (d >= h.tol) continue;
        const inside = edge === "start" ? h.t >= b.start : h.t <= b.end;
        const score = d - (inside ? h.tol : 0) - (chosen ? 2 * h.tol : 0);
        if (!best || score < best.score) best = { layer: b.layer, i: b.layer ? b.i : i, edge, score };
      }
    });
    return best;
  }
  function isShow(layer) { return layer === "show_start" || layer === "show_end"; }
  // The selected mark on the Game or Show track.
  function mark() { return !sel || !sel.layer ? null : isShow(sel.layer) ? S.labels[sel.layer] || null : (S.labels[sel.layer] || [])[sel.i] || null; }
  // The Game track's mark under `t` (or within `tol`): a lead-in before the intermission it may lie over.
  function gameAt(spans, t, tol = 0) {
    for (let j = spans.length - 1; j >= 0; j--) if (spans[j].start <= t && t < spans[j].end) return j;
    let best = -1, d = tol;
    spans.forEach((x, j) => { const e = Math.min(Math.abs(t - x.start), Math.abs(t - x.end)); if (e < d) { d = e; best = j; } });
    return best;
  }
  // A break's start moved: the lead-in that ran up to it still does.
  function follow(from, to) { for (const x of S.labels.lead_ins || []) if (Math.abs(x.end - from) < 0.05 && to - x.start >= 0.5) x.end = to; }
  on(tl, "pointerdown", (ev) => {
    if (!S || ev.button !== 0) return;
    const h = hit(ev);
    // A little left of the timeline too: the show's start is grabbed at its very edge.
    if (h.x < NAME - 6) return;
    tl.setPointerCapture(ev.pointerId);
    if (h.ruler) {
      // Drag along the time ruler to choose a stretch (a click just moves the playhead there).
      rangeFrom = snap(h.t); range = null; rangeMark = null; draw(); return;
    }
    const e = edgeAt(h);
    if (e && e.layer) {
      sel = { layer: e.layer, i: e.i }; drag = e.edge; dragMate = null; dragged = false;
      resume = !v.paused; v.pause(); renderList(); return;
    }
    if (e) {
      sel = { label: true, i: e.i }; drag = e.edge; dragged = false;
      // A label touching this edge (back to back) moves with it, unless ⌥ is held.
      const b = S.labels.breaks[e.i];
      const m = ev.altKey ? -1 : S.labels.breaks.findIndex((x, j) => j !== e.i && Math.abs(e.edge === "start" ? x.end - b.start : x.start - b.end) < 0.05);
      dragMate = m >= 0 ? S.labels.breaks[m] : null;
      // Paused while the edge moves (the picture follows it), playing again after if it was.
      resume = !v.paused; v.pause();
      renderList(); return;
    }
    if (h.row && h.row.label && !S.labels.breaks.some((b) => b.start <= h.t && h.t < b.end)) {
      // Empty space on the labels row: drag out a new label (a click just moves the playhead there).
      newTrack = "screen"; newFrom = snap(h.t); newTo = newFrom; sel = null; resume = !v.paused; v.pause(); seek(newFrom); renderList(); return;
    }
    if (h.row && h.row.track === "game" && gameAt(h.row.spans, h.t, h.tol / 2) < 0) {
      // On the Game track: a lead-in or an intermission.
      newTrack = "game"; newFrom = snap(h.t); newTo = newFrom; sel = null; resume = !v.paused; v.pause(); seek(newFrom); renderList(); return;
    }
    if (h.row && h.row.spans) {
      const game = h.row.track === "game" || h.row.found;
      const j = game ? gameAt(h.row.spans, h.t, h.tol / 2) : h.row.spans.findIndex((s) => s.start <= h.t && h.t < s.end);
      if (j >= 0) sel = h.row.label ? { label: true, i: j } : h.row.found ? { found: true, i: j } : game ? { layer: h.row.spans[j].layer, i: h.row.spans[j].i } : { source: h.row.source, i: j };
      else if (h.row.label) sel = null;
    }
    if (h.row && h.row.track === "show") {
      // The nearer of the show's marked ends.
      const { start, end } = showSpan(), near = [["show_start", start], ["show_end", end]].filter(([, e]) => e).sort((a, b) => Math.abs(a[1].at - h.t) - Math.abs(b[1].at - h.t))[0];
      sel = near ? { layer: near[0], i: 0 } : null;
    }
    scrubbing = true; resume = !v.paused; v.pause();
    seek(snap(h.t)); renderList();
  });
  on(tl, "pointermove", (ev) => {
    if (!S) return;
    const h = hit(ev);
    hoverT = h.x >= NAME ? h.t : null;
    tl.style.cursor = drag || (h.x >= NAME && edgeAt(h)) ? "col-resize" : "crosshair";
    if (rangeFrom !== null) {
      const u = snap(h.t);
      range = { a: Math.min(rangeFrom, u), b: Math.max(rangeFrom, u) };
    } else if (newFrom !== null && newTrack === "game") {
      newTo = snap(h.t); seek(newTo, true);
    } else if (newFrom !== null) {
      // Not across another label: stop at the nearest one on either side.
      const prev = S.labels.breaks.filter((b) => b.end <= newFrom + 1e-6).reduce((m, b) => Math.max(m, b.end), 0);
      const next = S.labels.breaks.filter((b) => b.start >= newFrom - 1e-6).reduce((m, b) => Math.min(m, b.start), S.dur);
      newTo = Math.max(prev, Math.min(next, snap(h.t)));
      seek(newTo, true);
    } else if (drag && sel && isShow(sel.layer)) {
      // The start before the end, and at the recording's own ends: already on, or still on.
      const { from, to } = showSpan(), u = snap(h.t), start = sel.layer === "show_start";
      S.labels[sel.layer] = { at: start ? Math.max(0, Math.min(to - 1, u)) : Math.min(S.dur, Math.max(from + 1, u)), author: "human" }; dragged = true;
      seek(S.labels[sel.layer].at, true);
    } else if (drag && sel && sel.layer) {
      // Stay a stretch, and stop at the neighbours of the same kind.
      const x = mark(), others = S.labels[sel.layer].filter((o) => o !== x), u = snap(h.t);
      if (drag === "start") x.start = Math.max(others.filter((o) => o.end <= x.start + 1e-6).reduce((m, o) => Math.max(m, o.end), 0), Math.min(u, x.end - 0.5));
      else x.end = Math.min(others.filter((o) => o.start >= x.end - 1e-6).reduce((m, o) => Math.min(m, o.start), S.dur), Math.max(u, x.start + 0.5));
      x.author = "human"; dragged = true;
      seek(x[drag], true);
    } else if (drag && sel) {
      dragged = true;
      // Stay a break, and stop at the neighbouring labels.
      const b = S.labels.breaks[sel.i], mate = dragMate;
      const others = S.labels.breaks.filter((x, j) => j !== sel.i && x !== mate);
      const prev = others.filter((x) => x.end <= b.start + 1e-6).reduce((m, x) => Math.max(m, x.end), 0);
      const next = others.filter((x) => x.start >= b.end - 1e-6).reduce((m, x) => Math.min(m, x.start), S.dur);
      // Snapped, but not to the label's own edges or its mate's (they're moving with it).
      const u = snap(h.t, b) === (mate && (drag === "start" ? mate.end : mate.start)) ? h.t : snap(h.t, b);
      const was = b.start;
      if (drag === "start") {
        // With a label ending here, the shared edge moves both, keeping each at least 0.1 s.
        b.start = mate ? Math.max(mate.start + 0.1, Math.min(u, b.end - 0.1)) : Math.max(prev, Math.min(u, b.end - 0.1));
        if (mate) mate.end = b.start;
        follow(was, b.start);
      } else {
        b.end = mate ? Math.min(mate.end - 0.1, Math.max(u, b.start + 0.1)) : Math.min(next, Math.max(u, b.start + 0.1));
        if (mate) mate.start = b.end;
      }
      seek(b[drag], true);
    } else if (scrubbing) {
      seek(snap(h.t), true);
    }
    draw();
  });
  function endPointer() {
    if (newFrom !== null) {
      const a = Math.min(newFrom, newTo), e = Math.max(newFrom, newTo);
      newFrom = null; newTo = null;
      if (e - a >= 0.5) { if (newTrack === "game") addStretch(a, e); else addBreak(a, e); }
      else draw();
      if (resume) v.play();
    }
    if (rangeFrom !== null) {
      const from = rangeFrom; rangeFrom = null;
      if (!range || range.b - range.a < 0.5) { range = null; seek(from); draw(); }
      else { status(`${fmt(range.a)}–${fmt(range.b)} chosen: X exclude (bad quality) · ⌫ include again · Esc cancel`); draw(); }
    }
    if (drag) {
      drag = null; dragMate = null; seek(v.currentTime);
      // A press on an edge without moving it only selects (the show's end, not marked yet, stays so).
      if (dragged) changed(); else { if (sel && sel.layer && !mark()) sel = null; renderList(); draw(); }
      if (resume) v.play();
    }
    if (scrubbing) { scrubbing = false; seek(v.currentTime); if (resume) v.play(); }
  }
  on(tl, "pointerup", endPointer);
  on(tl, "pointercancel", endPointer);
  on(tl, "pointerleave", () => { hoverT = null; draw(); });

  // The selected label's kind, written on it with a caret (the app draws it): where it goes, or null.
  function placeKindMenu(g, vw) {
    const b = sel && sel.label ? S.labels.breaks[sel.i] : null;
    if (!b || b.end < vw[0] || b.start > vw[1]) { env.kindTag(null); return; }
    const x0 = Math.max(NAME, g.x(b.start, vw)), x1 = Math.min(g.w - 6, g.x(b.end, vw));
    const text = KIND_NAME[b.kind || "ad"];
    // About as wide as the tag draws (a small ghost button: its text and caret).
    const w = 7.5 * text.length + 44, clear = 12;
    // Only inside the label, with its edges clear to grab; on one too narrow (zoomed out), none: its colour says the
    // kind, and K, right-click or the panel change it.
    if (x1 - x0 < w + 2 * clear) { env.kindTag(null); return; }
    // top: the label bar's centre line (the app centres the tag on it).
    env.kindTag({ left: x0 + clear, top: rows()[0].y + ROW / 2, text, i: sel.i });
  }
  // Splits label `i` at `t` into two of the same kind and selects the second half (to change its kind, say).
  function splitBreak(i, t) {
    const b = S.labels.breaks[i];
    if (!(t - b.start >= 0.5 && b.end - t >= 0.5)) return status("split inside the label, at least half a second from its ends", true);
    S.labels.breaks.splice(i, 1, { ...b, end: t }, { ...b, start: t });
    sel = { label: true, i: i + 1 };
    changed();
    status(`split at ${fmt(t)}`);
  }
  function deleteBreak(i) { S.labels.breaks.splice(i, 1); sel = null; changed(); }
  function closeMenu() {}
  // Label `i`'s menu items (Astryx menu options); `at`: where it was right-clicked, offered as a split point.
  function labelMenu(i, at) {
    const b = S.labels.breaks[i], t = v.currentTime || 0;
    // Each kind with its number key (the app shows `shortcut` as a key hint).
    const items = [{ type: "section", title: "Kind", items: KINDS.map((k, n) => ({ label: `${(b.kind || "ad") === k ? "✓ " : "  "}${KIND_NAME[k]}`, shortcut: String(n + 1), onClick: () => { b.kind = k; changed(); } })) }, { type: "divider" }];
    const inside = (u) => u !== null && u !== undefined && u - b.start >= 0.5 && b.end - u >= 0.5;
    if (inside(at)) items.push({ label: `Split here (${fmt(at)})`, onClick: () => splitBreak(i, at) });
    if (inside(t)) items.push({ label: `Split at the playhead (${fmt(t)})`, shortcut: "S", onClick: () => splitBreak(i, t) });
    items.push({ label: "Delete", variant: "destructive", shortcut: "⌫", onClick: () => deleteBreak(i) });
    return items;
  }
  // The time ruler's menu: exclude or include a chosen stretch, remove an exclusion, exclude before or after the playhead.
  function excludeMenu(at) {
    const t = v.currentTime || 0, ex = S.labels.excluded || [];
    const set = (spans) => { S.labels.excluded = spans; changed(); };
    if (range) {
      const span = `${fmt(range.a)}–${fmt(range.b)}`;
      return [
        { label: `Mark ${span} as the intermission`, shortcut: "H", onClick: markIntermission },
        { label: `Exclude ${span} (bad quality)`, onClick: () => applyRange("excluded") },
        { label: `Include ${span} again`, onClick: () => applyRange("included") },
      ];
    }
    const hereEx = ex.find((e) => e.start <= at && at < e.end);
    const items = [];
    if (hereEx) items.push({ label: `Remove this exclusion (${fmt(hereEx.start)}–${fmt(hereEx.end)})`, onClick: () => set(ex.filter((e) => e !== hereEx)) });
    items.push(
      { label: `Exclude everything before ${fmt(t)}`, onClick: () => set([...ex.filter((e) => e.start >= t), { start: 0, end: t }].sort((a, b) => a.start - b.start)) },
      { label: `Exclude everything after ${fmt(t)}`, onClick: () => set([...ex.filter((e) => e.end <= t), { start: t, end: S.dur }].sort((a, b) => a.start - b.start)) },
    );
    if (ex.length) items.push({ label: "Clear exclusions", onClick: () => set([]) });
    return items;
  }
  // The Show track's menu.
  function showMenu(at) {
    const t = v.currentTime || 0, { start, end } = showSpan();
    return [
      { label: `The show starts here (${fmt(at)})`, onClick: () => markShow("show_start", at) },
      { label: `The show ends here (${fmt(at)})`, onClick: () => markShow("show_end", at) },
      { type: "divider" },
      { label: `Starts at the playhead (${fmt(t)})`, shortcut: "B", onClick: () => markShow("show_start", t) },
      { label: `Ends at the playhead (${fmt(t)})`, shortcut: "E", onClick: () => markShow("show_end", t) },
      { label: "Already on when the recording started", shortcut: "⇧B", onClick: () => markShow("show_start", 0) },
      { label: "Still on when the recording stopped", shortcut: "⇧E", onClick: () => markShow("show_end", S.dur) },
      ...(start || end ? [{ type: "divider" }] : []),
      ...[["starts", "show_start", start], ["ends", "show_end", end]].filter(([, , e]) => e && e.author === "claude").map(([verb, , e]) => ({ label: `Confirm where the show ${verb}`, onClick: () => { e.author = "human"; changed(); } })),
      ...(start ? [{ label: "Remove the start", variant: "destructive", onClick: () => markShow("show_start", null) }] : []),
      ...(end ? [{ label: "Remove the end", variant: "destructive", onClick: () => markShow("show_end", null) }] : []),
    ];
  }
  // The menu for a right-click over the timeline, or null for none: a label's (selecting it), or the time ruler's.
  function menuAt(ev) {
    if (!S) return null;
    const h = hit(ev);
    if (h.ruler) return excludeMenu(h.t);
    if (h.row && h.row.track === "show") return showMenu(h.t);
    if (h.row && (h.row.track === "game" || h.row.found)) {
      const j = gameAt(h.row.spans, h.t, h.tol / 2), x = h.row.spans[j];
      if (!x) return null;
      sel = h.row.found ? { found: true, i: j } : { layer: x.layer, i: x.i }; renderList(); draw();
      const span = `${fmt(x.start)}–${fmt(x.end)}`;
      if (h.row.found) return x.layer ? [{ label: `Mark ${span} as ${x.layer === "intermissions" ? "the intermission" : "a lead-in"}`, shortcut: "A", onClick: acceptFound }] : null;
      return [
        ...(x.author === "claude" ? [{ label: `Confirm this ${x.name} (${span})`, shortcut: "C", onClick: () => { mark().author = "human"; changed(); } }] : []),
        { label: `Delete this ${x.name}`, variant: "destructive", shortcut: "⌫", onClick: removeMark },
      ];
    }
    if (h.row && h.row.source) {
      const j = h.row.spans.findIndex((b) => b.start <= h.t && h.t < b.end);
      if (j < 0) return null;
      sel = { source: h.row.source, i: j }; renderList(); draw();
      return [{ label: `Label it: ${KIND_NAME[h.row.spans[j].kind || "ad"]}`, shortcut: "A", onClick: () => key("a") }];
    }
    if (!h.row || !h.row.label) return null;
    const j = S.labels.breaks.findIndex((b) => b.start <= h.t && h.t < b.end);
    if (j < 0) return null;
    sel = { label: true, i: j }; renderList(); draw();
    return labelMenu(j, h.t);
  }

  // A learned source trained against other labels than the dataset's current ones (labels edited or recordings added
  // since): its results are out of date until `uv run adbreak-ml evaluate`.
  function isStale(name) {
    const src = S.sources.find((s) => s.name === name);
    return !!(src && src.trained_on && S.fingerprint && src.trained_on !== S.fingerprint);
  }
  // Over the timeline, as in Final Cut Pro: scrolling up or down (or a pinch, sent as ctrl+wheel) zooms around the
  // pointer, a sideways swipe pans. Which one is settled when the swipe starts, so a slanted one doesn't do both.
  let swipe = null, swipeAt = 0;
  on(tl, "wheel", (ev) => {
    if (!S) return;
    ev.preventDefault();
    const h = hit(ev), g = geometry();
    if (!swipe || ev.timeStamp - swipeAt > 150) swipe = Math.abs(ev.deltaX) > Math.abs(ev.deltaY) ? "pan" : "zoom";
    swipeAt = ev.timeStamp;
    if (ev.ctrlKey || ev.altKey || swipe === "zoom") {
      const anchor = h.x >= NAME ? h.t : (vs + vspan / 2);
      zoomAt(Math.exp(ev.deltaY * (ev.ctrlKey ? 0.01 : 0.002)), anchor);
    } else {
      vs += ev.deltaX * vspan / (g.w - NAME); clampView(); draw();
    }
  }, { passive: false });
  // A pinch anywhere else on the page zooms the timeline too (not the page), around the playhead.
  on(window, "wheel", (ev) => {
    if (!S || !env.active() || !ev.ctrlKey || tl.contains(ev.target)) return;
    ev.preventDefault();
    zoomAt(Math.exp(ev.deltaY * 0.01), v.currentTime || 0);
  }, { passive: false });
  // Safari sends pinches as gesture events: around the pointer over the timeline, else the playhead.
  let gestureSpan = null, gestureAnchor = 0;
  on(window, "gesturestart", (ev) => {
    if (!S || !env.active()) return;
    ev.preventDefault(); gestureSpan = vspan;
    const h = tl.contains(ev.target) ? hit(ev) : null;
    gestureAnchor = h && h.x >= NAME ? h.t : v.currentTime || 0;
  });
  on(window, "gesturechange", (ev) => { if (gestureSpan) { ev.preventDefault(); zoomAt((gestureSpan / ev.scale) / vspan, gestureAnchor); } });
  on(window, "gestureend", (ev) => { if (gestureSpan) { ev.preventDefault(); gestureSpan = null; } });

  // ---- editing ----
  // `quick`: while scrubbing, seek to the nearest keyframe if the browser can (much faster); the exact frame on release.
  function seek(t, quick) {
    t = Math.max(0, Math.min(S.dur, t));
    if (quick && v.fastSeek) v.fastSeek(t); else v.currentTime = t;
    draw();
  }
  function overlaps(a, b, skip) { return S.labels.breaks.some((x, i) => i !== skip && a < x.end && x.start < b); }
  function addBreak(start, end, kind) {
    if (end - start < 0.5) return status("a break needs at least half a second", true);
    if (overlaps(start, end, -1)) return status("that would overlap a labelled break", true);
    S.labels.breaks.push({ start, end, kind: kind || "ad" });
    S.labels.breaks.sort((a, b) => a.start - b.start);
    sel = { label: true, i: S.labels.breaks.findIndex((b) => b.start === start) };
    changed();
  }
  function edges() {
    const e = [];
    for (const r of rows()) for (const s of r.spans || []) e.push(s.start, s.end);
    for (const m of [S.labels.show_start, S.labels.show_end]) if (m) e.push(m.at);
    for (const x of (S.tracks && S.tracks.edges) || []) e.push(x);
    for (const x of (S.tracks && S.tracks.cuts) || []) e.push(x);
    return e.sort((a, b) => a - b);
  }
  // Snapping, as in Final Cut Pro (N): a moved time goes to the nearest cut, black-and-silent edge or label edge
  // within SNAP_PX of it on screen. `skip`: a label not to snap to (the one being dragged).
  let snapping = localStorage.getItem("adbreak.snap") !== "off";
  const SNAP_PX = 8;
  function snap(t, skip) {
    if (!snapping || !S) return t;
    const g = geometry(), vw = view(), tol = SNAP_PX * (vw[1] - vw[0]) / (g.w - NAME);
    const pts = [...((S.tracks && S.tracks.cuts) || []), ...((S.tracks && S.tracks.edges) || [])];
    for (const b of S.labels.breaks) if (b !== skip) pts.push(b.start, b.end);
    let best = t, d = tol;
    for (const x of pts) if (Math.abs(x - t) < d) { d = Math.abs(x - t); best = x; }
    return best;
  }
  function setSnapping(on) {
    snapping = on; localStorage.setItem("adbreak.snap", on ? "on" : "off");
    status(on ? "snapping on (N)" : "snapping off (N)"); env.render();
  }
  // Undo: the labels (breaks and reviewed parts) after each change, to step back and forth through.
  let undoStack = [], redoStack = [];
  function snapshot() { return JSON.stringify({ breaks: S.labels.breaks, reviewed: S.labels.reviewed, excluded: S.labels.excluded || [], intermissions: S.labels.intermissions, lead_ins: S.labels.lead_ins, show_start: S.labels.show_start, show_end: S.labels.show_end, labelled_kinds: S.labels.labelled_kinds || [] }); }
  function undo(redo) {
    const from = redo ? redoStack : undoStack, to = redo ? undoStack : redoStack;
    if (!from.length) return status(redo ? "nothing to redo" : "nothing to undo");
    to.push(snapshot());
    const s = JSON.parse(from.pop());
    S.labels.breaks = s.breaks; S.labels.reviewed = s.reviewed; S.labels.excluded = s.excluded; S.labels.intermissions = s.intermissions; S.labels.lead_ins = s.lead_ins; S.labels.show_start = s.show_start; S.labels.show_end = s.show_end; S.labels.labelled_kinds = s.labelled_kinds;
    sel = null; pending = null; closeMenu();
    last = snapshot();
    renderList(); draw();
    clearTimeout(saveTimer); status(redo ? "redone; unsaved…" : "undone; unsaved…");
    saveTimer = setTimeout(save, 500);
  }
  let last = null;
  // A label is known by where it is and its kind: one added, moved or re-kinded here becomes the labeller's.
  function sig(b) { return `${b.start}|${b.end}|${b.kind || "ad"}`; }
  function changed() {
    // Labels this change made or altered are a person's (one placed by Claude stays Claude's until then, or until C).
    const before = new Set(last === null ? [] : JSON.parse(last).breaks.map(sig));
    for (const b of S.labels.breaks) if (!before.has(sig(b))) b.author = "human";
    // Using bumper or credits in a recording says it labels them throughout (switch it off in the panel if not).
    const used = OPTIONAL_KINDS.filter((k) => S.labels.breaks.some((b) => b.kind === k));
    const have = S.labels.labelled_kinds || [];
    if (used.some((k) => !have.includes(k))) S.labels.labelled_kinds = [...new Set([...have, ...used])];
    const now = snapshot();
    if (last !== null && now !== last) { undoStack.push(last); redoStack = []; if (undoStack.length > 200) undoStack.shift(); }
    last = now;
    renderList(); draw();
    clearTimeout(saveTimer); status("unsaved…");
    saveTimer = setTimeout(save, 500);
  }
  // One save at a time: an edit made while a save is under way is saved after it, naming the version it returned
  // (two saves in flight would both name the same version, and the server would refuse the second).
  let saving = false, saveAgain = false;
  async function save() {
    if (saving) { saveAgain = true; return; }
    saving = true;
    const id = S.id;
    try {
      // Name the version this page loaded: the server refuses a save over labels changed since (another tab, say).
      const r = await fetch(`/api/recordings/${id}/labels`, { method: "PUT", headers: { "content-type": "application/json", "if-match": S.version || "" }, body: JSON.stringify(S.labels) });
      if (!r.ok) throw new Error(await r.text() || r.statusText);
      const saved = await r.json();
      if (S.id !== id) return;
      S.version = r.headers.get("x-labels-version") || S.version;
      S.labels.reviewed = saved.reviewed; status(saveAgain ? "unsaved…" : "saved"); draw();
      // Scores against the edited labels, for the row popovers.
      api(`/api/recordings/${id}`).then((d) => { if (S.id === id) S.scores = d.scores || {}; }).catch(() => {});
    } catch (e) { saveAgain = false; status("not saved: " + e.message, true); }
    finally {
      saving = false;
      if (saveAgain && S.id === id) { saveAgain = false; save(); } else saveAgain = false;
    }
  }

  // Spans as sorted, non-overlapping lists: add a stretch (merging what it touches), or take one out.
  function addSpan(list, a, b) {
    const out = [];
    for (const x of [...list, { start: a, end: b }].sort((p, q) => p.start - q.start)) {
      const last = out[out.length - 1];
      if (last && x.start <= last.end + 0.05) last.end = Math.max(last.end, x.end);
      else out.push({ start: x.start, end: x.end });
    }
    return out;
  }
  function cutSpan(list, a, b) {
    const out = [];
    for (const x of list) {
      if (x.end <= a || x.start >= b) { out.push(x); continue; }
      if (x.start < a) out.push({ start: x.start, end: a });
      if (x.end > b) out.push({ start: b, end: x.end });
    }
    return out;
  }
  // Acting on the chosen stretch: "excluded" (bad quality: never scored or trained on) or "included" (again).
  function applyRange(what) {
    if (!range) return;
    const { a, b } = range, ex = S.labels.excluded || [];
    S.labels.excluded = what === "excluded" ? addSpan(ex, a, b) : cutSpan(ex, a, b);
    status(`${fmt(a)}–${fmt(b)}: ${what}`);
    range = null; rangeMark = null; changed();
  }
  // The chosen stretch is an intermission (halftime, the break between periods), in place of any it overlaps.
  function markIntermission() {
    if (!range) return;
    const { a, b } = range;
    range = null; rangeMark = null; addMark("intermissions", a, b);
  }
  // The plays are over at `t`: the lead-in to the next break starts there, in place of any it overlaps.
  function markLeadIn(t) {
    const next = S.labels.breaks.find((x) => x.end > t && BREAKS.includes(x.kind || "ad"));
    if (!next || next.start <= t + 0.5) return status(next ? "a break is on: go to where the last play before it is over" : "no break after this", true);
    addMark("lead_ins", t, next.start);
  }
  // A mark on the Game track, in place of any of its kind it overlaps, selected.
  function addMark(layer, start, end) {
    const x = { start, end, author: "human" };
    S.labels[layer] = [...(S.labels[layer] || []).filter((o) => o.end <= start || o.start >= end), x].sort((p, q) => p.start - q.start);
    sel = { layer, i: S.labels[layer].indexOf(x) }; changed();
    status(`${fmt(start)}–${fmt(end)}: ${LAYERS[layer].name}`);
  }
  // The labelled commercial break (or double box) starting within `tol` seconds of `t`.
  function breakStart(t, tol) {
    const d = (x) => Math.abs(x.start - t), near = S.labels.breaks.filter((x) => BREAKS.includes(x.kind || "ad") && d(x) <= tol).sort((a, b) => d(a) - d(b));
    return near.length ? near[0].start : null;
  }
  // A stretch dragged out on the Game track: up to a break's start it is a lead-in, otherwise an intermission.
  function stretchLayer(a, b) { return breakStart(Math.max(a, b), Math.max(1, vspan / 400)) === null ? "intermissions" : "lead_ins"; }
  function addStretch(a, b) {
    if (stretchLayer(a, b) === "lead_ins") {
      const at = breakStart(b, Math.max(1, vspan / 400));
      if (at - a >= 0.5) return addMark("lead_ins", a, at);
    }
    if (b - a < 60) { draw(); return status("a lead-in ends where a commercial break starts; an intermission is at least a minute long", true); }
    addMark("intermissions", a, b);
  }
  // Takes the selected thing the model found on the Game track as a mark: a lead-in up to the labelled break there.
  function acceptFound() {
    const x = foundSpans()[sel.i];
    if (!x) return;
    if (!x.layer) return status("what follows a break is labelled on screen: a bumper (4), an ad read (3)…", true);
    const end = x.layer === "lead_ins" ? breakStart(x.end, 10) ?? x.end : x.end;
    if (end - x.start >= 0.5) addMark(x.layer, x.start, end);
  }
  // The selected mark, gone. The last of its kind removed: nobody has looked, rather than that there are none.
  function removeMark() {
    if (isShow(sel.layer)) { const which = sel.layer; sel = null; return markShow(which, null); }
    const left = S.labels[sel.layer].filter((_, i) => i !== sel.i);
    S.labels[sel.layer] = left.length ? left : undefined; sel = null; changed();
  }
  // The show starts (`show_start`; 0: it was already on when the recording started) or is over (`show_end`; the
  // recording's end: still on when it stopped) at `t`; null: not marked.
  function markShow(which, t) {
    const { from, to } = showSpan(), start = which === "show_start", what = start ? "starts" : "ends";
    if (t === null) { S.labels[which] = undefined; status(`where the show ${what}: not marked`); return changed(); }
    if (start ? t > to - 1 : t < from + 1) return status(start ? "the show starts before it ends" : "go to where the show ends first", true);
    const at = start && t < 0.5 ? 0 : Math.min(t, S.dur);
    S.labels[which] = { at, author: "human" };
    status(at === 0 ? "already on when the recording starts" : at >= S.dur - 0.5 ? "still on when the recording stops" : `${fmt(at)}: the show ${what}`); changed();
  }
  // Ready for training: the whole recording counts (less what is excluded), or none of it does. Stored as the
  // reviewed parts, which scoring and training read.
  function readiness() {
    const done = S.labels.reviewed.reduce((a, r) => a + r.end - r.start, 0);
    return done >= S.dur - 1 ? "ready" : done > 0 ? `${Math.round((100 * done) / S.dur)}% reviewed` : "not ready";
  }
  function setReady(on) {
    S.labels.reviewed = on ? [{ start: 0, end: S.dur }] : [];
    status(on ? "ready: the whole recording counts, less what is excluded" : "not ready: not scored or trained on");
    changed();
  }

  function key(k, shift, alt) {
    // I and O mark a label's in and out, as in Final Cut Pro; [ and ] mark a stretch to exclude.
    const t = v.currentTime || 0;
    const b = sel && sel.label ? S.labels.breaks[sel.i] : null;
    switch (k) {
      case " ": v.paused ? v.play() : v.pause(); break;
      case "ArrowLeft": seek(t - (alt ? 60 : shift ? 10 : 1)); break;
      case "ArrowRight": seek(t + (alt ? 60 : shift ? 10 : 1)); break;
      case ",": v.pause(); seek(t - 1 / 29.97); break;
      case ".": v.pause(); seek(t + 1 / 29.97); break;
      case "[": case "]": {
        // A stretch's start or end at the playhead: with the other end marked (or a stretch chosen), it's chosen.
        const which = k === "[" ? "a" : "b";
        if (range) {
          const a = which === "a" ? t : range.a, e = which === "b" ? t : range.b;
          range = a < e - 0.5 ? { a, b: e } : null;
          if (!range) rangeMark = { which, t };
        } else if (rangeMark && rangeMark.which !== which && Math.abs(rangeMark.t - t) >= 0.5) {
          range = { a: Math.min(rangeMark.t, t), b: Math.max(rangeMark.t, t) }; rangeMark = null;
        } else {
          rangeMark = { which, t };
        }
        if (range) status(`${fmt(range.a)}–${fmt(range.b)} chosen: X exclude (bad quality) · ⌫ include again · Esc cancel`);
        else status(`stretch ${which === "a" ? "start" : "end"} at ${fmt(t)}: press ${which === "a" ? "]" : "["} at its ${which === "a" ? "end" : "start"}`);
        draw();
        break;
      }
      case "i": case "I": case "o": case "O": {
        const edge = k === "i" || k === "I" ? "start" : "end";
        // A new break marked by one edge: the other key completes it (either order).
        if (pending !== null && pending.edge !== edge) { const p = pending.t; pending = null; addBreak(Math.min(p, t), Math.max(p, t)); break; }
        // With a break selected, move its edge here, if that leaves it a break (start before end, no overlap);
        // otherwise (e.g. [ at or after the selected break's end) start marking a new break here.
        const m = sel && LAYERS[sel.layer] ? mark() : null;
        if (m && pending === null) {
          const [a2, b2] = edge === "start" ? [t, m.end] : [m.start, t];
          if (b2 - a2 >= 0.5 && !S.labels[sel.layer].some((x) => x !== m && a2 < x.end && x.start < b2)) { m[edge] = t; m.author = "human"; changed(); break; }
        }
        if (b && pending === null) {
          const [a2, b2] = edge === "start" ? [t, b.end] : [b.start, t];
          if (a2 < b2 && !overlaps(a2, b2, sel.i)) { if (edge === "start") follow(b.start, t); b[edge] = t; changed(); break; }
        }
        pending = { edge, t }; sel = null; renderList();
        status(`new label ${edge}s at ${fmt(t)}: press ${edge === "start" ? "O" : "I"} at its ${edge === "start" ? "end" : "start"}`); draw();
        break;
      }
      case "a": case "A":
        if (sel && sel.found) acceptFound();
        else if (sel && sel.source) {
          // The suggestion's own kind (the model's double boxes, ad reads, credits…); one without a kind, as the logo detector's,
          // is a commercial break.
          const s = S.sources.find((x) => x.name === sel.source).breaks[sel.i];
          const kind = KINDS.includes(s.kind) ? s.kind : "ad";
          addBreak(s.start, s.end, kind);
          status(`accepted: ${KIND_NAME[kind]}`);
        }
        else status("select a suggestion on the timeline first", true);
        break;
      case "s": case "S":
        if (b) splitBreak(sel.i, t); else status("select a label to split", true);
        break;
      case "c": case "C": {
        if (mark()) {
          // On the Game track: confirm this mark, then the next of Claude's there.
          const x = mark(), at = x.start;
          if (x.author === "claude") { x.author = "human"; changed(); }
          if (isShow(sel.layer)) { status(`where the show ${sel.layer === "show_start" ? "starts" : "ends"}: checked`); break; }
          const left = gameSpans().filter((o) => o.author === "claude").sort((p, q) => p.start - q.start), next = left.find((o) => o.start > at);
          if (!next) { status(left.length ? `no more of Claude's marks after here (${left.length} earlier)` : "every mark on the Game track is checked"); break; }
          sel = { layer: next.layer, i: next.i }; focusSpan(next.start, next.end); seek(Math.max(0, next.start - 3));
          status(`Claude's ${next.name}: C confirms it, or edit it (${left.length} to check)`); renderList(); draw();
          break;
        }
        // Claude's labels: confirm the selected one as right (it becomes yours), then go to the next one to check.
        if (b && b.author === "claude") { b.author = "human"; changed(); }
        const from = b ? b.end : t, i = S.labels.breaks.findIndex((x) => x.author === "claude" && x.start >= from - 0.05);
        const n = S.labels.breaks.filter((x) => x.author === "claude").length;
        if (i < 0) { status(n ? `no more of Claude's labels after here (${n} earlier)` : "every label is checked"); break; }
        sel = { label: true, i }; focusSpan(S.labels.breaks[i].start, S.labels.breaks[i].end); seek(Math.max(0, S.labels.breaks[i].start - 3));
        status(`Claude's ${KIND_NAME[S.labels.breaks[i].kind || "ad"]}: C confirms it, or edit it (${n} to check)`);
        renderList(); draw();
        break;
      }
      case "1": case "2": case "3": case "4": case "5": case "6":
        // The selected label's kind, by its place in KINDS (1 commercial break … 6 paid programming).
        if (b) { b.kind = KINDS[Number(k) - 1]; status(`${KIND_NAME[b.kind]}`); changed(); }
        else status("select a label to set its kind", true);
        break;
      case "k": case "K":
        if (b) { b.kind = KINDS[(KINDS.indexOf(b.kind || "ad") + 1) % KINDS.length]; changed(); }
        break;
      case "Backspace": case "Delete":
        if (b) { S.labels.breaks.splice(sel.i, 1); sel = null; changed(); }
        else if (mark()) removeMark();
        else if (range) applyRange("included");
        break;
      case "x": case "X":
        if (range) applyRange("excluded");
        else status("mark a stretch with [ and ] (or drag along the time ruler) to exclude it", true);
        break;
      case "h": case "H":
        if (range) markIntermission();
        else status("mark a stretch with [ and ] (or drag along the time ruler) to make it the intermission", true);
        break;
      case "p": case "P": markLeadIn(t); break;
      case "b": case "B": markShow("show_start", shift ? 0 : t); break;
      case "e": case "E": markShow("show_end", shift ? S.dur : t); break;
      case "n": case "N": setSnapping(!snapping); break;
      case "d": case "D": setDetails(!details); break;
      // Next and previous edit (a cut, an edge, a label's or a source's edge), as in Final Cut Pro.
      case "ArrowDown": { const e = edges().find((x) => x > t + 0.05); if (e !== undefined) seek(e); break; }
      case "ArrowUp": { const e = edges().reverse().find((x) => x < t - 0.05); if (e !== undefined) seek(e); break; }
      case "=": case "+": zoomAt(0.5, t); break;
      case "-": case "_": zoomAt(2, t); break;
      case "\\": env.toggleLayout(); break;
      case "?": env.shortcuts(); break;
      case "Escape":
        // Cancel whatever was under way (a stretch, a half-marked label), and its message with it; with nothing
        // under way, stop playback. Either way the selection goes.
        if (pending !== null || range || rangeMark) status("");
        else v.pause();
        sel = null; pending = null; range = null; rangeMark = null; renderList(); draw(); break;
      default: return false;
    }
    return true;
  }
  on(window, "keydown", (ev) => {
    if (!env.active() || /INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName) || document.activeElement.isContentEditable) return;
    // ⌘Z undoes a change to the labels, ⌘⇧Z redoes it.
    if ((ev.metaKey || ev.ctrlKey) && (ev.key === "z" || ev.key === "Z")) { ev.preventDefault(); undo(ev.shiftKey); return; }
    if (ev.metaKey || ev.ctrlKey) return;
    if (key(ev.key, ev.shiftKey, ev.altKey)) ev.preventDefault();
  });
  function tick() {
    if (S && env.active()) {
      if (env.timeEl) env.timeEl.textContent = fmt(v.currentTime || 0);
      const c = cueAt(v.currentTime || 0);
      if (env.capEl) { env.capEl.textContent = c ? c.text : ""; env.capEl.hidden = !c; }
      draw();
    }
    if (alive) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
  on(window, "resize", draw);

  // ---- loading ----
  async function attach(url) {
    if (hls) { hls.destroy(); hls = null; }
    if (v.canPlayType("application/vnd.apple.mpegurl")) { v.src = url; return; }
    hls = new Hls({ maxBufferLength: 30 }); hls.loadSource(url); hls.attachMedia(v);
  }
  async function loadCaptions(id) {
    try {
      const r = await fetch(`/files/${id}/captions.vtt`);
      if (!r.ok) return;
      const text = await r.text();
      const ts = (s) => s.split(":").reduce((a, x) => a * 60 + parseFloat(x), 0);
      const cues = [];
      const re = /([\d:.]+) --> ([\d:.]+)[^\n]*\n((?:.+\n?)*)/g;
      let m;
      while ((m = re.exec(text))) cues.push({ start: ts(m[1]), end: ts(m[2]), text: m[3].trim() });
      const covered = new Uint8Array(Math.ceil(S.dur) + 1);
      for (const c of cues) for (let s = Math.floor(c.start); s < Math.min(Math.ceil(c.end), covered.length); s++) covered[s] = 1;
      S.cues = cues; S.covered = covered; draw();
    } catch { /* captions are optional */ }
  }
  async function load(id) {
    status("loading…");
    sel = null; pending = null;
    const d = await api(`/api/recordings/${encodeURIComponent(id)}`);
    const sources = d.suggestions ? d.suggestions.sources : [];
    undoStack = []; redoStack = [];
    S = { id, labels: d.labels, sources, scores: d.scores || {}, version: d.version || "", fingerprint: d.fingerprint || "", cues: [], covered: new Uint8Array(0), dur: d.labels.recording.duration };
    // The loaded state, in the same form as every later one, so undoing back to it keeps every field.
    last = snapshot();
    vs = 0; vspan = Math.max(S.dur, 1);
    const r = d.labels.recording;
    env.crumb(`${r.title} · ${r.channel} ${r.network} · ${new Date(r.start).toLocaleString()}`);
    await attach(`/files/${id}/index.m3u8`);
    loadCaptions(id);
    api(`/api/recordings/${id}/inputs`).then((t) => { S.tracks = t; draw(); env.render(); }).catch(() => {});
    api(`/api/recordings/${id}/found`).then((f) => { if (S.id === id) { S.found = f; draw(); } }).catch(() => {});
    status(sources.length ? "" : `no suggestions yet: run  adbreak suggest ${id}`);
    renderList(); draw();
  }

  // ---- what a row is, for its info popover ----
  function info(name) {
    const src = S.sources.find((s) => s.name === name), sc = S.scores && S.scores[name], [title, text] = ROW_INFO[name] || [name, "An output of the model, each second."];
    const key = name, out = { title, text, details: [], warning: null, score: null };
    if (name === "labels") out.details.push(`${S.labels.breaks.length} labels${S.labels.notes ? " · " + S.labels.notes : ""}`);
    if (name === "game") out.details.push(`${(S.labels.intermissions || []).length} intermissions · ${(S.labels.lead_ins || []).length} lead-ins`);
    if (src && isStale(key)) out.warning = "Stale: trained before the labels last changed. Run uv run adbreak-ml evaluate in ml/ to retrain.";
    else if (src && !src.trained_on && key === "model") out.warning = "Trained before training was tracked: treat as stale.";
    if (src) {
      out.details.push(`${src.breaks.length} breaks${src.detail ? " · " + src.detail : ""}`);
      if (sc) out.score = sc;
      else if (!S.labels.reviewed.length) out.details.push("No labels reviewed yet, so no score.");
    }
    return out;
  }

  return {
    load,
    key: (k, shift = false, alt = false) => key(k, shift, alt),
    undo: (redo = false) => undo(redo),
    draw: () => draw(),
    state: () => S,
    selection: () => sel,
    rows: () => (S ? rows().map((r) => ({ id: r.id, name: r.name, y: r.y, h: r.h, toggle: r.type === "toggle", stale: !!(r.source && isStale(r.source)) })) : []),
    details: () => details,
    setDetails,
    info,
    menuAt,
    snapping: () => snapping,
    setSnapping,
    labelMenu: (i) => labelMenu(i, null),
    select(i, edge) {
      const b = S.labels.breaks[i];
      sel = { label: true, i };
      if (edge) { focusSpan(b[edge] - 35, b[edge] + 35); seek(b[edge]); } else { focusSpan(b.start, b.end); seek(b.start); }
      renderList(); draw();
    },
    setKind(i, k) { S.labels.breaks[i].kind = k; changed(); },
    deleteBreak,
    setNotes(text) { S.labels.notes = text; changed(); },
    /** Whether an optional kind (bumper, credits) is labelled throughout this recording. */
    labelsKind: (k) => !!S && (S.labels.labelled_kinds || []).includes(k),
    setLabelsKind(k, on) {
      const have = (S.labels.labelled_kinds || []).filter((x) => x !== k);
      S.labels.labelled_kinds = on ? [...have, k] : have;
      if (!on && S.labels.breaks.some((b) => b.kind === k)) status(`${KIND_NAME[k]} labels remain; they'll switch it back on`, true);
      changed();
    },
    /** Where the show starts or ends (`which`: show_start, show_end): the playhead, the recording's own start or end
     *  (already on, still on), or not marked. */
    markShow: (which, where) => markShow(which, where === "playhead" ? v.currentTime || 0 : where === "all of it" ? (which === "show_start" ? 0 : S.dur) : null),
    seekShow: (which) => { if (S.labels[which]) seek(S.labels[which].at); },
    /** Not a game: nothing in it is live play (an empty list of intermissions, against none at all: nobody has looked). */
    notAGame: () => !!S && !!S.labels.intermissions && !S.labels.intermissions.length,
    setNotAGame(on) { S.labels.intermissions = on ? [] : undefined; changed(); },
    readiness: () => (S ? readiness() : ""),
    setReady,
    stale: (name) => isStale(name),
    destroy() { alive = false; for (const off of offs) off(); if (hls) hls.destroy(); v.pause(); v.removeAttribute("src"); v.load(); },
  };
}
