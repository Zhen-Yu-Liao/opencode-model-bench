// Shared helpers, legend, summary table, per-benchmark dot plot, quality vs speed, settings.
const NS = "http://www.w3.org/2000/svg";
const $ = (id) => document.getElementById(id);
const MODELS = DATA.models;
const IDX = Object.fromEntries(MODELS.map((m, i) => [m.folder, i]));
const color = (f) => (IDX[f] < 8 ? `var(--s${IDX[f] + 1})` : "var(--other)");
const label = (f) => (f in IDX ? MODELS[IDX[f]].label : f);
const short = (f) => {
  const m = MODELS[IDX[f]];
  return m ? m.model + (MODELS.filter((x) => x.model === m.model).length > 1 ? ` v${m.version}` : "") : f;
};
const pct = (v) => (v == null ? "—" : (100 * v).toFixed(1) + "%");
const num = (v, d = 1) => (v == null ? "—" : Number(v).toFixed(d));
const lin = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);

function el(tag, attrs, parent) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}

function txt(parent, x, y, s, attrs) {
  const node = el("text", { x, y, ...(attrs || {}) }, parent);
  node.textContent = s;
  return node;
}

function frame(host, w, h) {
  const svg = el("svg", { viewBox: `0 0 ${w} ${h}`, role: "img" });
  host.replaceChildren(svg);
  return svg;
}

function xAxis(svg, x, y0, y1, ticks, fmt) {
  for (const t of ticks) {
    el("line", { x1: x(t), x2: x(t), y1: y0, y2: y1, class: "grid" }, svg);
    txt(svg, x(t), y1 + 14, fmt(t), { "text-anchor": "middle" });
  }
}

function html(tag, text, attrs) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
  return node;
}

function legend() {
  $("legend").replaceChildren();
  for (const m of MODELS) {
    const item = html("span");
    item.append(html("span", null, { class: "swatch", style: `background:${color(m.folder)}` }), m.label);
    $("legend").append(item);
  }
  const base = DATA.baseline ? `；配對差的基準：${label(DATA.baseline)}` : "";
  $("meta").textContent = `產生時間 ${DATA.generated}；${MODELS.length} 組模型設定${base}`;
}

function summaryTable() {
  const benches = [...new Set(DATA.table.map((r) => r.benchmark))].sort();
  const cell = Object.fromEntries(DATA.table.map((r) => [`${r.folder}|${r.benchmark}`, r]));
  const over = Object.fromEntries(DATA.overall.map((r) => [r.folder, r]));
  const speed = Object.fromEntries(DATA.speed.map((r) => [r.folder, r]));
  const cols = [...benches.map((b) => [b, (f) => cell[`${f}|${b}`]?.accuracy, (f) => cell[`${f}|${b}`]]),
    ["整體", (f) => over[f]?.acc, (f) => over[f] && { ci95: over[f].ci }],
    ["輸出 tok/s", (f) => speed[f]?.tok_s], ["首字 秒", (f) => speed[f]?.ttft, null, true]];
  const table = html("table");
  const head = table.createTHead().insertRow();
  head.append(html("th", "模型設定"), ...cols.map((c) => html("th", c[0])));
  for (const m of MODELS) {
    const row = table.insertRow();
    row.append(html("td", m.label));
    for (const [name, value, extra, lower] of cols) {
      const all = MODELS.map((x) => value(x.folder)).filter((v) => v != null);
      const v = value(m.folder);
      const best = v != null && all.length > 1 && v === (lower ? Math.min(...all) : Math.max(...all));
      const td = html("td", name.includes("tok") || lower ? num(v, name.includes("tok") ? 0 : 2) : pct(v));
      const ci = extra && extra(m.folder)?.ci95;
      if (ci) td.append(html("br"), html("small", `${pct(ci[0])}–${pct(ci[1])}`));
      if (best) td.className = "best";
      row.append(td);
    }
  }
  $("table").replaceChildren(table);
}

function dotPlot() {
  const benches = [...new Set(DATA.table.map((r) => r.benchmark))].sort();
  const n = MODELS.length, rowH = 16 + 12 * n, left = 150, w = 900;
  const svg = frame($("dots"), w, benches.length * rowH + 30);
  const x = lin(0, 1, left, w - 20);
  xAxis(svg, x, 0, benches.length * rowH, [0, 0.25, 0.5, 0.75, 1], pct);
  benches.forEach((b, i) => {
    const y0 = i * rowH;
    txt(svg, 0, y0 + rowH / 2 + 4, b, { class: "label" });
    for (const r of DATA.table.filter((t) => t.benchmark === b && t.accuracy != null)) {
      const y = y0 + 10 + 12 * IDX[r.folder];
      const tip = `${label(r.folder)}\n${b}：${pct(r.accuracy)}（${r.questions} 題，${r.scored} 次作答）`;
      if (r.ci95) el("line", { x1: x(r.ci95[0]), x2: x(r.ci95[1]), y1: y, y2: y, stroke: color(r.folder), "stroke-width": 2 }, svg);
      el("circle", { cx: x(r.accuracy), cy: y, r: 4.5, fill: color(r.folder), stroke: "var(--surface-1)", "stroke-width": 2, "data-tip": tip }, svg);
    }
  });
}

function scatter() {
  const pts = DATA.speed.map((s) => ({ ...s, acc: DATA.overall.find((o) => o.folder === s.folder)?.acc }))
    .filter((p) => p.tok_s != null && p.acc != null);
  if (!pts.length) return ($("scatter").textContent = "沒有速度抽樣資料。");
  const w = 460, h = 320, xs = pts.map((p) => p.tok_s), ys = pts.map((p) => p.acc);
  const x0 = Math.min(...xs) * 0.8, x1 = Math.max(...xs) * 1.1;
  const y0 = Math.max(0, Math.min(...ys) - 0.1), y1 = Math.min(1, Math.max(...ys) + 0.1);
  const svg = frame($("scatter"), w, h);
  const x = lin(x0, x1, 50, w - 20), y = lin(y0, y1, h - 30, 10);
  xAxis(svg, x, 10, h - 30, [0, 1, 2, 3, 4].map((i) => Math.round(x0 + ((x1 - x0) * i) / 4)), (t) => t);
  for (const t of [y0, (y0 + y1) / 2, y1]) txt(svg, 44, y(t) + 4, pct(t), { "text-anchor": "end" });
  txt(svg, w - 20, h, "輸出 tok/s（單併發中位數）", { "text-anchor": "end" });
  const front = pts.filter((p) => DATA.pareto.includes(p.folder)).sort((a, b) => a.tok_s - b.tok_s);
  el("polyline", { points: front.map((p) => `${x(p.tok_s)},${y(p.acc)}`).join(" "), fill: "none", stroke: "var(--text-secondary)", "stroke-width": 1.5, "stroke-dasharray": "4 3" }, svg);
  let last = -Infinity;
  for (const p of [...pts].sort((a, b) => y(a.acc) - y(b.acc))) {
    const tip = `${label(p.folder)}\n整體 ${pct(p.acc)}；${num(p.tok_s, 0)} tok/s`;
    el("circle", { cx: x(p.tok_s), cy: y(p.acc), r: 6, fill: color(p.folder), stroke: "var(--surface-1)", "stroke-width": 2, "data-tip": tip }, svg);
    const ly = Math.max(y(p.acc) + 4, last + 14), right = x(p.tok_s) > w - 130;
    last = ly;
    txt(svg, x(p.tok_s) + (right ? -10 : 10), ly, short(p.folder), { class: "label", "text-anchor": right ? "end" : "start" });
  }
}

function settingsTable() {
  const keys = [...new Set(MODELS.flatMap((m) => Object.keys(m.settings)))].sort();
  const table = html("table");
  table.createTHead().insertRow().append(html("th", "模型設定"), html("th", "GPU"), ...keys.map((k) => html("th", k)));
  for (const m of MODELS) {
    const row = table.insertRow();
    row.append(html("td", m.label), html("td", m.gpu), ...keys.map((k) => html("td", k in m.settings ? JSON.stringify(m.settings[k]) : "—")));
  }
  $("settings").replaceChildren(table);
}
