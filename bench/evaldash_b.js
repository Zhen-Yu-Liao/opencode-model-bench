// Paired differences, category heatmap, latency ECDF, answer outcomes, correctness matrix, start-up.
function pairedPlot() {
  let rows = DATA.paired.filter((r) => r.diff != null);
  $("paired-note").textContent = DATA.baseline
    ? `基準：${label(DATA.baseline)}。只比兩者都有計分的同一批題目；大於 0 代表比基準好，區間跨過 0 代表差距不明確。`
    : "只有一組模型設定，沒有可比較的對象。";
  if (!rows.length) return;
  rows = rows.flatMap((r, i) => (i === 0 || rows[i - 1].folder !== r.folder ? [{ head: r.folder }, r] : [r]));
  const w = 460, rowH = 18, left = 150, h = rows.length * rowH + 30;
  const lim = Math.max(0.05, ...rows.filter((r) => !r.head).flatMap((r) => (r.ci || [r.diff]).map(Math.abs)));
  const svg = frame($("paired"), w, h);
  const x = lin(-lim, lim, left, w - 15);
  xAxis(svg, x, 0, rows.length * rowH, [-lim, -lim / 2, 0, lim / 2, lim], (t) => `${t > 0 ? "+" : ""}${(100 * t).toFixed(0)} pp`);
  el("line", { x1: x(0), x2: x(0), y1: 0, y2: rows.length * rowH, stroke: "var(--text-secondary)" }, svg);
  rows.forEach((r, i) => {
    const y = i * rowH + rowH / 2;
    if (r.head) return txt(svg, 0, y + 4, short(r.head), { class: "label", "font-weight": 600 });
    txt(svg, 12, y + 4, r.bench, { class: "label" });
    if (r.ci) el("line", { x1: x(r.ci[0]), x2: x(r.ci[1]), y1: y, y2: y, stroke: color(r.folder), "stroke-width": 2 }, svg);
    const tip = `${label(r.folder)} − 基準\n${r.bench}：${(100 * r.diff).toFixed(1)} 個百分點` +
      (r.ci ? `（${(100 * r.ci[0]).toFixed(1)} 至 ${(100 * r.ci[1]).toFixed(1)}）` : "") + `\n${r.n} 題`;
    el("rect", { x: x(r.diff) - 4, y: y - 4, width: 8, height: 8, rx: 2, fill: color(r.folder), "data-tip": tip }, svg);
  });
}

function heatmap() {
  const table = html("table");
  table.createTHead().insertRow().append(html("th", "題組 · 類別"), ...MODELS.map((m) => html("th", m.label)));
  for (const key of DATA.heat.rows) {
    const row = table.insertRow();
    row.append(html("td", key));
    for (const m of MODELS) {
      const c = DATA.heat.cells[m.folder]?.[key];
      const td = html("td", c ? `${pct(c[0] / c[1])}` : "—");
      if (c) {
        const p = Math.round((100 * c[0]) / c[1]);
        td.style.background = `color-mix(in oklab, var(--seq-1) ${p}%, var(--seq-0))`;
        td.style.color = p > 55 ? "var(--surface-1)" : "var(--text-primary)";
        td.append(html("small", ` ${c[1]}`, { style: "color:inherit;opacity:.75" }));
        td.title = `${m.label}\n${key}：${pct(c[0] / c[1])}，${c[1]} 題`;
      }
      row.append(td);
    }
  }
  $("heat").replaceChildren(table);
}

function ecdf() {
  const series = MODELS.map((m) => [m.folder, DATA.ecdf[m.folder] || []]).filter(([, v]) => v.length);
  if (!series.length) return ($("ecdf").textContent = "沒有速度抽樣資料。");
  const w = 460, h = 300, maxX = Math.max(...series.flatMap(([, v]) => v)) * 1.05;
  const svg = frame($("ecdf"), w, h);
  const x = lin(0, maxX, 52, w - 20), y = lin(0, 1, h - 30, 10);
  xAxis(svg, x, 10, h - 30, [0, maxX / 4, maxX / 2, (3 * maxX) / 4, maxX], (t) => `${t.toFixed(0)}s`);
  for (const t of [0, 0.5, 1]) txt(svg, 46, y(t) + 4, pct(t), { "text-anchor": "end" });
  for (const [f, v] of series) {
    let d = `M${x(0)},${y(0)}`;
    v.forEach((t, i) => (d += ` H${x(t)} V${y((i + 1) / v.length)}`));
    el("path", { d: d + ` H${x(maxX)}`, fill: "none", stroke: color(f), "stroke-width": 2, "data-tip": `${label(f)}\n中位數 ${v[Math.floor(v.length / 2)]}s；最慢 ${v[v.length - 1]}s（${v.length} 題）` }, svg);
  }
}

const OUTCOMES = [["正確", "var(--s1)"], ["錯誤", "var(--s2)"], ["truncated", "var(--s7)"], ["timeout", "var(--s4)"],
  ["request_error", "var(--s5)"], ["infra_error", "var(--other)"], ["auth", "var(--other)"], ["quota", "var(--other)"], ["skipped", "var(--other)"], ["setup_error", "var(--other)"], ["未計分", "var(--neutral)"]];

function outcomes() {
  const w = 460, rowH = 26, left = 150, h = MODELS.length * rowH + 10;
  const svg = frame($("status"), w, h);
  MODELS.forEach((m, i) => {
    const counts = DATA.status[m.folder] || {};
    const total = Object.values(counts).reduce((a, b) => a + b, 0) || 1;
    const x = lin(0, total, left, w - 10);
    txt(svg, 0, i * rowH + 17, short(m.folder), { class: "label" });
    let at = 0;
    for (const [name, fill] of OUTCOMES) {
      const k = counts[name] || 0;
      if (!k) continue;
      el("rect", { x: x(at), y: i * rowH + 5, width: Math.max(1, x(at + k) - x(at) - 2), height: 16, rx: 3, fill, "data-tip": `${m.label}\n${name}：${k} 次（${pct(k / total)}）` }, svg);
      at += k;
    }
  });
  const keys = html("div", null, { class: "legend" });
  for (const [name, fill] of OUTCOMES) keys.append(Object.assign(html("span"), { innerHTML: `<span class="swatch" style="background:${fill}"></span>${name}` }));
  $("status").append(keys);
}

function correctness() {
  const pick = $("matrix-bench");
  const draw = () => {
    const m = DATA.matrix[pick.value];
    if (!m) return;
    const avg = m.ids.map((_, j) => { const v = MODELS.map((x) => m.cells[x.folder]?.[j]).filter((c) => c != null); return v.length ? v.reduce((a, b) => a + b) / v.length : -1; });
    const order = m.ids.map((_, j) => j).sort((a, b) => avg[b] - avg[a]);
    const cw = Math.max(5, Math.min(14, 900 / m.ids.length)), left = 150, rowH = 16;
    const svg = frame($("matrix"), left + cw * m.ids.length + 10, MODELS.length * rowH + 4);
    svg.style.minWidth = `${left + cw * m.ids.length}px`;
    MODELS.forEach((model, i) => {
      txt(svg, 0, i * rowH + 12, short(model.folder), { class: "label" });
      order.forEach((j, k) => {
        const v = m.cells[model.folder]?.[j];
        const fill = v == null ? "var(--neutral)" : `color-mix(in oklab, var(--s1) ${Math.round(100 * v)}%, var(--s2))`;
        el("rect", { x: left + k * cw, y: i * rowH + 1, width: cw - 1, height: rowH - 2, rx: 1.5, fill, "data-tip": `${model.label}\n${m.ids[j]}：${v == null ? "未計分" : pct(v)}` }, svg);
      });
    });
  };
  for (const b of Object.keys(DATA.matrix)) pick.append(html("option", b, { value: b }));
  pick.onchange = draw;
  draw();
}

document.addEventListener("mousemove", (e) => {
  const tip = $("tip"), target = e.target.closest && e.target.closest("[data-tip]");
  tip.hidden = !target;
  if (!target) return;
  tip.textContent = target.getAttribute("data-tip");
  tip.style.left = `${Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8)}px`;
  tip.style.top = `${e.clientY + 14}px`;
});

for (const draw of [legend, summaryTable, dotPlot, scatter, pairedPlot, heatmap, ecdf, outcomes, correctness, settingsTable]) {
  try { draw(); } catch (err) { console.error(draw.name, err); }
}
