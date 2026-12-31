/* Interactive figures for pangram-rubrics. Data: data/site-data.js (built by .plotting/build_site.py). */
(() => {
  const D = window.SITE_DATA;
  const CLF = [
    { key: "roberta", name: "OpenPangram RoBERTa", color: "#3295B2" },
    { key: "llama", name: "OpenPangram Llama-3B", color: "#C94F60" },
  ];
  const KIND = { surface: "computed in code", "llm-r1": "LLM-proposed (round 1)", "llm-r2": "LLM-proposed (round 2)" };
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const pct = (v) => `${(100 * v).toFixed(0)}%`;
  const f2 = (v) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2);

  let tip;
  function showTip(html, event) {
    if (!tip) {
      tip = document.createElement("div");
      tip.className = "chart-tip";
      document.body.appendChild(tip);
    }
    tip.innerHTML = html;
    tip.style.display = "block";
    const pad = 14, r = tip.getBoundingClientRect();
    let x = event.clientX + pad, y = event.clientY + pad;
    if (x + r.width > innerWidth - 8) x = event.clientX - r.width - pad;
    if (y + r.height > innerHeight - 8) y = event.clientY - r.height - pad;
    tip.style.left = `${Math.max(8, x)}px`;
    tip.style.top = `${Math.max(8, y)}px`;
  }
  const hideTip = () => tip && (tip.style.display = "none");

  function tabs(root, options, active, onPick) {
    const bar = document.createElement("div");
    bar.className = "chart-controls";
    for (const o of options) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chart-tab" + (o.key === active ? " is-active" : "");
      b.textContent = o.label;
      b.addEventListener("click", () => {
        bar.querySelectorAll(".chart-tab").forEach((x) => x.classList.remove("is-active"));
        b.classList.add("is-active");
        onPick(o.key);
      });
      bar.appendChild(b);
    }
    root.appendChild(bar);
  }

  function legend(root, items) {
    const el = document.createElement("div");
    el.className = "chart-legend";
    for (const it of items) {
      const s = document.createElement("span");
      s.className = "chart-legend-item";
      s.style.cursor = "default";
      s.innerHTML = `<span class="tip-swatch" style="background:${it.color};${it.hollow ? `background:#fff;border:1.5px solid ${it.color}` : ""}"></span><span>${esc(it.name)}</span>`;
      el.appendChild(s);
    }
    root.appendChild(el);
  }

  function featureTip(f) {
    const rows = CLF.map((c) => `<div class="tip-row"><span class="tip-swatch" style="background:${c.color}"></span>${c.name}<b>${f2(f[c.key].coef)}</b></div>`).join("");
    return `<div class="tip-head">${esc(f.name)}</div><div class="tip-sub">${esc(f.question)}</div>
      <div class="tip-sub" style="margin:4px 0">${KIND[f.kind]} · ${f.kind === "surface" ? "mean " + f.mean.toFixed(2) : "present in " + pct(f.mean)} of texts</div>
      <div class="tip-sub">Ridge coefficient (per s.d., on logit score):</div>${rows}`;
  }

  /* ---------- feature effects: dot + 95% CI per classifier ---------- */
  function featureEffects(el, opts) {
    const root = document.getElementById(el);
    if (!root) return;
    let mode = opts.mode;
    const body = document.createElement("div");
    if (opts.tabs) tabs(root, opts.tabs, mode, (k) => { mode = k; draw(); });
    legend(root, CLF);
    root.appendChild(body);
    function rows() {
      let fs = D.features.slice();
      if (mode === "llm") fs = fs.filter((f) => f.kind !== "surface");
      if (mode === "surface") fs = fs.filter((f) => f.kind === "surface");
      fs.sort((a, b) => Math.abs(b.roberta.coef) + Math.abs(b.llama.coef) - Math.abs(a.roberta.coef) - Math.abs(a.llama.coef));
      return fs.slice(0, opts.top || fs.length).sort((a, b) => b.roberta.coef - a.roberta.coef);
    }
    function draw() {
      body.innerHTML = "";
      const fs = rows();
      const W = Math.min(root.clientWidth || 900, 980), rowH = 22, M = { t: 10, r: 20, b: 44, l: Math.min(330, W * 0.42) };
      const H = M.t + M.b + rowH * fs.length;
      const lo = d3.min(fs, (f) => Math.min(f.roberta.lo, f.llama.lo)), hi = d3.max(fs, (f) => Math.max(f.roberta.hi, f.llama.hi));
      const x = d3.scaleLinear().domain([Math.min(lo, -0.05), Math.max(hi, 0.05)]).nice().range([M.l, W - M.r]);
      const y = d3.scaleBand().domain(fs.map((f) => f.id)).range([M.t, H - M.b]).padding(0.2);
      const svg = d3.select(body).append("svg").attr("class", "chart-svg").attr("width", W).attr("height", H);
      svg.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(0,${H - M.b})`)
        .call(d3.axisBottom(x).ticks(6).tickSize(-(H - M.t - M.b)).tickFormat(""));
      svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", M.t).attr("y2", H - M.b).attr("stroke", "#999").attr("stroke-dasharray", "3 3");
      svg.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).ticks(6).tickSizeOuter(0));
      svg.append("text").attr("class", "chart-axis-label").attr("x", M.l).attr("y", H - 8).text("← more human-like");
      svg.append("text").attr("class", "chart-axis-label").attr("x", W - M.r).attr("y", H - 8).attr("text-anchor", "end").text("more AI-like →");
      svg.append("text").attr("class", "chart-axis-label").attr("x", (M.l + W - M.r) / 2).attr("y", H - 8).attr("text-anchor", "middle").text("ridge coefficient");
      const g = svg.selectAll(".row").data(fs).join("g").attr("transform", (f) => `translate(0,${y(f.id)})`);
      g.append("text").attr("x", M.l - 10).attr("y", y.bandwidth() / 2).attr("dy", "0.35em").attr("text-anchor", "end")
        .attr("font-size", 13).attr("fill", (f) => (f.kind === "surface" ? "#6c6c66" : "#222"))
        .text((f) => (f.name.length > 48 ? f.name.slice(0, 46) + "…" : f.name));
      CLF.forEach((c, i) => {
        const off = y.bandwidth() * (i ? 0.7 : 0.3);
        g.append("line").attr("x1", (f) => x(f[c.key].lo)).attr("x2", (f) => x(f[c.key].hi)).attr("y1", off).attr("y2", off)
          .attr("stroke", c.color).attr("stroke-width", 1.6).attr("stroke-opacity", 0.55);
        g.append("circle").attr("cx", (f) => x(f[c.key].coef)).attr("cy", off).attr("r", 3.6).attr("fill", c.color);
      });
      g.append("rect").attr("class", "chart-hit").attr("x", 0).attr("width", W).attr("height", y.bandwidth())
        .on("mousemove", (e, f) => showTip(featureTip(f), e)).on("mouseleave", hideTip);
    }
    draw();
    addEventListener("resize", () => { clearTimeout(root.__t); root.__t = setTimeout(draw, 150); });
  }

  /* ---------- causal edits ---------- */
  function causal(el) {
    const root = document.getElementById(el);
    if (!root || !D.causal.length) return;
    let clf = "roberta";
    tabs(root, CLF.map((c) => ({ key: c.key, label: c.name })), clf, (k) => { clf = k; draw(); });
    const color = () => CLF.find((c) => c.key === clf).color;
    const lg = document.createElement("div");
    root.appendChild(lg);
    const body = document.createElement("div");
    root.appendChild(body);
    const control = D.causal.find((r) => r.direction === "control");
    const ids = [...new Set(D.causal.filter((r) => r.direction !== "control").map((r) => r.id))];
    function draw() {
      lg.innerHTML = "";
      legend(lg, [{ name: "add the feature", color: color() }, { name: "remove the feature", color: color(), hollow: true }, { name: "control edit (95% CI band)", color: "#bbb" }]);
      body.innerHTML = "";
      const rows = ids.map((id) => ({ id, add: D.causal.find((r) => r.id === id && r.direction === "add"), remove: D.causal.find((r) => r.id === id && r.direction === "remove") }));
      rows.forEach((r) => (r.name = (r.add || r.remove).name, r.question = (r.add || r.remove).question));
      rows.sort((a, b) => (b.add ? b.add[clf].mean : 0) - (a.add ? a.add[clf].mean : 0));
      const W = Math.min(root.clientWidth || 900, 980), rowH = 30, M = { t: 10, r: 20, b: 44, l: Math.min(330, W * 0.42) };
      const H = M.t + M.b + rowH * rows.length;
      const vals = D.causal.flatMap((r) => [r[clf].lo, r[clf].hi]);
      const x = d3.scaleLinear().domain([Math.min(-0.05, d3.min(vals)), Math.max(0.05, d3.max(vals))]).nice().range([M.l, W - M.r]);
      const y = d3.scaleBand().domain(rows.map((r) => r.id)).range([M.t, H - M.b]).padding(0.15);
      const svg = d3.select(body).append("svg").attr("class", "chart-svg").attr("width", W).attr("height", H);
      svg.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(0,${H - M.b})`)
        .call(d3.axisBottom(x).ticks(6).tickSize(-(H - M.t - M.b)).tickFormat(""));
      if (control) svg.append("rect").attr("x", x(control[clf].lo)).attr("width", Math.max(1, x(control[clf].hi) - x(control[clf].lo)))
        .attr("y", M.t).attr("height", H - M.t - M.b).attr("fill", "#bbb").attr("fill-opacity", 0.35);
      svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", M.t).attr("y2", H - M.b).attr("stroke", "#999").attr("stroke-dasharray", "3 3");
      svg.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).ticks(6).tickSizeOuter(0));
      svg.append("text").attr("class", "chart-axis-label").attr("x", (M.l + W - M.r) / 2).attr("y", H - 8).attr("text-anchor", "middle").text("change in detector score after the edit");
      const g = svg.selectAll(".row").data(rows).join("g").attr("transform", (r) => `translate(0,${y(r.id)})`);
      g.append("text").attr("x", M.l - 10).attr("y", y.bandwidth() / 2).attr("dy", "0.35em").attr("text-anchor", "end").attr("font-size", 13).attr("fill", "#222")
        .text((r) => (r.name.length > 48 ? r.name.slice(0, 46) + "…" : r.name));
      for (const [dir, off, hollow] of [["add", 0.3, false], ["remove", 0.7, true]]) {
        const sel = g.filter((r) => r[dir]);
        sel.append("line").attr("x1", (r) => x(r[dir][clf].lo)).attr("x2", (r) => x(r[dir][clf].hi)).attr("y1", y.bandwidth() * off).attr("y2", y.bandwidth() * off)
          .attr("stroke", color()).attr("stroke-width", 1.6).attr("stroke-opacity", 0.55);
        sel.append("circle").attr("cx", (r) => x(r[dir][clf].mean)).attr("cy", y.bandwidth() * off).attr("r", 3.8)
          .attr("fill", hollow ? "#fff" : color()).attr("stroke", color()).attr("stroke-width", 1.5);
      }
      g.append("rect").attr("class", "chart-hit").attr("x", 0).attr("width", W).attr("height", y.bandwidth())
        .on("mousemove", (e, r) => {
          const line = (dir) => r[dir] ? `<div class="tip-row">${dir} (${r[dir].verified}/${r[dir].n} verified)<b>${f2(r[dir][clf].mean)}</b></div>` : "";
          showTip(`<div class="tip-head">${esc(r.name)}</div><div class="tip-sub">${esc(r.question)}</div>${line("add")}${line("remove")}`, e);
        }).on("mouseleave", hideTip);
    }
    draw();
    addEventListener("resize", () => { clearTimeout(root.__t); root.__t = setTimeout(draw, 150); });
  }

  /* ---------- tables ---------- */
  function table(el, head, rows, cls) {
    const root = document.getElementById(el);
    if (!root) return;
    root.innerHTML = `<table class="data-table ${cls || ""}"><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead>
      <tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  }

  function fitTable() {
    const sets = [["surface", "23 features computed in code"], ["llm", "42 LLM-proposed features"], ["both", "all features"]];
    const rows = sets.map(([k, label]) => [label, ...CLF.flatMap((c) => {
      const m = D.models[`${c.key}/${k}`];
      return [m.r2.toFixed(2), pct(m.pair_acc)];
    })]);
    rows.push(["<i>other classifier's score</i>", "—", pct(D.reference.llama_predicts_roberta), "—", pct(D.reference.roberta_predicts_llama)]);
    table("tbl-fit", ["Features", "RoBERTa R²", "RoBERTa pair acc.", "Llama R²", "Llama pair acc."], rows);
  }

  function artifactTable() {
    const A = D.artifacts;
    table("tbl-artifacts", ["Artifact", "Share of texts", "RoBERTa with / without", "Llama with / without"],
      A.rows.map((r) => [r.label, pct(r.prevalence), `${r.roberta.with.toFixed(2)} / ${r.roberta.without.toFixed(2)}`, `${r.llama.with.toFixed(2)} / ${r.llama.without.toFixed(2)}`]));
  }

  function judgeTable() {
    const J = D.judge;
    table("tbl-judge", ["Judge prompt", "Agrees with RoBERTa", "Agrees with Llama"], [
      ["no rubric", pct(J.no_rubric.roberta), pct(J.no_rubric.llama)],
      ["with extracted rubric", pct(J.rubric.roberta), pct(J.rubric.llama)],
    ]);
    const pre = document.getElementById("judge-rubric");
    if (pre) pre.textContent = J.rubric_text.trim();
  }

  function featureTable() {
    const fs = D.features.slice().sort((a, b) => b.roberta.coef - a.roberta.coef);
    table("tbl-features", ["Feature", "Source", "Prevalence", "RoBERTa", "Llama"], fs.map((f) => [
      `<b>${esc(f.name)}</b>${f.kind === "surface" ? "" : `<span class="tbl-q">${esc(f.question)}</span>`}`,
      KIND[f.kind], f.kind === "surface" ? f.mean.toFixed(2) : pct(f.mean), f2(f.roberta.coef), f2(f.llama.coef)]), "feature-table");
  }

  function examples() {
    const root = document.getElementById("examples");
    if (!root) return;
    root.innerHTML = D.examples.map((ex) => `<div class="example"><div class="example-q">${esc(ex.instruction)}</div>
      ${ex.texts.map((t) => `<div class="example-t"><div class="example-s">RoBERTa ${t.roberta.toFixed(2)} · Llama ${t.llama.toFixed(2)}</div>${esc(t.text)}
      ${t.features.length ? `<div class="example-f">${t.features.map(esc).join(" · ")}</div>` : ""}</div>`).join("")}</div>`).join("");
  }

  function fill() {
    document.querySelectorAll("[data-fill]").forEach((el) => {
      const v = el.dataset.fill.split(".").reduce((o, k) => (o == null ? o : o[k]), D);
      const fmt = el.dataset.fmt;
      el.textContent = fmt === "pct" ? pct(v) : fmt === "usd" ? `$${v.toFixed(2)}` : fmt === "f2" ? v.toFixed(2) : v.toLocaleString();
    });
  }

  function init() {
    fill();
    featureEffects("fig-features", { mode: "all", top: 20 });
    featureEffects("fig-features-all", { mode: "all", tabs: [{ key: "all", label: "all features" }, { key: "llm", label: "LLM-proposed" }, { key: "surface", label: "computed in code" }] });
    causal("fig-causal");
    fitTable();
    artifactTable();
    judgeTable();
    featureTable();
    examples();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
