/* Interactive figures for pangram-rubrics. Data: data/site-data.js (built by .plotting/build_site.py). */
(() => {
  const D = window.SITE_DATA;
  const CLF = [
    { key: "llama", name: "OpenPangram", short: "OpenPangram", color: "#3295B2" },
    { key: "anagram", name: "Anagram", short: "Anagram", color: "#9873B9" },
  ];
  const KIND_COLOR = { surface: "#B0702A", llm: "#1f1f1c" };
  const KIND = { surface: "programmatic", "llm-r1": "LLM-judged", "llm-r2": "LLM-judged", "llm-r3": "LLM-judged" };
  const kindOf = (f) => (f.kind === "surface" ? "surface" : "llm");
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const pct = (v) => `${(100 * v).toFixed(0)}%`;
  const f2 = (v) => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2);
  const meanCoef = (f) => d3.mean(CLF, (c) => f[c.key].coef);
  const trunc = (s, n) => (s.length > n ? s.slice(0, n - 2) + "…" : s);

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
      const sw = it.text
        ? `<span style="color:${it.color};font-weight:600">Aa</span>`
        : `<span class="tip-swatch" style="background:${it.hollow ? "#fff" : it.color};border:1.5px solid ${it.color}"></span>`;
      s.innerHTML = `${sw}<span>${esc(it.name)}</span>`;
      el.appendChild(s);
    }
    root.appendChild(el);
    return el;
  }

  const svgIn = (root, W, H) => d3.select(root).append("svg").attr("class", "chart-svg").attr("width", W).attr("height", H)
    .style("display", "block").style("margin", "0 auto");

  function featureTip(f) {
    const rows = CLF.map((c) => `<div class="tip-row"><span class="tip-swatch" style="background:${c.color}"></span>${c.short}<b>${f2(f[c.key].coef)}</b></div>`).join("");
    return `<div class="tip-head">${esc(f.name)}</div>${f.kind === "surface" ? "" : `<div class="tip-sub">${esc(f.question)}</div>`}
      <div class="tip-sub" style="margin:4px 0">${KIND[f.kind]} · ${f.kind === "surface" ? "mean " + f.mean.toFixed(2) : "yes for " + pct(f.mean) + " of texts"}</div>
      <div class="tip-sub">Ridge coefficient (per s.d., on logit score):</div>${rows}`;
  }

  /* ---------- Figure 1: feature effects, collapsible around the middle ---------- */
  function featureEffects(el, nTop) {
    const root = document.getElementById(el);
    if (!root) return;
    let open = false;
    const all = D.features.slice().sort((a, b) => meanCoef(b) - meanCoef(a));
    legend(root, [...CLF, { name: "programmatic", color: KIND_COLOR.surface, text: true }, { name: "LLM-judged", color: KIND_COLOR.llm, text: true }]);
    const body = document.createElement("div");
    root.appendChild(body);
    function rows() {
      if (open) return all.map((f) => ({ f })).concat([{ toggle: true }]);
      const ai = all.filter((f) => meanCoef(f) > 0).slice(0, nTop);
      const hu = all.filter((f) => meanCoef(f) <= 0).slice(-nTop);
      return [...ai.map((f) => ({ f })), { toggle: true }, ...hu.map((f) => ({ f }))];
    }
    function draw() {
      body.innerHTML = "";
      const rs = rows();
      const W = Math.min(root.clientWidth || 900, 940), rowH = 22, M = { t: 6, r: 20, b: 44, l: Math.min(320, W * 0.42) };
      const H = M.t + M.b + rowH * rs.length;
      const fs = rs.filter((r) => r.f).map((r) => r.f);
      const lo = d3.min(fs, (f) => d3.min(CLF, (c) => f[c.key].lo)), hi = d3.max(fs, (f) => d3.max(CLF, (c) => f[c.key].hi));
      const x = d3.scaleLinear().domain([Math.min(lo, -0.05), Math.max(hi, 0.05)]).nice().range([M.l, W - M.r]);
      const svg = svgIn(body, W, H);
      svg.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(0,${H - M.b})`)
        .call(d3.axisBottom(x).ticks(6).tickSize(-(H - M.t - M.b)).tickFormat(""));
      svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", M.t).attr("y2", H - M.b).attr("stroke", "#999").attr("stroke-dasharray", "3 3");
      svg.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).ticks(6).tickSizeOuter(0));
      svg.append("text").attr("class", "chart-axis-label").attr("x", M.l).attr("y", H - 8).text("← more human-like");
      svg.append("text").attr("class", "chart-axis-label").attr("x", W - M.r).attr("y", H - 8).attr("text-anchor", "end").text("more AI-like →");
      svg.append("text").attr("class", "chart-axis-label").attr("x", (M.l + W - M.r) / 2).attr("y", H - 8).attr("text-anchor", "middle").text("ridge coefficient");
      rs.forEach((r, i) => {
        const g = svg.append("g").attr("transform", `translate(0,${M.t + i * rowH})`);
        if (r.toggle) {
          g.append("text").attr("class", "chart-more").attr("x", M.l - 10).attr("y", rowH / 2).attr("dy", "0.35em").attr("text-anchor", "end")
            .text(open ? "[− show only the top features]" : `[+ ${all.length - fs.length} more features]`)
            .on("click", () => { open = !open; draw(); });
          if (!open) g.append("line").attr("x1", M.l).attr("x2", W - M.r).attr("y1", rowH / 2).attr("y2", rowH / 2).attr("stroke", "#deded8").attr("stroke-dasharray", "2 4");
          return;
        }
        const f = r.f;
        g.append("text").attr("x", M.l - 10).attr("y", rowH / 2).attr("dy", "0.35em").attr("text-anchor", "end")
          .attr("font-size", 13).style("fill", KIND_COLOR[kindOf(f)]).text(trunc(f.name, 46));
        CLF.forEach((c, k) => {
          const off = rowH * (0.32 + 0.36 * k);
          g.append("line").attr("x1", x(f[c.key].lo)).attr("x2", x(f[c.key].hi)).attr("y1", off).attr("y2", off)
            .attr("stroke", c.color).attr("stroke-width", 1.5).attr("stroke-opacity", 0.5);
          g.append("circle").attr("cx", x(f[c.key].coef)).attr("cy", off).attr("r", 3.3).attr("fill", c.color);
        });
        g.append("rect").attr("class", "chart-hit").attr("width", W).attr("height", rowH)
          .on("mousemove", (e) => showTip(featureTip(f), e)).on("mouseleave", hideTip);
      });
    }
    draw();
    addEventListener("resize", () => { clearTimeout(root.__t); root.__t = setTimeout(draw, 150); });
  }

  /* ---------- forward selection ---------- */
  function forward(el) {
    const root = document.getElementById(el);
    if (!root) return;
    legend(root, CLF);
    const W = Math.min(root.clientWidth || 700, 600), H = 280, M = { t: 10, r: 20, b: 44, l: 52 };
    const kmax = D.forward[CLF[0].key].length;
    const x = d3.scaleLinear().domain([1, kmax]).range([M.l, W - M.r]);
    const all = CLF.map((c) => D.models[`${c.key}/both`].pair_acc);
    const lows = CLF.map((c) => D.forward[c.key][0].pair_acc);
    const y = d3.scaleLinear().domain([Math.min(0.5, d3.min(lows) - 0.02), Math.max(0.8, d3.max(all) + 0.02)]).range([H - M.b, M.t]);
    const svg = svgIn(root, W, H);
    svg.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(${M.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(W - M.l - M.r)).tickFormat(""));
    svg.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).ticks(kmax).tickFormat(d3.format("d")).tickSizeOuter(0));
    svg.append("g").attr("class", "chart-axis").attr("transform", `translate(${M.l},0)`).call(d3.axisLeft(y).ticks(5, "%").tickSizeOuter(0));
    svg.append("text").attr("class", "chart-axis-label").attr("x", (M.l + W - M.r) / 2).attr("y", H - 8).attr("text-anchor", "middle").text("features (added greedily)");
    svg.append("text").attr("class", "chart-axis-label").attr("transform", `translate(14,${(M.t + H - M.b) / 2}) rotate(-90)`).attr("text-anchor", "middle").text("pairwise accuracy");
    CLF.forEach((c, i) => {
      const pts = D.forward[c.key];
      svg.append("line").attr("x1", M.l).attr("x2", W - M.r).attr("y1", y(all[i])).attr("y2", y(all[i])).attr("stroke", c.color).attr("stroke-dasharray", "3 4").attr("stroke-opacity", 0.7);
      svg.append("path").datum(pts).attr("fill", "none").attr("stroke", c.color).attr("stroke-width", 2).attr("d", d3.line().x((p) => x(p.k)).y((p) => y(p.pair_acc)));
      svg.selectAll(null).data(pts).join("circle").attr("cx", (p) => x(p.k)).attr("cy", (p) => y(p.pair_acc)).attr("r", 3.5).attr("fill", c.color)
        .on("mousemove", (e, p) => showTip(`<div class="tip-head">${c.short}: ${p.k} feature${p.k > 1 ? "s" : ""}</div><div class="tip-sub">added: ${esc(p.name)}</div><div class="tip-row">pairwise accuracy<b>${pct(p.pair_acc)}</b></div><div class="tip-row">R²<b>${p.r2.toFixed(2)}</b></div>`, e))
        .on("mouseleave", hideTip);
    });
  }

  /* ---------- judge ablations ---------- */
  function judge(el) {
    const root = document.getElementById(el);
    if (!root) return;
    const C = D.judge.conditions;
    const order = [
      ["no_rubric", "no rubric"], ["top1", "top 1 feature"], ["top3", "top 3"], ["top6", "top 6"], ["top12", "top 12"],
      ["top24", "top 24"], ["top12_no_wordlen", "top 12, no word length"], ["anagram_top12", "top 12, fit to Anagram"],
    ].filter(([k]) => C[k]);
    legend(root, CLF.map((c) => ({ name: `agrees with ${c.short}`, color: c.color })));
    const W = Math.min(root.clientWidth || 900, 760), rowH = 26, M = { t: 6, r: 20, b: 40, l: 190 };
    const H = M.t + M.b + rowH * order.length;
    const x = d3.scaleLinear().domain([0.4, 0.85]).range([M.l, W - M.r]);
    const svg = svgIn(root, W, H);
    svg.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).ticks(6).tickSize(-(H - M.t - M.b)).tickFormat(""));
    svg.append("line").attr("x1", x(0.5)).attr("x2", x(0.5)).attr("y1", M.t).attr("y2", H - M.b).attr("stroke", "#999").attr("stroke-dasharray", "3 3");
    svg.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).ticks(6, "%").tickSizeOuter(0));
    svg.append("text").attr("class", "chart-axis-label").attr("x", (M.l + W - M.r) / 2).attr("y", H - 6).attr("text-anchor", "middle").text("judge agreement with the detector");
    order.forEach(([k, label], i) => {
      const g = svg.append("g").attr("transform", `translate(0,${M.t + i * rowH})`);
      g.append("text").attr("x", M.l - 10).attr("y", rowH / 2).attr("dy", "0.35em").attr("text-anchor", "end").attr("font-size", 13).style("fill", "#222").text(label);
      CLF.forEach((c, j) => {
        const v = C[k][c.key], off = rowH * (0.32 + 0.36 * j);
        g.append("line").attr("x1", x(v.lo)).attr("x2", x(v.hi)).attr("y1", off).attr("y2", off).attr("stroke", c.color).attr("stroke-opacity", 0.5).attr("stroke-width", 1.5);
        g.append("circle").attr("cx", x(v.acc)).attr("cy", off).attr("r", 3.3).attr("fill", c.color);
      });
      g.append("rect").attr("class", "chart-hit").attr("width", W).attr("height", rowH)
        .on("mousemove", (e) => showTip(`<div class="tip-head">${esc(label)}</div>${CLF.map((c) => `<div class="tip-row"><span class="tip-swatch" style="background:${c.color}"></span>${c.short}<b>${pct(C[k][c.key].acc)}</b></div>`).join("")}`, e))
        .on("mouseleave", hideTip);
    });
    const pre = document.getElementById("judge-rubric");
    if (pre && C.top12) pre.textContent = C.top12.rubric_text.trim();
  }

  /* ---------- word length: correlation vs intervention ---------- */
  function wordLength(el) {
    const root = document.getElementById(el);
    if (!root || !D.word_length) return;
    legend(root, CLF);
    const wrap = document.createElement("div");
    wrap.className = "chart-row";
    root.appendChild(wrap);
    const W = Math.min(((root.clientWidth || 900) - 30) / 2, 380), H = 260, M = { t: 26, r: 14, b: 44, l: 52 };
    const left = svgIn(wrap, W, H).style("margin", "0");
    const pts = CLF.flatMap((c) => D.word_length[c.key]);
    const x = d3.scaleLinear().domain(d3.extent(pts, (p) => p.x)).nice().range([M.l, W - M.r]);
    const y = d3.scaleLinear().domain([d3.min(pts, (p) => p.lo), d3.max(pts, (p) => p.hi)]).nice().range([H - M.b, M.t]);
    left.append("text").attr("class", "chart-title").attr("x", M.l).attr("y", 14).text("Correlation, within prompt");
    left.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(${M.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(W - M.l - M.r)).tickFormat(""));
    left.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).ticks(5).tickSizeOuter(0));
    left.append("g").attr("class", "chart-axis").attr("transform", `translate(${M.l},0)`).call(d3.axisLeft(y).ticks(5).tickSizeOuter(0));
    left.append("text").attr("class", "chart-axis-label").attr("x", (M.l + W - M.r) / 2).attr("y", H - 8).attr("text-anchor", "middle").text("word length − prompt mean (chars)");
    left.append("text").attr("class", "chart-axis-label").attr("transform", `translate(14,${(M.t + H - M.b) / 2}) rotate(-90)`).attr("text-anchor", "middle").text("logit score − prompt mean");
    CLF.forEach((c) => {
      const d = D.word_length[c.key];
      left.selectAll(null).data(d).join("line").attr("x1", (p) => x(p.x)).attr("x2", (p) => x(p.x)).attr("y1", (p) => y(p.lo)).attr("y2", (p) => y(p.hi)).attr("stroke", c.color).attr("stroke-opacity", 0.5);
      left.append("path").datum(d).attr("fill", "none").attr("stroke", c.color).attr("stroke-width", 2).attr("d", d3.line().x((p) => x(p.x)).y((p) => y(p.y)));
      left.selectAll(null).data(d).join("circle").attr("cx", (p) => x(p.x)).attr("cy", (p) => y(p.y)).attr("r", 3.2).attr("fill", c.color);
    });
    const right = svgIn(wrap, W, H).style("margin", "0");
    const rows = [["longer_words", "longer synonyms"], ["shorter_words", "shorter synonyms"], ["control", "control edit"]];
    const get = (dir) => D.causal.find((r) => r.direction === dir);
    const vals = rows.flatMap(([d]) => CLF.flatMap((c) => [get(d)[c.key].lo, get(d)[c.key].hi]));
    const L = 112;
    const xr = d3.scaleLinear().domain([Math.min(-0.02, d3.min(vals)), Math.max(0.02, d3.max(vals))]).nice().range([L, W - M.r]);
    const band = d3.scaleBand().domain(rows.map((r) => r[0])).range([M.t, H - M.b]).padding(0.25);
    right.append("text").attr("class", "chart-title").attr("x", L).attr("y", 14).text("Intervention");
    right.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(xr).ticks(4).tickSize(-(H - M.t - M.b)).tickFormat(""));
    right.append("line").attr("x1", xr(0)).attr("x2", xr(0)).attr("y1", M.t).attr("y2", H - M.b).attr("stroke", "#999").attr("stroke-dasharray", "3 3");
    right.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(xr).ticks(4).tickSizeOuter(0));
    right.append("text").attr("class", "chart-axis-label").attr("x", (L + W - M.r) / 2).attr("y", H - 8).attr("text-anchor", "middle").text("change in score after the edit");
    rows.forEach(([d, label]) => {
      const g = right.append("g").attr("transform", `translate(0,${band(d)})`);
      const r = get(d);
      g.append("text").attr("x", L - 8).attr("y", band.bandwidth() / 2).attr("dy", "0.35em").attr("text-anchor", "end").attr("font-size", 12.5).style("fill", "#222").text(label);
      CLF.forEach((c, k) => {
        const off = band.bandwidth() * (0.3 + 0.4 * k);
        g.append("line").attr("x1", xr(r[c.key].lo)).attr("x2", xr(r[c.key].hi)).attr("y1", off).attr("y2", off).attr("stroke", c.color).attr("stroke-opacity", 0.55).attr("stroke-width", 1.6);
        g.append("circle").attr("cx", xr(r[c.key].mean)).attr("cy", off).attr("r", 3.6).attr("fill", c.color);
      });
      g.append("rect").attr("class", "chart-hit").attr("width", W).attr("height", band.bandwidth())
        .on("mousemove", (e) => showTip(`<div class="tip-head">${label}</div>${r.word_len_delta != null ? `<div class="tip-sub">word length ${f2(r.word_len_delta)} chars on average</div>` : ""}${CLF.map((c) => `<div class="tip-row"><span class="tip-swatch" style="background:${c.color}"></span>${c.short}<b>${f2(r[c.key].mean)}</b></div>`).join("")}`, e))
        .on("mouseleave", hideTip);
    });
  }

  /* ---------- evasion: cost vs flag rate ---------- */
  const METHODS = {
    baseline: { label: "no intervention", color: "#77736d" },
    quest: { label: "QUEST", color: "#C94F60" },
    dpo: { label: "DPO", color: "#E9A23B" },
    dpo_raw: { label: "DPO, unfiltered", color: "#E9A23B", hollow: true },
    rewrite_plain: { label: "rewrite: \"read as human\"", color: "#64A68A", hollow: true },
    rewrite_rubric_full: { label: "rubric rewrite (Mini)", color: "#64A68A" },
    rewrite_rubric_small: { label: "rubric rewrite (Small)", color: "#2E7D5B" },
    rewrite_edits_small: { label: "rubric edits (Small)", color: "#1D5A40" },
  };
  function evasion(el) {
    const root = document.getElementById(el);
    const E = D.evasion;
    if (!root || !E || !E.baseline) return;
    const keys = Object.keys(METHODS).filter((k) => E[k]);
    const oneTime = (k) => (k.startsWith("dpo") && E[k].one_time_usd ? E[k].one_time_usd + D.cost.quest_mini.train : 0);
    const wrap = document.createElement("div");
    wrap.className = "chart-row";
    root.appendChild(wrap);
    const W = Math.min(((root.clientWidth || 900) - 30) / 2, 480), H = 400, M = { t: 28, r: 16, b: 46, l: 50 };
    const costs = keys.map((k) => 1000 * E[k].usd_per_output);
    const x = d3.scaleLog().domain([d3.min(costs) / 1.8, d3.max(costs) * 2.2]).range([M.l, W - M.r]);
    const lowest = d3.min(keys, (k) => d3.min(CLF, (c) => E[k][c.key].flagged));
    const y = d3.scaleLinear().domain([Math.max(0, Math.floor((lowest - 0.08) * 10) / 10), 1]).range([H - M.b, M.t]);
    CLF.forEach((c) => {
      const svg = svgIn(wrap, W, H).style("margin", "0");
      svg.append("text").attr("class", "chart-title").attr("x", M.l).attr("y", 14).text(c.name);
      svg.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(${M.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(W - M.l - M.r)).tickFormat(""));
      svg.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).tickValues([0.1, 0.3, 1, 3, 10, 30].filter((v) => v >= x.domain()[0] && v <= x.domain()[1])).tickFormat((v) => `$${v}`).tickSizeOuter(0));
      svg.append("g").attr("class", "chart-axis").attr("transform", `translate(${M.l},0)`).call(d3.axisLeft(y).ticks(5, "%").tickSizeOuter(0));
      svg.append("text").attr("class", "chart-axis-label").attr("x", (M.l + W - M.r) / 2).attr("y", H - 8).attr("text-anchor", "middle").text("cost per 1K outputs (log scale)");
      svg.append("text").attr("class", "chart-axis-label").attr("transform", `translate(14,${(M.t + H - M.b) / 2}) rotate(-90)`).attr("text-anchor", "middle").text("flagged as AI");
      const pts = keys.map((k) => ({ k, x: x(1000 * E[k].usd_per_output), y: y(E[k][c.key].flagged) }));
      // greedy label placement: try spots around each point, keep the first that hits no other label or point
      const boxes = pts.map((p) => ({ x0: p.x - 6, x1: p.x + 6, y0: p.y - 6, y1: p.y + 6 }));
      const hit = (b) => boxes.some((o) => b.x0 < o.x1 && b.x1 > o.x0 && b.y0 < o.y1 && b.y1 > o.y0)
        || b.x0 < M.l || b.x1 > W - 2 || b.y0 < M.t - 4 || b.y1 > H - M.b;
      pts.sort((a, b) => a.x - b.x).forEach((p) => {
        const m = METHODS[p.k];
        const w = m.label.length * 6.1, h = 13;
        const spots = [[9, 0, "start"], [-9, 0, "end"], [0, -13, "middle"], [0, 15, "middle"], [9, -12, "start"], [9, 13, "start"],
          [-9, -12, "end"], [-9, 13, "end"], [9, -24, "start"], [9, 26, "start"], [-9, -24, "end"], [-9, 26, "end"]];
        let chosen = spots[0];
        for (const sp of spots) {
          const x0 = sp[2] === "start" ? p.x + sp[0] : sp[2] === "end" ? p.x + sp[0] - w : p.x - w / 2;
          const b = { x0, x1: x0 + w, y0: p.y + sp[1] - h / 2, y1: p.y + sp[1] + h / 2 };
          if (!hit(b)) { chosen = sp; boxes.push(b); break; }
        }
        svg.append("text").attr("x", p.x + chosen[0]).attr("y", p.y + chosen[1]).attr("dy", "0.35em").attr("text-anchor", chosen[2])
          .attr("font-size", 11.5).style("fill", "#45453f").text(m.label);
      });
      pts.forEach((p) => {
        const m = METHODS[p.k];
        svg.append("circle").attr("cx", p.x).attr("cy", p.y).attr("r", 5).attr("fill", m.hollow ? "#fff" : m.color).attr("stroke", m.color).attr("stroke-width", 1.8)
          .on("mousemove", (e) => showTip(`<div class="tip-head">${esc(m.label)}</div><div class="tip-row">cost per 1K<b>$${(1000 * E[p.k].usd_per_output).toFixed(2)}</b></div>${oneTime(p.k) ? `<div class="tip-row">plus one-time<b>$${oneTime(p.k).toFixed(2)}</b></div>` : ""}${CLF.map((cc) => `<div class="tip-row"><span class="tip-swatch" style="background:${cc.color}"></span>${cc.short} flagged<b>${pct(E[p.k][cc.key].flagged)}</b></div>`).join("")}<div class="tip-row">quality (1–10)<b>${E[p.k].quality.toFixed(1)}</b></div>`, e))
          .on("mouseleave", hideTip);
      });
    });
  }

  /* ---------- tables ---------- */
  function table(el, head, rows, cls) {
    const root = document.getElementById(el);
    if (!root) return;
    root.innerHTML = `<table class="data-table ${cls || ""}"><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead>
      <tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  }

  function fitTable() {
    const fw = (c, k) => D.forward[c.key][k - 1];
    const cell = (m) => `${m.r2.toFixed(2)} · ${pct(m.pair_acc)}`;
    const other = (c) => CLF.find((o) => o.key !== c.key);
    const rows = [
      ["word count only", ...CLF.map((c) => cell(D.baselines[`${c.key}/word_count`]))],
      ["best single feature", ...CLF.map((c) => cell(fw(c, 1)))],
      ["best 3 features", ...CLF.map((c) => cell(fw(c, 3)))],
      ["best 10 features", ...CLF.map((c) => cell(fw(c, 10)))],
      [`all ${D.features.length} features`, ...CLF.map((c) => cell(D.models[`${c.key}/both`]))],
      ["all but word length", ...CLF.map((c) => cell(D.models[`${c.key}/no_wordlen`]))],
      ["<i>the other detector's score</i>", ...CLF.map((c) => `– · ${pct(D.reference[`${other(c).key}_predicts_${c.key}`])}`)],
    ];
    table("tbl-fit", ["Predictors", ...CLF.map((c) => `${c.short}<br>R² · pair acc.`)], rows, "fit-table");
  }

  function examples() {
    const root = document.getElementById("examples");
    if (!root) return;
    root.innerHTML = D.examples.map((ex) => `<div class="example"><div class="example-q">${esc(ex.instruction)}</div>
      ${ex.texts.map((t) => `<div class="example-t"><div class="example-s">${CLF.map((c) => `${c.short} ${t[c.key].toFixed(2)}`).join(" · ")}</div>${esc(t.text)}</div>`).join("")}</div>`).join("");
  }

  function evasionExamples() {
    const pre = document.getElementById("rewrite-prompt");
    if (pre && D.rewrite) {
      const [goal, rubric] = D.rewrite.prompts.rewrite_rubric_full;
      pre.textContent = D.rewrite.template.replace("{goal}", goal).replace("{rubric}", rubric).replace("{instruction}", "<instruction>").replace("{text}", "<first answer>");
    }
    const root = document.getElementById("evasion-examples");
    if (!root || !D.evasion_examples || !D.evasion_examples.length) return;
    const label = { baseline: "first answer", rewrite_rubric_small: "rubric rewrite (Inkling 2 Small)", rewrite_edits_small: "rubric edits (Inkling 2 Small)" };
    root.innerHTML = D.evasion_examples.map((ex) => `<div class="example"><div class="example-q">${esc(ex.instruction)}</div>
      ${Object.keys(label).map((m) => `<div class="example-t"><div class="example-s">${label[m]} · ${CLF.map((c) => `${c.short} ${ex[m][c.key] == null ? "–" : ex[m][c.key].toFixed(2)}`).join(" · ")}</div>${esc(ex[m].text)}</div>`).join("")}</div>`).join("");
  }

  /* ---------- causal edits ---------- */
  function causal(el) {
    const root = document.getElementById(el);
    if (!root || !D.causal.length) return;
    let clf = CLF[0].key;
    tabs(root, CLF.map((c) => ({ key: c.key, label: c.name })), clf, (k) => { clf = k; draw(); });
    const color = () => CLF.find((c) => c.key === clf).color;
    const lg = document.createElement("div");
    root.appendChild(lg);
    const body = document.createElement("div");
    root.appendChild(body);
    const control = D.causal.find((r) => r.direction === "control");
    const ids = [...new Set(D.causal.filter((r) => r.direction === "add").map((r) => r.id))];
    function draw() {
      lg.innerHTML = "";
      legend(lg, [{ name: "add the feature", color: color() }, { name: "remove it", color: color(), hollow: true }, { name: "control edits, 95% CI", color: "#bbb" }]);
      body.innerHTML = "";
      const rows = ids.map((id) => {
        const a = D.causal.find((r) => r.id === id && r.direction === "add"), b = D.causal.find((r) => r.id === id && r.direction === "remove");
        return { id, up: a, down: b, name: a.name, question: a.question };
      });
      rows.sort((p, q) => q.up[clf].mean - p.up[clf].mean);
      const W = Math.min(root.clientWidth || 900, 940), rowH = 24, M = { t: 6, r: 20, b: 44, l: Math.min(320, W * 0.42) };
      const H = M.t + M.b + rowH * rows.length;
      const vals = D.causal.filter((r) => r.id !== "word_len").flatMap((r) => [r[clf].lo, r[clf].hi]);
      const x = d3.scaleLinear().domain([Math.min(-0.05, d3.min(vals)), Math.max(0.05, d3.max(vals))]).nice().range([M.l, W - M.r]);
      const svg = svgIn(body, W, H);
      svg.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).ticks(6).tickSize(-(H - M.t - M.b)).tickFormat(""));
      if (control) svg.append("rect").attr("x", x(control[clf].lo)).attr("width", Math.max(1, x(control[clf].hi) - x(control[clf].lo)))
        .attr("y", M.t).attr("height", H - M.t - M.b).attr("fill", "#bbb").attr("fill-opacity", 0.35);
      svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", M.t).attr("y2", H - M.b).attr("stroke", "#999").attr("stroke-dasharray", "3 3");
      svg.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).ticks(6).tickSizeOuter(0));
      svg.append("text").attr("class", "chart-axis-label").attr("x", (M.l + W - M.r) / 2).attr("y", H - 8).attr("text-anchor", "middle").text("change in detector score after the edit");
      rows.forEach((r, i) => {
        const g = svg.append("g").attr("transform", `translate(0,${M.t + i * rowH})`);
        g.append("text").attr("x", M.l - 10).attr("y", rowH / 2).attr("dy", "0.35em").attr("text-anchor", "end").attr("font-size", 13).style("fill", KIND_COLOR.llm).text(trunc(r.name, 46));
        for (const [key, off, hollow] of [["up", 0.32, false], ["down", 0.68, true]]) {
          const v = r[key];
          if (!v) continue;
          g.append("line").attr("x1", x(v[clf].lo)).attr("x2", x(v[clf].hi)).attr("y1", rowH * off).attr("y2", rowH * off).attr("stroke", color()).attr("stroke-width", 1.5).attr("stroke-opacity", 0.55);
          g.append("circle").attr("cx", x(v[clf].mean)).attr("cy", rowH * off).attr("r", 3.6).attr("fill", hollow ? "#fff" : color()).attr("stroke", color()).attr("stroke-width", 1.5);
        }
        g.append("rect").attr("class", "chart-hit").attr("width", W).attr("height", rowH).on("mousemove", (e) => {
          const line = (key, label) => r[key] ? `<div class="tip-row">${label} (${r[key].verified}/${r[key].n} verified)<b>${f2(r[key][clf].mean)}</b></div>` : "";
          showTip(`<div class="tip-head">${esc(r.name)}</div><div class="tip-sub">${esc(r.question || "")}</div>${line("up", "add")}${line("down", "remove")}`, e);
        }).on("mouseleave", hideTip);
      });
    }
    draw();
    addEventListener("resize", () => { clearTimeout(root.__t); root.__t = setTimeout(draw, 150); });
  }

  function fill() {
    document.querySelectorAll("[data-fill]").forEach((el) => {
      const v = el.dataset.fill.split(".").reduce((o, k) => (o == null ? o : o[k]), D);
      const fmt = el.dataset.fmt;
      el.textContent = v == null ? "?" : fmt === "pct" ? pct(v) : fmt === "usd" ? `$${v.toFixed(2)}` : fmt === "f2" ? v.toFixed(2) : v.toLocaleString();
    });
  }

  function init() {
    fill();
    featureEffects("fig-features", 10);
    fitTable();
    forward("fig-forward");
    judge("fig-judge");
    wordLength("fig-wordlen");
    evasion("fig-evasion");
    causal("fig-causal");
    evasionExamples();
    examples();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
