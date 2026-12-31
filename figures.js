/* Interactive figures for pangram-rubrics. Data: data/site-data.js (built by .plotting/build_site.py). */
(() => {
  const D = window.SITE_DATA;
  const CLF = [
    { key: "roberta", name: "OpenPangram RoBERTa", short: "RoBERTa", color: "#3295B2" },
    { key: "llama", name: "OpenPangram Llama-3B", short: "Llama-3B", color: "#C94F60" },
    { key: "anagram", name: "Anagram-0.4B", short: "Anagram", color: "#9873B9" },
  ];
  const KIND_COLOR = { surface: "#B0702A", llm: "#1f1f1c" };
  const KIND = { surface: "programmatic", "llm-r1": "LLM-judged (round 1)", "llm-r2": "LLM-judged (round 2)", "llm-r3": "LLM-judged (round 3)" };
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
      const W = Math.min(root.clientWidth || 900, 980), rowH = 26, M = { t: 6, r: 20, b: 44, l: Math.min(330, W * 0.42) };
      const H = M.t + M.b + rowH * rs.length;
      const fs = rs.filter((r) => r.f).map((r) => r.f);
      const lo = d3.min(fs, (f) => d3.min(CLF, (c) => f[c.key].lo)), hi = d3.max(fs, (f) => d3.max(CLF, (c) => f[c.key].hi));
      const x = d3.scaleLinear().domain([Math.min(lo, -0.05), Math.max(hi, 0.05)]).nice().range([M.l, W - M.r]);
      const y = (i) => M.t + i * rowH;
      const svg = d3.select(body).append("svg").attr("class", "chart-svg").attr("width", W).attr("height", H);
      svg.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(0,${H - M.b})`)
        .call(d3.axisBottom(x).ticks(6).tickSize(-(H - M.t - M.b)).tickFormat(""));
      svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", M.t).attr("y2", H - M.b).attr("stroke", "#999").attr("stroke-dasharray", "3 3");
      svg.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).ticks(6).tickSizeOuter(0));
      svg.append("text").attr("class", "chart-axis-label").attr("x", M.l).attr("y", H - 8).text("← more human-like");
      svg.append("text").attr("class", "chart-axis-label").attr("x", W - M.r).attr("y", H - 8).attr("text-anchor", "end").text("more AI-like →");
      svg.append("text").attr("class", "chart-axis-label").attr("x", (M.l + W - M.r) / 2).attr("y", H - 8).attr("text-anchor", "middle").text("ridge coefficient");
      rs.forEach((r, i) => {
        const g = svg.append("g").attr("transform", `translate(0,${y(i)})`);
        if (r.toggle) {
          const hidden = all.length - fs.length;
          g.append("text").attr("class", "chart-more").attr("x", M.l - 10).attr("y", rowH / 2).attr("dy", "0.35em").attr("text-anchor", "end")
            .text(open ? "[− show only the top features]" : `[+ ${hidden} more features]`)
            .on("click", () => { open = !open; draw(); });
          if (!open) g.append("line").attr("x1", M.l).attr("x2", W - M.r).attr("y1", rowH / 2).attr("y2", rowH / 2).attr("stroke", "#deded8").attr("stroke-dasharray", "2 4");
          return;
        }
        const f = r.f;
        g.append("text").attr("x", M.l - 10).attr("y", rowH / 2).attr("dy", "0.35em").attr("text-anchor", "end")
          .attr("font-size", 13).style("fill", KIND_COLOR[kindOf(f)]).text(trunc(f.name, 46));
        CLF.forEach((c, k) => {
          const off = rowH * (0.22 + 0.28 * k);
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

  /* ---------- detector agreement: coefficient scatter ---------- */
  function agreement(el) {
    const root = document.getElementById(el);
    if (!root) return;
    const pairs = [["roberta", "llama"], ["roberta", "anagram"], ["llama", "anagram"]];
    let pick = 0;
    const by = Object.fromEntries(CLF.map((c) => [c.key, c]));
    tabs(root, pairs.map((p, i) => ({ key: i, label: `${by[p[0]].short} vs ${by[p[1]].short}` })), pick, (k) => { pick = k; draw(); });
    legend(root, [{ name: "programmatic", color: KIND_COLOR.surface }, { name: "LLM-judged", color: "#555" }]);
    const body = document.createElement("div");
    root.appendChild(body);
    function draw() {
      body.innerHTML = "";
      const [a, b] = pairs[pick];
      const W = Math.min(root.clientWidth || 600, 560), H = W * 0.85, M = { t: 14, r: 16, b: 46, l: 56 };
      const ext = d3.max(D.features, (f) => Math.max(Math.abs(f[a].coef), Math.abs(f[b].coef))) * 1.08;
      const x = d3.scaleLinear().domain([-ext, ext]).range([M.l, W - M.r]);
      const y = d3.scaleLinear().domain([-ext, ext]).range([H - M.b, M.t]);
      const svg = d3.select(body).append("svg").attr("class", "chart-svg").attr("width", W).attr("height", H).style("margin", "0 auto");
      svg.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).ticks(5).tickSize(-(H - M.t - M.b)).tickFormat(""));
      svg.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(${M.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(W - M.l - M.r)).tickFormat(""));
      svg.append("line").attr("x1", x(-ext)).attr("y1", y(-ext)).attr("x2", x(ext)).attr("y2", y(ext)).attr("stroke", "#bbb").attr("stroke-dasharray", "3 3");
      svg.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).ticks(5).tickSizeOuter(0));
      svg.append("g").attr("class", "chart-axis").attr("transform", `translate(${M.l},0)`).call(d3.axisLeft(y).ticks(5).tickSizeOuter(0));
      svg.append("text").attr("class", "chart-axis-label").attr("x", (M.l + W - M.r) / 2).attr("y", H - 8).attr("text-anchor", "middle").text(`${by[a].short} coefficient`);
      svg.append("text").attr("class", "chart-axis-label").attr("transform", `translate(14,${(M.t + H - M.b) / 2}) rotate(-90)`).attr("text-anchor", "middle").text(`${by[b].short} coefficient`);
      const r = D.coef_corr[`${a}_${b}`];
      svg.append("text").attr("x", M.l + 8).attr("y", M.t + 14).attr("font-size", 13).attr("fill", "#222").text(`r = ${r.toFixed(2)}`);
      svg.selectAll(".pt").data(D.features).join("circle").attr("cx", (f) => x(f[a].coef)).attr("cy", (f) => y(f[b].coef)).attr("r", 4)
        .attr("fill", (f) => (kindOf(f) === "surface" ? KIND_COLOR.surface : "#555")).attr("fill-opacity", 0.75)
        .on("mousemove", (e, f) => showTip(featureTip(f), e)).on("mouseleave", hideTip);
      const far = D.features.slice().sort((p, q) => Math.hypot(q[a].coef, q[b].coef) - Math.hypot(p[a].coef, p[b].coef)).slice(0, 7);
      svg.selectAll(".lbl").data(far).join("text").attr("x", (f) => x(f[a].coef) + 6).attr("y", (f) => y(f[b].coef) + 4)
        .attr("font-size", 11).attr("fill", "#55554f").attr("text-anchor", (f) => (f[a].coef > ext * 0.4 ? "end" : "start"))
        .attr("dx", (f) => (f[a].coef > ext * 0.4 ? -12 : 0)).text((f) => trunc(f.name, 28));
    }
    draw();
  }

  /* ---------- judge ablations ---------- */
  function judge(el) {
    const root = document.getElementById(el);
    if (!root) return;
    const C = D.judge.conditions;
    const order = [
      ["no_rubric", "no rubric"], ["roberta_top1", "top 1 (RoBERTa fit)"], ["roberta_top3", "top 3"], ["roberta_top6", "top 6"], ["roberta_top12", "top 12"],
      ["roberta_top24", "top 24"], ["roberta_top12_no_wordlen", "top 12, no word length"], ["llama_top12", "top 12 (Llama-3B fit)"], ["anagram_top12", "top 12 (Anagram fit)"],
    ].filter(([k]) => C[k]);
    legend(root, CLF.map((c) => ({ name: `agrees with ${c.short}`, color: c.color })));
    const W = Math.min(root.clientWidth || 900, 860), rowH = 30, M = { t: 6, r: 20, b: 40, l: 210 };
    const H = M.t + M.b + rowH * order.length;
    const x = d3.scaleLinear().domain([0.4, 0.85]).range([M.l, W - M.r]);
    const svg = d3.select(root).append("svg").attr("class", "chart-svg").attr("width", W).attr("height", H).style("display", "block").style("margin", "0 auto");
    svg.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).ticks(6).tickSize(-(H - M.t - M.b)).tickFormat(""));
    svg.append("line").attr("x1", x(0.5)).attr("x2", x(0.5)).attr("y1", M.t).attr("y2", H - M.b).attr("stroke", "#999").attr("stroke-dasharray", "3 3");
    svg.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).ticks(6, "%").tickSizeOuter(0));
    svg.append("text").attr("class", "chart-axis-label").attr("x", (M.l + W - M.r) / 2).attr("y", H - 6).attr("text-anchor", "middle").text("judge agreement with the detector (held-out pairs)");
    order.forEach(([k, label], i) => {
      const g = svg.append("g").attr("transform", `translate(0,${M.t + i * rowH})`);
      g.append("text").attr("x", M.l - 10).attr("y", rowH / 2).attr("dy", "0.35em").attr("text-anchor", "end").attr("font-size", 13).attr("fill", "#222").text(label);
      CLF.forEach((c, j) => {
        const v = C[k][c.key], off = rowH * (0.22 + 0.28 * j);
        g.append("line").attr("x1", x(v.lo)).attr("x2", x(v.hi)).attr("y1", off).attr("y2", off).attr("stroke", c.color).attr("stroke-opacity", 0.5).attr("stroke-width", 1.5);
        g.append("circle").attr("cx", x(v.acc)).attr("cy", off).attr("r", 3.3).attr("fill", c.color);
      });
      g.append("rect").attr("class", "chart-hit").attr("width", W).attr("height", rowH)
        .on("mousemove", (e) => showTip(`<div class="tip-head">${esc(label)}</div>${CLF.map((c) => `<div class="tip-row"><span class="tip-swatch" style="background:${c.color}"></span>${c.short}<b>${pct(C[k][c.key].acc)}</b></div>`).join("")}`, e))
        .on("mouseleave", hideTip);
    });
    const pre = document.getElementById("judge-rubric");
    if (pre && C.roberta_top12) pre.textContent = C.roberta_top12.rubric_text.trim();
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
    const DIRS = { add: ["add", "remove"], word_len: ["longer_words", "shorter_words"] };
    const ids = [...new Set(D.causal.filter((r) => r.direction !== "control").map((r) => r.id))];
    function draw() {
      lg.innerHTML = "";
      legend(lg, [{ name: "add the feature (longer words)", color: color() }, { name: "remove it (shorter words)", color: color(), hollow: true }, { name: "control edits, 95% CI", color: "#bbb" }]);
      body.innerHTML = "";
      const rows = ids.map((id) => {
        const [up, down] = id === "word_len" ? DIRS.word_len : DIRS.add;
        const a = D.causal.find((r) => r.id === id && r.direction === up), b = D.causal.find((r) => r.id === id && r.direction === down);
        return { id, up: a, down: b, name: id === "word_len" ? "mean word length (synonym swaps)" : (a || b).name, question: (a || b).question, surface: id === "word_len" };
      });
      rows.sort((p, q) => (q.up ? q.up[clf].mean : 0) - (p.up ? p.up[clf].mean : 0));
      const W = Math.min(root.clientWidth || 900, 980), rowH = 26, M = { t: 6, r: 20, b: 44, l: Math.min(330, W * 0.42) };
      const H = M.t + M.b + rowH * rows.length;
      const vals = D.causal.flatMap((r) => [r[clf].lo, r[clf].hi]);
      const x = d3.scaleLinear().domain([Math.min(-0.05, d3.min(vals)), Math.max(0.05, d3.max(vals))]).nice().range([M.l, W - M.r]);
      const svg = d3.select(body).append("svg").attr("class", "chart-svg").attr("width", W).attr("height", H);
      svg.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).ticks(6).tickSize(-(H - M.t - M.b)).tickFormat(""));
      if (control) svg.append("rect").attr("x", x(control[clf].lo)).attr("width", Math.max(1, x(control[clf].hi) - x(control[clf].lo)))
        .attr("y", M.t).attr("height", H - M.t - M.b).attr("fill", "#bbb").attr("fill-opacity", 0.35);
      svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", M.t).attr("y2", H - M.b).attr("stroke", "#999").attr("stroke-dasharray", "3 3");
      svg.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).ticks(6).tickSizeOuter(0));
      svg.append("text").attr("class", "chart-axis-label").attr("x", (M.l + W - M.r) / 2).attr("y", H - 8).attr("text-anchor", "middle").text("change in detector score after the edit");
      rows.forEach((r, i) => {
        const g = svg.append("g").attr("transform", `translate(0,${M.t + i * rowH})`);
        g.append("text").attr("x", M.l - 10).attr("y", rowH / 2).attr("dy", "0.35em").attr("text-anchor", "end").attr("font-size", 13)
          .style("fill", r.surface ? KIND_COLOR.surface : KIND_COLOR.llm).text(trunc(r.name, 46));
        for (const [key, off, hollow] of [["up", 0.32, false], ["down", 0.68, true]]) {
          const v = r[key];
          if (!v) continue;
          g.append("line").attr("x1", x(v[clf].lo)).attr("x2", x(v[clf].hi)).attr("y1", rowH * off).attr("y2", rowH * off).attr("stroke", color()).attr("stroke-width", 1.5).attr("stroke-opacity", 0.55);
          g.append("circle").attr("cx", x(v[clf].mean)).attr("cy", rowH * off).attr("r", 3.6).attr("fill", hollow ? "#fff" : color()).attr("stroke", color()).attr("stroke-width", 1.5);
        }
        g.append("rect").attr("class", "chart-hit").attr("width", W).attr("height", rowH).on("mousemove", (e) => {
          const line = (key, label) => r[key] ? `<div class="tip-row">${label} (${r[key].verified}/${r[key].n} verified)<b>${f2(r[key][clf].mean)}</b></div>` : "";
          showTip(`<div class="tip-head">${esc(r.name)}</div><div class="tip-sub">${esc(r.question || "")}</div>${line("up", r.surface ? "longer words" : "add")}${line("down", r.surface ? "shorter words" : "remove")}`, e);
        }).on("mouseleave", hideTip);
      });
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
    const fw = (c, k) => D.forward[c.key][k - 1];
    const cell = (m) => `${m.r2.toFixed(2)} · ${pct(m.pair_acc)}`;
    const rows = [
      ["word count only", ...CLF.map((c) => cell(D.baselines[`${c.key}/word_count`]))],
      ["best single feature", ...CLF.map((c) => cell(fw(c, 1)))],
      ["best 3 features", ...CLF.map((c) => cell(fw(c, 3)))],
      ["best 10 features", ...CLF.map((c) => cell(fw(c, 10)))],
      [`all ${D.features.length} features`, ...CLF.map((c) => cell(D.models[`${c.key}/both`]))],
      ["all but word length", ...CLF.map((c) => cell(D.models[`${c.key}/no_wordlen`]))],
      ["<i>the best other detector's score</i>", ...CLF.map((c) => {
        const others = CLF.filter((o) => o.key !== c.key).map((o) => D.reference[`${o.key}_predicts_${c.key}`]);
        return `– · ${pct(Math.max(...others))}`;
      })],
    ];
    table("tbl-fit", ["Predictors", ...CLF.map((c) => `${c.short}<br>R² · pair acc.`)], rows, "fit-table");
  }

  /* ---------- forward selection ---------- */
  function forward(el) {
    const root = document.getElementById(el);
    if (!root) return;
    legend(root, CLF);
    const W = Math.min(root.clientWidth || 700, 640), H = 300, M = { t: 10, r: 20, b: 44, l: 52 };
    const kmax = D.forward.roberta.length;
    const x = d3.scaleLinear().domain([1, kmax]).range([M.l, W - M.r]);
    const all = CLF.map((c) => D.models[`${c.key}/both`].pair_acc);
    const lows = CLF.map((c) => D.forward[c.key][0].pair_acc);
    const y = d3.scaleLinear().domain([Math.min(0.5, d3.min(lows) - 0.02), Math.max(0.8, d3.max(all) + 0.02)]).range([H - M.b, M.t]);
    const svg = d3.select(root).append("svg").attr("class", "chart-svg").attr("width", W).attr("height", H).style("display", "block").style("margin", "0 auto");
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

  /* ---------- evasion ---------- */
  function evasionTable() {
    const E = D.evasion;
    if (!E || !E.baseline) return;
    const order = [
      ["baseline", "No intervention (one sample)"],
      ["quest", "Repeated sampling (QUEST, up to 100 rounds vs RoBERTa)"],
      ["dpo", "DPO on QUEST pairs"],
      ["dpo_raw", "DPO on QUEST pairs, unfiltered"],
      ["rewrite_plain", "Rewrite: \"make it read as human\""],
      ["rewrite_rubric_style", "Rewrite with rubric (avoid AI-side features)"],
      ["rewrite_rubric_full", "Rewrite with rubric (all causal features)"],
    ].filter(([k]) => E[k]);
    const per = (v) => `$${(1000 * v).toFixed(2)}`;
    table("tbl-evasion", ["Method", "Cost per<br>1K outputs", ...CLF.map((c) => `${c.short}<br>flagged`), "Quality<br>(1–10)"],
      order.map(([k, label]) => [label + (k.startsWith("dpo") && E[k].one_time_usd ? ` <span class="tbl-note">+ $${(E[k].one_time_usd + D.cost.quest_mini.train).toFixed(2)} once</span>` : ""),
        per(E[k].usd_per_output), ...CLF.map((c) => pct(E[k][c.key].flagged)), E[k].quality.toFixed(1)]), "evasion-table");
  }

  function evasionExamples() {
    const pre = document.getElementById("rewrite-prompt");
    if (pre && D.rewrite) {
      const [goal, rubric] = D.rewrite.prompts.rewrite_rubric_full;
      pre.textContent = D.rewrite.template.replace("{goal}", goal).replace("{rubric}", rubric).replace("{instruction}", "<instruction>").replace("{text}", "<first answer>");
    }
    const root = document.getElementById("evasion-examples");
    if (!root || !D.evasion_examples || !D.evasion_examples.length) return;
    const label = { baseline: "no intervention", rewrite_rubric_style: "rubric rewrite (avoid AI-side features)", rewrite_rubric_full: "rubric rewrite (all causal features)" };
    root.innerHTML = D.evasion_examples.map((ex) => `<div class="example"><div class="example-q">${esc(ex.instruction)}</div>
      ${Object.keys(label).map((m) => `<div class="example-t"><div class="example-s">${label[m]} · ${CLF.map((c) => `${c.short} ${ex[m][c.key] == null ? "–" : ex[m][c.key].toFixed(2)}`).join(" · ")}</div>${esc(ex[m].text)}</div>`).join("")}</div>`).join("");
  }

  function refTable() {
    table("tbl-ref", ["Predicting →", ...CLF.map((c) => c.short)], CLF.map((a) => [a.short, ...CLF.map((b) => (a.key === b.key ? "—" : pct(D.reference[`${a.key}_predicts_${b.key}`])))]), "ref-table");
  }

  function featureTable() {
    const fs = D.features.slice().sort((a, b) => meanCoef(b) - meanCoef(a));
    table("tbl-features", ["Feature", "Type"], fs.map((f) => [
      `<b style="color:${KIND_COLOR[kindOf(f)]}">${esc(f.name)}</b>${f.kind === "surface" ? "" : `<span class="tbl-q">${esc(f.question)}</span>`}`,
      KIND[f.kind]]), "feature-table");
  }

  function causalTable() {
    const C = D.causal_confirmed;
    if (!C) return;
    const ids = [...new Set(CLF.flatMap((c) => C[c.key]))];
    const name = (id) => (D.features.find((f) => f.id === id) || { name: id }).name;
    const add = (id, c) => (D.causal.find((r) => r.id === id && r.direction === "add") || {})[c];
    const mark = (id, c) => {
      if (!C[c.key].includes(id)) return `<span style="color:#ccc">·</span>`;
      const up = add(id, c.key).mean > 0;
      return `<span style="color:${c.color}" title="${up ? "adding it raises" : "adding it lowers"} the ${c.short} score">${up ? "▲" : "▼"}</span>`;
    };
    const n = (id) => CLF.filter((c) => C[c.key].includes(id)).length;
    ids.sort((a, b) => n(b) - n(a) || add(b, "roberta").mean - add(a, "roberta").mean);
    table("tbl-causal", ["Feature", ...CLF.map((c) => c.short)], ids.map((id) => [esc(name(id)), ...CLF.map((c) => mark(id, c))]), "causal-table");
  }

  function examples() {
    const root = document.getElementById("examples");
    if (!root) return;
    root.innerHTML = D.examples.map((ex) => `<div class="example"><div class="example-q">${esc(ex.instruction)}</div>
      ${ex.texts.map((t) => `<div class="example-t"><div class="example-s">${CLF.map((c) => `${c.short} ${t[c.key].toFixed(2)}`).join(" · ")}</div>${esc(t.text)}
      ${t.features.length ? `<div class="example-f">${t.features.map(esc).join(" · ")}</div>` : ""}</div>`).join("")}</div>`).join("");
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
    agreement("fig-agree");
    judge("fig-judge");
    causal("fig-causal");
    fitTable();
    forward("fig-forward");
    evasionTable();
    evasionExamples();
    refTable();
    featureTable();
    causalTable();
    examples();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
