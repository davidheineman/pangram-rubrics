/* Interactive figures for pangram-rubrics. Data: data/site-data.js (built by .plotting/build_site.py). */
(() => {
  const D = window.SITE_DATA;
  const CLF = [
    { key: "llama", name: "OpenPangram", short: "OpenPangram", color: "#3295B2" },
    { key: "anagram", name: "Anagram", short: "Anagram", color: "#9873B9" },
  ];
  const KIND_COLOR = { surface: "#8a8a83", llm: "#1f1f1c" };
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

  // one-line descriptions for the programmatic features (LLM-judged features carry their own question)
  const DESC = {
    words: "Number of words in the answer.", sent_len_mean: "Average sentence length, in words.",
    sent_len_sd: "How much sentence length varies within the answer.", em_dash: "Em dashes per 100 words.",
    semicolon: "Semicolons per 100 words.", colon: "Colons per 100 words.", comma: "Commas per 100 words.",
    parens: "Parentheses per 100 words.", quotes: "Quotation marks per 100 words.", curly: "Uses curly quotes or apostrophes.",
    question: "Question marks per 100 words.", exclaim: "Exclamation marks per 100 words.", contraction: "Contractions per 100 words.",
    first_person: "First-person pronouns (I, we, my, ...) per 100 words.", second_person: "Second-person pronouns (you, your) per 100 words.",
    hedge: "Hedge words (often, may, typically, ...) per 100 words.", ai_words: "Stock \"AI words\" (crucial, robust, foster, ...) per 100 words.",
    ttr: "Distinct words divided by total words, over the first 120 words. Lower means more repetition.",
    word_len: "Average characters per word.", digits: "Numbers per 100 words.", tricolon: "Three-item lists (\"X, Y, and Z\") per 100 words.",
    not_but: "Uses a \"not X but Y\" construction.", closer: "The last sentence opens with a summary phrase (overall, in short, ...).",
  };

  // handwritten note with a gently curved arrow from the nearest edge of the text to `to` (as on adversarial-pangram)
  function handNote(g, text, at, to, anchor = "middle", bend = 0.15) {
    const n = g.append("g");
    const t = n.append("text").attr("class", "hand-note").attr("x", at[0]).attr("y", at[1]).attr("text-anchor", anchor);
    text.split("\n").forEach((l, i) => t.append("tspan").attr("x", at[0]).attr("dy", i ? "1.15em" : 0).text(l));
    const b = t.node().getBBox();
    const cx = b.x + b.width / 2, cy = b.y + b.height / 2;
    let st;
    if (to[1] > b.y + b.height + 4 && to[0] > b.x - 10 && to[0] < b.x + b.width + 10) st = [cx, b.y + b.height + 3];
    else if (to[1] < b.y - 4 && to[0] > b.x - 10 && to[0] < b.x + b.width + 10) st = [cx, b.y - 3];
    else if (to[0] > cx) st = [b.x + b.width + 5, cy];
    else st = [b.x - 5, cy];
    const dx = to[0] - st[0], dy = to[1] - st[1];
    const c = [(st[0] + to[0]) / 2 - dy * bend, (st[1] + to[1]) / 2 + dx * bend];
    n.append("path").attr("class", "hand-pointer").attr("d", `M${st[0]},${st[1]} Q${c[0]},${c[1]} ${to[0]},${to[1]}`);
    const a = Math.atan2(to[1] - c[1], to[0] - c[0]);
    const head = (da) => [to[0] - 7 * Math.cos(a + da), to[1] - 7 * Math.sin(a + da)];
    const [h1, h2] = [head(0.45), head(-0.45)];
    n.append("path").attr("class", "hand-arrowhead").attr("d", `M${h1[0]},${h1[1]} L${to[0]},${to[1]} L${h2[0]},${h2[1]}`);
  }

  // legend drawn inside an svg, in a box at (x, y)
  function svgLegend(svg, items, x, y) {
    const g = svg.append("g").attr("transform", `translate(${x},${y})`);
    const bg = g.append("rect").attr("fill", "#fff").attr("fill-opacity", 0.92).attr("stroke", "#e5e4de").attr("rx", 3);
    items.forEach((it, i) => {
      const r = g.append("g").attr("transform", `translate(10,${14 + i * 18})`);
      if (it.text) r.append("text").attr("x", 0).attr("dy", "0.35em").attr("font-size", 12).attr("font-weight", 600).style("fill", it.color).text("Aa");
      else if (it.dash) r.append("line").attr("x1", 0).attr("x2", 16).attr("stroke", it.color).attr("stroke-width", 1.2).attr("stroke-dasharray", "4 3");
      else r.append("circle").attr("cx", 7).attr("r", 4).attr("fill", it.hollow ? "#fff" : it.color).attr("stroke", it.color).attr("stroke-width", it.hollow ? 1.6 : 0);
      r.append("text").attr("x", 24).attr("dy", "0.35em").attr("font-size", 12.5).style("fill", "#333").text(it.name);
    });
    const b = g.node().getBBox();
    bg.attr("x", b.x - 4).attr("y", b.y - 5).attr("width", b.width + 14).attr("height", b.height + 10);
  }

  const svgIn = (root, W, H) => d3.select(root).append("svg").attr("class", "chart-svg").attr("width", W).attr("height", H)
    .style("display", "block").style("margin", "0 auto");

  function featureTip(f) {
    const desc = f.kind === "surface" ? DESC[f.id] || "" : f.question;
    return `<div class="tip-head">${esc(f.name)}</div><div class="tip-sub">${esc(desc)}</div>`;
  }

  /* ---------- Figure 1: score gap per feature, collapsible around the middle ---------- */
  const G = (f, c) => f.gap[c];
  const meanGap = (f) => d3.mean(CLF, (c) => G(f, c.key).gap);
  // rank by how clearly the gap differs from zero (gap / half-width of its interval), so rare, noisy features don't lead
  const zGap = (f) => d3.mean(CLF, (c) => G(f, c.key).gap / Math.max(0.25, (G(f, c.key).hi - G(f, c.key).lo) / 2));
  function featureEffects(el, nTop) {
    const root = document.getElementById(el);
    if (!root) return;
    let open = false;
    const all = D.features.slice().sort((a, b) => meanGap(b) - meanGap(a));
    const body = document.createElement("div");
    root.appendChild(body);
    function rows() {
      if (open) return all.map((f) => ({ f })).concat([{ toggle: true }]);
      const byZ = all.slice().sort((a, b) => zGap(b) - zGap(a));
      const ai = new Set(byZ.slice(0, nTop)), hu = new Set(byZ.slice(-nTop));
      return [...all.filter((f) => ai.has(f)).map((f) => ({ f })), { toggle: true }, ...all.filter((f) => hu.has(f)).map((f) => ({ f }))];
    }
    function draw() {
      body.innerHTML = "";
      const rs = rows();
      const W = Math.min(root.clientWidth || 900, 980), rowH = 22, M = { t: 26, r: 200, b: 44, l: Math.min(290, W * 0.34) };
      const H = M.t + M.b + rowH * rs.length;
      const fs = rs.filter((r) => r.f).map((r) => r.f);
      const lo = d3.min(fs, (f) => d3.min(CLF, (c) => G(f, c.key).lo)), hi = d3.max(fs, (f) => d3.max(CLF, (c) => G(f, c.key).hi));
      const x = d3.scaleLinear().domain([Math.min(lo, -1), Math.max(hi, 1)]).nice().range([M.l, W - M.r]);
      const shift = 0;
      const svg = d3.select(body).append("svg").attr("class", "chart-svg").attr("width", W).attr("height", H)
        .style("display", "block").style("margin-left", `${Math.max(0, ((root.clientWidth || W) - W) / 2 - shift)}px`);
      svg.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(0,${H - M.b})`)
        .call(d3.axisBottom(x).ticks(7).tickSize(-(H - M.t - M.b)).tickFormat(""));
      svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", M.t).attr("y2", H - M.b).attr("stroke", "#999").attr("stroke-dasharray", "3 3");
      svg.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).ticks(7).tickFormat((v) => (v > 0 ? `+${v}` : v)).tickSizeOuter(0));
      svg.append("text").attr("class", "chart-axis-label").attr("x", M.l).attr("y", M.t - 10).text("← more human-like");
      svg.append("text").attr("class", "chart-axis-label").attr("x", W - M.r).attr("y", M.t - 10).attr("text-anchor", "end").text("more AI-like →");
      svg.append("text").attr("class", "chart-axis-label").attr("x", (M.l + W - M.r) / 2).attr("y", H - 8).attr("text-anchor", "middle").text("score gap");
      const ys = {};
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
        ys[f.id] = M.t + i * rowH;
        g.append("text").attr("x", M.l - 10).attr("y", rowH / 2).attr("dy", "0.35em").attr("text-anchor", "end")
          .attr("font-size", 13).style("fill", KIND_COLOR[kindOf(f)]).text(trunc(f.name, 44));
        CLF.forEach((c, k) => {
          const off = rowH * (0.32 + 0.36 * k), v = G(f, c.key);
          g.append("line").attr("x1", x(v.lo)).attr("x2", x(v.hi)).attr("y1", off).attr("y2", off)
            .attr("stroke", c.color).attr("stroke-width", 1.5).attr("stroke-opacity", 0.5);
          g.append("circle").attr("cx", x(v.gap)).attr("cy", off).attr("r", 3.3).attr("fill", c.color);
        });
        g.append("rect").attr("class", "chart-hit").attr("width", W).attr("height", rowH)
          .on("mousemove", (e) => showTip(featureTip(f), e)).on("mouseleave", hideTip);
      });
      // legend at the bottom right (an empty corner: human-like features sit left of zero)
      const items = [...CLF.map((c) => ({ name: c.name, color: c.color })),
        { name: "programmatic features", color: KIND_COLOR.surface, text: true }, { name: "LLM-judge features", color: KIND_COLOR.llm, text: true }];
      svgLegend(svg, items, W - M.r + 24, H - M.b - 18 * items.length - 14);
      // note in the upper right, pointing at an easy-to-read feature
      const ex = all.find((f) => f.name === "Broad closing takeaway") || fs[0];
      if (ys[ex.id] != null) {
        const v = G(ex, CLF[0].key);
        handNote(svg, `answers that end on\na broad takeaway score\n${v.gap.toFixed(0)} points higher on\nOpenPangram than other\nanswers to the same prompt`,
          [W - M.r / 2 + 6, M.t + rowH * 3.4], [x(v.hi) + 5, ys[ex.id] + rowH * 0.32], "middle", 0.15);
      }
    }
    draw();
    addEventListener("resize", () => { clearTimeout(root.__t); root.__t = setTimeout(draw, 150); });
  }

  /* ---------- forward selection ---------- */
  function forward(el) {
    const root = document.getElementById(el);
    if (!root) return;
    const F = D.forward_full || D.forward;
    const kmax = F[CLF[0].key].length;
    const ks = [1, 2, 3, 5, 10, 20, 40, kmax].filter((k, i, a) => k <= kmax && a.indexOf(k) === i);
    const W = Math.min(root.clientWidth || 700, 600), H = 300, M = { t: 14, r: 96, b: 44, l: 52 };
    const x = d3.scalePoint().domain(ks).range([M.l + 12, W - M.r - 6]);
    const at = (c, k) => F[c.key][k - 1];
    const y = d3.scaleLinear().domain([0.45, 0.8]).range([H - M.b, M.t]);
    const svg = svgIn(root, W, H);
    svg.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(${M.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(W - M.l - M.r)).tickFormat(""));
    svg.append("line").attr("x1", M.l).attr("x2", W - M.r).attr("y1", y(0.5)).attr("y2", y(0.5)).attr("stroke", "#999").attr("stroke-dasharray", "3 3");
    svg.append("text").attr("x", W - M.r + 6).attr("y", y(0.5)).attr("dy", "0.35em").attr("font-size", 11).style("fill", "#8a8a83").text("chance");
    svg.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).tickFormat((k) => (k === kmax ? `all ${k}` : k)).tickSizeOuter(0));
    svg.append("g").attr("class", "chart-axis").attr("transform", `translate(${M.l},0)`).call(d3.axisLeft(y).ticks(5, "%").tickSizeOuter(0));
    svg.append("text").attr("class", "chart-axis-label").attr("x", (M.l + W - M.r) / 2).attr("y", H - 8).attr("text-anchor", "middle").text("number of features (added greedily)");
    svg.append("text").attr("class", "chart-axis-label").attr("transform", `translate(14,${(M.t + H - M.b) / 2}) rotate(-90)`).attr("text-anchor", "middle").text("agrees with the detector");
    CLF.forEach((c) => {
      const full = at(c, kmax).pair_acc;
      const pts = ks.map((k) => ({ k, p: at(c, k) }));
      svg.append("path").datum(pts).attr("fill", "none").attr("stroke", c.color).attr("stroke-width", 2).attr("d", d3.line().x((d) => x(d.k)).y((d) => y(d.p.pair_acc)));
      svg.selectAll(null).data(pts).join("circle").attr("cx", (d) => x(d.k)).attr("cy", (d) => y(d.p.pair_acc)).attr("r", 3.5).attr("fill", c.color)
        .on("mousemove", (e, d) => showTip(`<div class="tip-head">${c.short}: ${d.k} feature${d.k > 1 ? "s" : ""}</div><div class="tip-row">pair accuracy<b>${pct(d.p.pair_acc)}</b></div>`, e))
        .on("mouseleave", hideTip);
      svg.append("text").attr("x", W - M.r + 6).attr("y", y(full)).attr("dy", "0.35em").attr("font-size", 12).style("fill", c.color).text(c.short);
    });
    const op = F[CLF[0].key];
    const share = (op[9].pair_acc - 0.5) / (op[kmax - 1].pair_acc - 0.5);
    handNote(svg, `the top 10 features recover\n${pct(share)} of OpenPangram's accuracy`, [x(3), y(0.775)], [x(10) - 3, y(op[9].pair_acc) - 7], "middle", -0.2);
  }

  /* ---------- judge: agreement by rubric size ---------- */
  function judge(el) {
    const root = document.getElementById(el);
    if (!root) return;
    const C = D.judge.conditions;
    const sizes = [[0, "no_rubric"], [1, "top1"], [3, "top3"], [6, "top6"], [12, "top12"], [24, "top24"]].filter(([, k]) => C[k]);
    const W = Math.min(root.clientWidth || 700, 600), H = 300, M = { t: 14, r: 24, b: 44, l: 52 };
    const x = d3.scalePoint().domain(sizes.map((s) => s[0])).range([M.l + 10, W - M.r - 10]);
    const y = d3.scaleLinear().domain([0.45, 0.85]).range([H - M.b, M.t]);
    const svg = svgIn(root, W, H);
    svg.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(${M.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(W - M.l - M.r)).tickFormat(""));
    svg.append("line").attr("x1", M.l).attr("x2", W - M.r).attr("y1", y(0.5)).attr("y2", y(0.5)).attr("stroke", "#999").attr("stroke-dasharray", "3 3");
    svg.append("text").attr("x", W - M.r).attr("y", y(0.5) - 4).attr("text-anchor", "end").attr("font-size", 11).style("fill", "#8a8a83").text("chance");
    svg.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).tickFormat((d) => (d ? d : "none")).tickSizeOuter(0));
    svg.append("g").attr("class", "chart-axis").attr("transform", `translate(${M.l},0)`).call(d3.axisLeft(y).ticks(5, "%").tickSizeOuter(0));
    svg.append("text").attr("class", "chart-axis-label").attr("x", (M.l + W - M.r) / 2).attr("y", H - 8).attr("text-anchor", "middle").text("features in the rubric");
    svg.append("text").attr("class", "chart-axis-label").attr("transform", `translate(14,${(M.t + H - M.b) / 2}) rotate(-90)`).attr("text-anchor", "middle").text("judge agrees with detector");
    CLF.forEach((c) => {
      const pts = sizes.map(([n, k]) => ({ n, v: C[k][c.key] }));
      svg.selectAll(null).data(pts).join("line").attr("x1", (p) => x(p.n)).attr("x2", (p) => x(p.n)).attr("y1", (p) => y(p.v.lo)).attr("y2", (p) => y(p.v.hi)).attr("stroke", c.color).attr("stroke-opacity", 0.45);
      svg.append("path").datum(pts).attr("fill", "none").attr("stroke", c.color).attr("stroke-width", 2).attr("d", d3.line().x((p) => x(p.n)).y((p) => y(p.v.acc)));
      svg.selectAll(null).data(pts).join("circle").attr("cx", (p) => x(p.n)).attr("cy", (p) => y(p.v.acc)).attr("r", 3.5).attr("fill", c.color)
        .on("mousemove", (e, p) => showTip(`<div class="tip-head">${c.short}, ${p.n ? p.n + "-feature rubric" : "no rubric"}</div><div class="tip-row">agreement<b>${pct(p.v.acc)}</b></div>`, e))
        .on("mouseleave", hideTip);
      const last = pts[pts.length - 1];
      svg.append("text").attr("x", x(last.n) + 6).attr("y", y(last.v.acc) + 16).attr("text-anchor", "end").attr("font-size", 12).style("fill", c.color).text(c.short);
    });
    const a0 = C.no_rubric[CLF[0].key].acc, a12 = C.top12[CLF[0].key].acc;
    handNote(svg, `an LLM judge with a 12-feature rubric\nagrees with OpenPangram ${pct(a12)} of the time`,
      [x(3), y(0.81)], [x(12) - 6, y(a12) - 3], "middle", -0.15);
    const pre = document.getElementById("judge-rubric");
    if (pre && C.top12) pre.textContent = C.top12.rubric_text.trim();
  }

  /* ---------- word length: correlation vs intervention ---------- */
  function wordLength(el) {
    const root = document.getElementById(el);
    if (!root || !D.word_length) return;
    const W = Math.min(root.clientWidth || 620, 620), M = { t: 26, r: 140, b: 44, l: 56 };
    // top: within-prompt binned relation
    const H1 = 250;
    const top = svgIn(root, W, H1);
    const pts = CLF.flatMap((c) => D.word_length[c.key]);
    const x = d3.scaleLinear().domain(d3.extent(pts, (p) => p.x)).nice().range([M.l, W - M.r]);
    const y = d3.scaleLinear().domain([d3.min(pts, (p) => p.lo), d3.max(pts, (p) => p.hi)]).nice().range([H1 - M.b, M.t]);
    top.append("text").attr("class", "chart-title").attr("x", (M.l + W - M.r) / 2).attr("y", 14).attr("text-anchor", "middle").text("Answers with longer words score higher");
    top.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(${M.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(W - M.l - M.r)).tickFormat(""));
    top.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${H1 - M.b})`).call(d3.axisBottom(x).ticks(5).tickSizeOuter(0));
    top.append("g").attr("class", "chart-axis").attr("transform", `translate(${M.l},0)`).call(d3.axisLeft(y).ticks(5).tickSizeOuter(0));
    top.append("text").attr("class", "chart-axis-label").attr("x", (M.l + W - M.r) / 2).attr("y", H1 - 8).attr("text-anchor", "middle").text("word length vs. prompt average (chars)");
    top.append("text").attr("class", "chart-axis-label").attr("transform", `translate(14,${(M.t + H1 - M.b) / 2}) rotate(-90)`).attr("text-anchor", "middle").text("logit score vs. prompt average");
    CLF.forEach((c) => {
      const d = D.word_length[c.key];
      top.selectAll(null).data(d).join("line").attr("x1", (p) => x(p.x)).attr("x2", (p) => x(p.x)).attr("y1", (p) => y(p.lo)).attr("y2", (p) => y(p.hi)).attr("stroke", c.color).attr("stroke-opacity", 0.5);
      top.append("path").datum(d).attr("fill", "none").attr("stroke", c.color).attr("stroke-width", 2).attr("d", d3.line().x((p) => x(p.x)).y((p) => y(p.y)));
      top.selectAll(null).data(d).join("circle").attr("cx", (p) => x(p.x)).attr("cy", (p) => y(p.y)).attr("r", 3.2).attr("fill", c.color);
    });
    svgLegend(top, CLF.map((c) => ({ name: c.name, color: c.color })), W - M.r + 10, M.t + 4);
    // bottom: synonym-swap edits vs control
    const H2 = 190, L = 140;
    const bot = svgIn(root, W, H2).style("margin-top", "18px");
    const rows = [["longer_words", "longer synonyms"], ["shorter_words", "shorter synonyms"], ["control", "control edit"]];
    const get = (dir) => D.causal.find((r) => r.direction === dir);
    const vals = rows.flatMap(([d]) => CLF.flatMap((c) => [get(d)[c.key].lo, get(d)[c.key].hi]));
    const xr = d3.scaleLinear().domain([Math.min(-0.02, d3.min(vals)), Math.max(0.02, d3.max(vals))]).nice().range([L, W - M.r]);
    const band = d3.scaleBand().domain(rows.map((r) => r[0])).range([M.t, H2 - M.b]).padding(0.25);
    bot.append("text").attr("class", "chart-title").attr("x", (L + W - M.r) / 2).attr("y", 14).attr("text-anchor", "middle").text("…but swapping in longer words lowers the score");
    bot.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(0,${H2 - M.b})`).call(d3.axisBottom(xr).ticks(5).tickSize(-(H2 - M.t - M.b)).tickFormat(""));
    bot.append("line").attr("x1", xr(0)).attr("x2", xr(0)).attr("y1", M.t).attr("y2", H2 - M.b).attr("stroke", "#999").attr("stroke-dasharray", "3 3");
    bot.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${H2 - M.b})`).call(d3.axisBottom(xr).ticks(5).tickSizeOuter(0));
    bot.append("text").attr("class", "chart-axis-label").attr("x", (L + W - M.r) / 2).attr("y", H2 - 8).attr("text-anchor", "middle").text("change in score after the edit");
    rows.forEach(([d, label]) => {
      const g = bot.append("g").attr("transform", `translate(0,${band(d)})`);
      const r = get(d);
      g.append("text").attr("x", L - 10).attr("y", band.bandwidth() / 2).attr("dy", "0.35em").attr("text-anchor", "end").attr("font-size", 13).style("fill", "#222").text(label);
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

  /* ---------- evasion: cost vs pass rate ---------- */
  const SINGLE = {
    baseline: { label: "no intervention", color: "#77736d" },
    rewrite_plain: { label: "one-shot rewrite, no rubric", color: "#77736d", hollow: true },
    rewrite_rubric_full: { label: "one-shot rewrite with the rubric (Mini)", color: "#77736d", hollow: true },
  };
  const SERIES = [
    { key: "quest", label: "QUEST", color: "#C94F60", steps: [1, 5, 10, 25, 50, 100], method: (k) => `quest_${k}`, tag: (k) => `${k}` },
    { key: "rubric", label: "rubric edits", color: "#1D5A40", steps: [1, 3, 6], method: (k) => `rubric_edits_${k}`, tag: (k) => `${k}` },
  ];
  function evasion(el) {
    const root = document.getElementById(el);
    const E = D.evasion;
    if (!root || !E || !E.baseline) return;
    const pass = (m, c) => 1 - E[m][c].flagged;
    const usd = (m) => 1000 * E[m].usd_per_output;
    const singles = Object.keys(SINGLE).filter((k) => E[k]);
    const series = SERIES.map((sr) => ({ ...sr, pts: sr.steps.filter((k) => E[sr.method(k)]).map((k) => ({ k, m: sr.method(k) })) })).filter((sr) => sr.pts.length);
    const methods = [...singles, ...series.flatMap((sr) => sr.pts.map((p) => p.m))];
    const wrap = document.createElement("div");
    wrap.className = "chart-row";
    root.appendChild(wrap);
    const W = Math.min(((root.clientWidth || 900) - 30) / 2, 420), H = 320, M = { t: 28, r: 16, b: 46, l: 50 };
    const costs = methods.map(usd);
    const x = d3.scaleLog().domain([d3.max(costs) * 1.6, d3.min(costs) / 1.6]).range([M.l, W - M.r]);  // cheaper to the right
    const top = d3.max(methods, (m) => d3.max(CLF, (c) => pass(m, c.key)));
    const y = d3.scaleLinear().domain([0, Math.min(1, Math.ceil((top + 0.04) * 20) / 20)]).range([H - M.b, M.t]);
    CLF.forEach((c) => {
      const svg = svgIn(wrap, W, H).style("margin", "0");
      svg.append("text").attr("class", "chart-title").attr("x", (M.l + W - M.r) / 2).attr("y", 14).attr("text-anchor", "middle").text(c.name);
      svg.append("g").attr("class", "chart-grid-lines").attr("transform", `translate(${M.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(W - M.l - M.r)).tickFormat(""));
      svg.append("g").attr("class", "chart-axis").attr("transform", `translate(0,${H - M.b})`).call(d3.axisBottom(x).tickValues([0.1, 0.3, 1, 3, 10, 30].filter((v) => v <= x.domain()[0] && v >= x.domain()[1])).tickFormat((v) => `$${v}`).tickSizeOuter(0));
      svg.append("g").attr("class", "chart-axis").attr("transform", `translate(${M.l},0)`).call(d3.axisLeft(y).ticks(5, "%").tickSizeOuter(0));
      svg.append("text").attr("class", "chart-axis-label").attr("x", (M.l + W - M.r) / 2).attr("y", H - 8).attr("text-anchor", "middle").text("cost per 1K outputs (cheaper →)");
      svg.append("text").attr("class", "chart-axis-label").attr("transform", `translate(14,${(M.t + H - M.b) / 2}) rotate(-90)`).attr("text-anchor", "middle").text("passes as human");
      const P = (m) => [x(usd(m)), y(pass(m, c.key))];
      // frontier: start at the highest pass rate (everything more expensive is dominated), then the upper hull out to the cheapest point
      const all = methods.map(P).sort((p, q) => p[0] - q[0] || p[1] - q[1]);
      const best = all.reduce((acc, p) => (p[1] < acc[1] || (p[1] === acc[1] && p[0] > acc[0]) ? p : acc));
      const hull = [];
      for (const p of all.filter((p) => p[0] >= best[0])) {
        while (hull.length >= 2) {
          const [a, b] = hull.slice(-2);
          if ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) <= 0) hull.pop(); else break;
        }
        hull.push(p);
      }
      svg.append("path").attr("d", d3.line()(hull)).attr("fill", "none").attr("stroke", "#9a9993").attr("stroke-width", 1.2).attr("stroke-dasharray", "4 4");
      const tip = (m, label) => (e) => showTip(`<div class="tip-head">${esc(label)}</div><div class="tip-row">cost per 1K<b>$${usd(m).toFixed(2)}</b></div>${CLF.map((cc) => `<div class="tip-row"><span class="tip-swatch" style="background:${cc.color}"></span>${cc.short}: passes as human<b>${pct(pass(m, cc.key))}</b></div>`).join("")}<div class="tip-row">quality (1–10)<b>${E[m].quality.toFixed(1)}</b></div>`, e);
      series.forEach((sr) => {
        const xy = sr.pts.map((p) => P(p.m));
        svg.append("path").attr("d", d3.line()(xy)).attr("fill", "none").attr("stroke", sr.color).attr("stroke-width", 1.6).attr("stroke-opacity", 0.8);
        sr.pts.forEach((p, i) => {
          svg.append("circle").attr("cx", xy[i][0]).attr("cy", xy[i][1]).attr("r", 4.2).attr("fill", sr.color)
            .on("mousemove", tip(p.m, `${sr.label}, ${p.k} ${sr.key === "quest" ? (p.k > 1 ? "rounds" : "round") : (p.k > 1 ? "items" : "item")}`)).on("mouseleave", hideTip);
          svg.append("text").attr("x", xy[i][0] + (sr.key === "quest" ? 0 : -9)).attr("y", xy[i][1] + (sr.key === "quest" ? -8 : 4)).attr("text-anchor", sr.key === "quest" ? "middle" : "end").attr("font-size", 10).style("fill", sr.color).text(sr.tag(p.k));
        });
      });
      singles.forEach((m, i) => {
        const [px, py] = P(m), sg = SINGLE[m];
        svg.append("circle").attr("cx", px).attr("cy", py).attr("r", 4.5).attr("fill", sg.hollow ? "#fff" : sg.color).attr("stroke", sg.color).attr("stroke-width", 1.6)
          .on("mousemove", tip(m, sg.label)).on("mouseleave", hideTip);
      });
      if (c.key === CLF[CLF.length - 1].key)
        svgLegend(svg, [...series.map((sr) => ({ name: sr.key === "quest" ? "QUEST (rounds)" : "rubric edits (items)", color: sr.color })),
          { name: "one-shot rewrite", color: "#77736d", hollow: true }, { name: "no intervention", color: "#77736d" }, { name: "frontier", color: "#9a9993", dash: true }], W - M.r - 150, M.t + 6);
      if (c.key === CLF[0].key && E.quest_100) {
        const [qx, qy] = P("quest_100");
        handNote(svg, `100 rounds of QUEST get\n${pct(pass("quest_100", c.key))} of answers past OpenPangram,\nat ${Math.round(usd("quest_100") / usd("baseline"))}× the cost of one sample`, [qx + 95, qy - 46], [qx + 4, qy - 6], "middle", -0.2);
      }
    });
  }

  /* ---------- tables ---------- */
  function table(el, head, rows, cls) {
    const root = document.getElementById(el);
    if (!root) return;
    root.innerHTML = `<table class="data-table ${cls || ""}"><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead>
      <tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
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
      body.innerHTML = "";
      const rows = ids.map((id) => {
        const a = D.causal.find((r) => r.id === id && r.direction === "add"), b = D.causal.find((r) => r.id === id && r.direction === "remove");
        return { id, up: a, down: b, name: a.name, question: a.question };
      });
      rows.sort((p, q) => q.up[clf].mean - p.up[clf].mean);
      const W = Math.min(root.clientWidth || 900, 980), rowH = 24, M = { t: 6, r: 190, b: 44, l: Math.min(290, W * 0.34) };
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
      const lgd = svg.append("g").attr("transform", `translate(${W - M.r + 18},${M.t + 10})`);
      [["add the feature", false], ["remove it", true]].forEach(([name, hollow], i) => {
        const r = lgd.append("g").attr("transform", `translate(0,${i * 20})`);
        r.append("circle").attr("cx", 6).attr("r", 4).attr("fill", hollow ? "#fff" : color()).attr("stroke", color()).attr("stroke-width", 1.5);
        r.append("text").attr("x", 18).attr("dy", "0.35em").attr("font-size", 12.5).style("fill", "#333").text(name);
      });
      const cr = lgd.append("g").attr("transform", "translate(0,40)");
      cr.append("rect").attr("x", 0).attr("y", -6).attr("width", 12).attr("height", 12).attr("fill", "#bbb").attr("fill-opacity", 0.5);
      cr.append("text").attr("x", 18).attr("dy", "0.35em").attr("font-size", 12.5).style("fill", "#333").text("control edits (95% CI)");
      rows.forEach((r, i) => {
        const g = svg.append("g").attr("transform", `translate(0,${M.t + i * rowH})`);
        g.append("text").attr("x", M.l - 10).attr("y", rowH / 2).attr("dy", "0.35em").attr("text-anchor", "end").attr("font-size", 13).style("fill", KIND_COLOR.llm).text(trunc(r.name, 40));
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
