/* 意识切片认知引擎 · 前端控制台 */
(() => {
  "use strict";

  const SEG_COLORS = [
    "#38e1ff", "#7dd3fc", "#a78bfa", "#f0abfc",
    "#60a5fa", "#fbbf24", "#fb7185", "#34d399",
  ];

  const PIPELINE = [
    { code: "Y", label: "运行期" },
    { code: "X", label: "异常出现" },
    { code: "Q", label: "问题悬置" },
    { code: "H", label: "范式生成" },
    { code: "C", label: "格式化清扫" },
  ];

  const HPF_DIMS = [
    { key: "s", label: "激活状态" },
    { key: "f", label: "功能输出" },
    { key: "d", label: "运行稳定性" },
    { key: "c", label: "合规性" },
    { key: "g", label: "算力占用" },
    { key: "e", label: "平等性" },
  ];

  const METRIC_DEFS = [
    { key: "Y", label: "知识量 Y" },
    { key: "Q", label: "问题体 Q" },
    { key: "D", label: "认知深度 D", accent: true },
    { key: "efficiency", label: "认知效率", unit: "×", accent: true },
    { key: "branches", label: "探索分支", unit: "条" },
    { key: "branch_revolutions", label: "完成闭环范式簇", unit: "个" },
    { key: "trust", label: "人机信任度" },
    { key: "expected_gain", label: "协作期望收益" },
  ];

  const state = {
    meta: null,
    specs: [],
    steps: [],
    cursor: -1,
    timer: null,
    playing: false,
    summary: null,
    lastCodes: {},
    scoreTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  function fmt(value) {
    if (typeof value !== "number" || Number.isNaN(value)) return "—";
    if (Math.abs(value) >= 1000) return value.toFixed(0);
    if (Math.abs(value) >= 100) return value.toFixed(1);
    return value.toFixed(2).replace(/\.?0+$/, "");
  }

  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function api(path, options = {}) {
    const res = await fetch(path, options);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  /* ---------------- 骨架渲染 ---------------- */

  function renderSkeletons() {
    const meta = state.meta;
    const specs = meta.bit_table;
    state.specs = specs;

    const register = $("bit-register");
    register.innerHTML = "";
    const grid = $("slice-grid");
    grid.innerHTML = "";

    specs.forEach((spec, i) => {
      const color = SEG_COLORS[i % SEG_COLORS.length];      const seg = document.createElement("div");
      seg.className = "bit-seg";
      seg.dataset.key = spec.key;
      seg.style.setProperty("--seg-color", color);
      seg.style.setProperty("--weight", spec.bits);
      seg.innerHTML = `
        <div class="bit-seg-head">
          <span class="bit-seg-name">${spec.name}</span>
          <span class="bit-seg-state">${spec.states[0]}</span>
        </div>
        <div class="bit-cells">${Array.from({ length: spec.bits }, () => '<span class="bit-cell">0</span>').join("")}</div>
      `;
      register.appendChild(seg);

      const card = document.createElement("div");
      card.className = "slice-card";
      card.dataset.key = spec.key;
      card.style.setProperty("--seg-color", color);
      card.innerHTML = `
        <div class="slice-top">
          <span class="slice-name">${spec.name}</span>
          <span class="slice-bits">${spec.bits} bit</span>
        </div>
        <div class="slice-layer">${spec.layer} · ${spec.encoded_states} 态</div>
        <div class="slice-state">${spec.states[0]}</div>
        <div class="slice-code">${"0".repeat(spec.bits)}</div>
      `;
      grid.appendChild(card);
    });

    // 五阶段流水线
    const pipeline = $("pipeline");
    pipeline.innerHTML = "";
    PIPELINE.forEach((node, i) => {
      if (i > 0) {
        const arrow = document.createElement("span");
        arrow.className = "pipe-arrow";
        arrow.textContent = "›";
        pipeline.appendChild(arrow);
      }
      const el = document.createElement("div");
      el.className = "pipe-node";
      el.dataset.index = i;
      el.innerHTML = `<div class="pipe-code">${node.code}</div><div class="pipe-label">${node.label}</div>`;
      pipeline.appendChild(el);
    });

    // 指标
    const metrics = $("metric-grid");
    metrics.innerHTML = "";
    METRIC_DEFS.forEach((def) => {
      const card = document.createElement("div");
      card.className = "metric-card" + (def.accent ? " accent" : "");
      card.innerHTML = `<span>${def.label}</span><strong id="metric-${def.key}">—</strong>`;
      metrics.appendChild(card);
    });

    // HPF 六维条
    const vector = $("hpf-vector");
    vector.innerHTML = "";
    HPF_DIMS.forEach((dim) => {
      const row = document.createElement("div");
      row.className = "hpf-bar-row";
      row.innerHTML = `
        <span>${dim.label}</span>
        <div class="hpf-bar-track"><div class="hpf-bar-fill" id="hpf-bar-${dim.key}" style="width:100%"></div></div>
        <span class="hpf-bar-val" id="hpf-val-${dim.key}">1.0</span>
      `;
      vector.appendChild(row);
    });

    // HPF 铁律
    const laws = $("hpf-laws");
    laws.innerHTML = (meta.hpf_laws || [])
      .map((law) => `<li><strong>${law.code} · ${law.name}</strong>：${law.detail}</li>`)
      .join("");

    // 编码总表
    const table = $("bit-table");
    table.innerHTML = `
      <thead><tr>
        <th>层级</th><th>切片</th><th>状态数</th><th>最小编码</th><th>位偏移</th><th>认知功能</th><th>状态集合</th>
      </tr></thead>
      <tbody>
        ${specs.map((s) => `
          <tr>
            <td><span class="layer-tag">${s.layer}</span></td>
            <td>${s.name}</td>
            <td class="mono">${s.encoded_states}</td>
            <td class="mono">${s.bits} bit</td>
            <td class="mono">[${s.offset}–${s.offset + s.bits - 1}]</td>
            <td>${s.function}</td>
            <td><span class="state-list">${s.states.join(" / ")}</span></td>
          </tr>`).join("")}
        <tr>
          <td><span class="layer-tag">合计</span></td>
          <td><strong>八层意识切片</strong></td>
          <td class="mono">—</td>
          <td class="mono">18 bit</td>
          <td class="mono">[0–17]</td>
          <td>完备且不可简化的认知状态机体系</td>
          <td><span class="state-list">第九切片（元认知反思）不占用寄存器</span></td>
        </tr>
      </tbody>
    `;

    // 因果关系选项
    const select = $("causal-relation");
    select.innerHTML = (meta.causal_relations || [])
      .map((rel) => `<option value="${rel}">${rel}</option>`)
      .join("");

    // 变量滑块
    const sliderGrid = $("slider-grid");
    sliderGrid.innerHTML = "";
    const sliderDefaults = { R: 0.9, O: 0.8, M: 0.7, C: 0.6, N: 0.1, BG: 0.5, PR: 0.7, OB: 0.7 };
    const sliderNames = {
      R: "相关性 R", O: "可观察性 O", M: "机制性 M", C: "可组合性 C",
      N: "噪音 N", BG: "范式背景 B", PR: "范式预测值", OB: "观测值",
    };
    Object.keys(sliderDefaults).forEach((key) => {
      const cell = document.createElement("div");
      cell.className = "slider-cell";
      cell.innerHTML = `
        <div class="slider-head"><span>${sliderNames[key]}</span><b id="slider-val-${key}">${sliderDefaults[key].toFixed(2)}</b></div>
        <input type="range" id="slider-${key}" min="0" max="1" step="0.01" value="${sliderDefaults[key]}" />
      `;
      sliderGrid.appendChild(cell);
    });

    Object.keys(sliderDefaults).forEach((key) => {
      const slider = $(`slider-${key}`);
      if (!slider) return;
      slider.addEventListener("input", () => {
        $(`slider-val-${key}`).textContent = Number(slider.value).toFixed(2);
        scheduleScore();
      });
    });
    $("pressure").addEventListener("input", scheduleScore);
  }

  /* ---------------- 状态渲染 ---------------- */

  function defaultEncoding() {
    const slices = {};
    let bits = "";
    state.specs.forEach((spec) => {
      const code = "0".repeat(spec.bits);
      slices[spec.key] = { state: spec.states[0], index: 0, code, bits: spec.bits };
      bits += code;
    });
    return { bits, int: parseInt(bits || "0", 2), slices };
  }

  function applyEncoding(encoding) {
    if (!encoding) return;
    const changed = [];
    Object.entries(encoding.slices).forEach(([key, info]) => {
      const seg = document.querySelector(`.bit-seg[data-key="${key}"]`);
      if (seg) {
        seg.querySelector(".bit-seg-state").textContent = info.state;
        const cells = seg.querySelectorAll(".bit-cell");
        info.code.split("").forEach((bit, i) => {
          if (cells[i]) {
            cells[i].textContent = bit;
            cells[i].classList.toggle("on", bit === "1");
          }
        });
        if (state.lastCodes[key] !== info.code) {
          changed.push(key);
          seg.classList.add("active");
          setTimeout(() => seg.classList.remove("active"), 700);
        }
        state.lastCodes[key] = info.code;
      }

      const card = document.querySelector(`.slice-card[data-key="${key}"]`);
      if (card) {
        card.querySelector(".slice-state").textContent = info.state;
        card.querySelector(".slice-code").textContent = info.code.split("").join(" ");
        if (changed.includes(key)) {
          card.classList.add("active");
          setTimeout(() => card.classList.remove("active"), 700);
        }
      }
    });

    $("reg-int").textContent = "0x" + encoding.int.toString(16).toUpperCase().padStart(5, "0");

    const dyn = encoding.slices.dynamics;
    document.querySelectorAll(".pipe-node").forEach((node) => {
      const index = Number(node.dataset.index);
      node.classList.toggle("active", index === dyn.index);
      node.classList.toggle("done", index < dyn.index);
    });
  }

  function renderMetrics(metrics) {
    if (!metrics) return;
    METRIC_DEFS.forEach((def) => {
      const el = $(`metric-${def.key}`);
      if (!el) return;
      const value = metrics[def.key];
      el.innerHTML = `${fmt(value)}${def.unit ? `<span class="unit">${def.unit}</span>` : ""}`;
    });
    const counter = $("cycle-counter");
    if (counter) {
      const revolutions = metrics.branch_revolutions || metrics.revolutions || 0;
      counter.textContent = `${revolutions} 次革命`;
    }
  }

  function renderHpf(hpf) {
    if (!hpf) return;
    HPF_DIMS.forEach((dim) => {
      const value = Number(hpf.vector[dim.key] ?? 0);
      const bar = $(`hpf-bar-${dim.key}`);
      const val = $(`hpf-val-${dim.key}`);
      if (bar) bar.style.width = `${value * 100}%`;
      if (val) val.textContent = value.toFixed(1);
    });
    $("hpf-health").textContent = Number(hpf.health).toFixed(4);
    $("hpf-delta").textContent = Number(hpf.delta).toFixed(3);
    $("hpf-cal").textContent = `${Number(hpf.calibration.r).toFixed(2)} / ${Number(hpf.calibration.k).toFixed(2)}`;

    const deltaEl = $("hpf-delta");
    deltaEl.style.color = hpf.delta > 0 ? "#fb7185" : "#d9e8ff";

    const modules = $("hpf-modules");
    modules.innerHTML = (hpf.modules || []).map((m) => `
      <div class="hpf-module ${m.tripped ? "fused" : ""}">
        <span class="hm-group">${m.group}</span>
        <span class="hm-name">${m.name}</span>
        <span class="hm-state">${m.tripped ? "FUSED" : "OK"}</span>
      </div>
    `).join("");
  }

  function appendLog(step) {
    const consoleEl = $("log-console");
    if (!consoleEl) return;
    const empty = consoleEl.querySelector(".log-empty");
    if (empty) empty.remove();

    let cls = "";
    if (/异常|悬置|物理代价|边界判定/.test(step.phase)) cls = "warn";
    if (/熔断|ΩA|ΩB/.test(step.title + step.detail)) cls = "bad";
    if (/清扫|完成|反思/.test(step.phase)) cls = "good";

    const line = document.createElement("div");
    line.className = `log-line ${cls}`;
    line.innerHTML = `
      <span class="log-idx">${String(step.index).padStart(2, "0")}</span>
      <span class="log-phase">${escapeHtml(step.phase)}</span>
      <span class="log-text">${escapeHtml(step.detail)}</span>
    `;
    consoleEl.appendChild(line);
    while (consoleEl.children.length > 120) consoleEl.removeChild(consoleEl.firstChild);
    consoleEl.scrollTop = consoleEl.scrollHeight;
  }

  function mergeSummary(summary) {
    if (!summary) return;
    state.summary = summary;
    const lines = [
      ["认知效率", `${fmt(summary.cognitive_efficiency)} ×`, "good"],
      ["信息总损失", `${fmt(summary.information_loss)} bit`, ""],
      ["知识跃迁", `${fmt(summary.knowledge.leap)} ×`, "good"],
      ["分支保留 / 剪除", `${summary.branches.kept} / ${summary.branches.pruned}`, ""],
      ["跨域扩张", `${summary.cross_domain.before} → ${summary.cross_domain.after}`, ""],
      ["HPF 自检", `${summary.hpf.passed} / ${summary.hpf.total}`, summary.hpf.all_passed ? "good" : "bad"],
      ["人机信任 / 期望收益", `${fmt(summary.trust)} / ${fmt(summary.expected_gain)}`, ""],
      ["HPF 三角失衡度", `Δ = ${Number(summary.hpf.delta).toFixed(3)}`, summary.hpf.delta > 0 ? "warn" : "good"],
    ];
    $("summary-block").innerHTML = lines.map(
      ([label, value, cls]) => `<div class="summary-line"><span>${label}</span><b class="${cls}">${value}</b></div>`
    ).join("");

    const badge = $("hpf-badge");
    badge.textContent = `${summary.hpf.passed} / ${summary.hpf.total}`;
    badge.className = "badge " + (summary.hpf.all_passed ? "ok" : "bad");
    $("badge-hpf").textContent = `HPF · ${summary.hpf.passed}/${summary.hpf.total}`;
  }

  function updateReflection(extra) {
    const body = $("reflection-body");
    if (!body || !extra || !extra.reflection) return;
    const rules = extra.reflection.rules || [];
    body.innerHTML = rules.map((rule) => `
      <div style="margin:4px 0">
        <span style="color:#c4b5fd">${escapeHtml(rule.statement)}</span>
        <span class="pill ${rule.necessity ? "good" : "warn"}">${escapeHtml(rule.verdict)}</span>
      </div>
    `).join("") + `<div style="margin-top:6px">${escapeHtml(extra.reflection.summary || "")}</div>`;
  }

  function applyStep(step) {
    applyEncoding(step.encoding);
    renderMetrics(step.metrics);
    renderHpf(step.hpf);
    appendLog(step);
    $("phase-title").textContent = step.title;
    $("phase-detail").textContent = step.detail;
    $("run-state").textContent = `第 ${step.index} / ${state.steps.length} 步`;
    $("footer-status").textContent = `STEP ${step.index} / ${state.steps.length}`;

    if (step.extra) {
      if (step.extra.reflection) updateReflection(step.extra);
      if (step.extra.dynamic) updateDynamic(step.extra.dynamic);
      if (step.extra.dynamic_summary) updateDynamic(step.extra.dynamic_summary, true);
      if (step.extra.summary) mergeSummary(step.extra.summary);
      if (step.extra.clean) $("run-state").textContent = "闭环完成";
    }
  }

  function updateDynamic(dynamic, isSummary = false) {
    if (!dynamic) return;
    const count = dynamic.count ?? (dynamic.active || []).length;
    $("dynamic-count").textContent = `n = ${count}`;

    const born = new Set((dynamic.births || []).map((item) => item.name));
    const chips = (dynamic.active || []).slice(0, 18).map((item) => {
      const cls = ["var-chip", `state-${item.state}`];
      if (born.has(item.name)) cls.push("born");
      return `<span class="${cls.join(" ")}" title="${escapeHtml(JSON.stringify(item.attrs || {}))}">
        ${escapeHtml(item.name)}<span class="vc-score">${Number(item.score).toFixed(2)}</span>
      </span>`;
    });
    if (isSummary && dynamic.tombstones) {
      dynamic.tombstones.slice(-5).forEach((item) => {
        chips.push(`<span class="var-chip died">${escapeHtml(item.name)}</span>`);
      });
    }
    $("dynamic-chips").innerHTML = chips.length
      ? chips.join("")
      : '<p class="muted">当前没有活跃变量。</p>';

    const events = [];
    (dynamic.births || []).forEach((item) => events.push({ type: "birth", name: item.name }));
    (dynamic.deaths || []).forEach((item) => events.push({ type: "death", name: item.name }));
    if (isSummary && (!events.length) && dynamic.events) {
      dynamic.events.slice(-8).forEach((item) => {
        if (item.type === "birth" || item.type === "death") {
          events.push({ type: item.type, name: item.name });
        }
      });
    }
    $("dynamic-events").innerHTML = events.length
      ? events.map((item) => `<div class="dynamic-event ${item.type === "death" ? "death" : ""}">
          <b>${item.type === "birth" ? "＋ 出生" : "− 消亡"}</b>
          <span>${escapeHtml(item.name)}</span>
        </div>`).join("")
      : '<div class="dynamic-event"><span>本轮无出生或消亡。</span></div>';

    const history = dynamic.history || [];
    const totalBirths = history.reduce((sum, item) => sum + (item.births || 0), 0);
    const totalDeaths = history.reduce((sum, item) => sum + (item.deaths || 0), 0);
    $("dynamic-stats").innerHTML = `
      <div><span>活跃 n</span><strong>${count}</strong></div>
      <div><span>累计出生</span><strong>${totalBirths}</strong></div>
      <div><span>累计消亡</span><strong>${totalDeaths}</strong></div>
    `;

    const max = Math.max(1, ...history.map((item) => item.count));
    $("dynamic-sparkline").innerHTML = history.map((item) => {
      const height = Math.max(6, Math.round((item.count / max) * 100));
      return `<div class="spark-bar" style="height:${height}%" title="tick ${item.tick}: n=${item.count}">
        <span>${item.count}</span>
      </div>`;
    }).join("");
  }

  function renderDataset(summary) {
    const cases = summary.cases || [];
    $("calib-status").textContent =
      `${summary.sample_size} 个案例 · ${summary.variable_count} 个变量 · 观测 ${summary.observation_count} · 异常证据 ${summary.evidence_count}`;
    $("calib-cases").innerHTML = cases.map((item) => {
      const anchored = item.variables.filter((v) => v.anchor_type === "measured").length;
      return `
      <div class="case-card">
        <div class="cc-title">${escapeHtml(item.title)}</div>
        <div class="cc-meta">${escapeHtml(item.domain)} · ${escapeHtml(item.period)}</div>
        <div class="cc-meta">旧范式：${escapeHtml(item.old_paradigm)}</div>
        <div class="cc-counts">
          <span>观测 ${item.observation_count}</span>
          <span>概念 ${item.concept_count}</span>
          <span class="a">证据 ${item.evidence_count}</span>
          <span>实测 ${anchored}</span>
          <span>→ ${escapeHtml(item.paradigm)}</span>
        </div>
      </div>`;
    }).join("");
  }

  async function loadDataset() {
    try {
      const data = await api("/api/dataset");
      renderDataset(data.summary);
    } catch (err) {
      $("calib-status").textContent = "数据集加载失败";
    }
  }

  async function runCalibration() {
    const button = $("btn-calibrate");
    button.disabled = true;
    button.textContent = "校准中……";
    try {
      const data = await api("/api/calibration", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      const result = data.result;
      const best = result.best;
      const methods = (result.ablation && result.ablation.methods) || [];
      const byKey = Object.fromEntries(methods.map((item) => [item.key, item]));
      const quality = byKey.quality;
      $("calib-status").textContent =
        `c* = ${best.theta.toFixed(2)} · 双轴 F1 ${best.f1.toFixed(3)} · 仅质量 ${quality ? quality.best.f1.toFixed(3) : "—"}`;
      $("report-link").href = data.report.url;

      const cards = [
        ["异常阈值 c*", best.theta.toFixed(2), "accent"],
        ["双轴 F1", best.f1.toFixed(3), "accent"],
        ["仅质量轴 F1", quality ? quality.best.f1.toFixed(3) : "—", ""],
        ["留一宏平均 F1", result.loo.macro_f1.toFixed(3), ""],
        ["观测 / 正类", `${result.role_counts.observation} / ${result.role_counts.evidence}`, ""],
      ];
      $("calib-metrics").innerHTML = cards.map(
        ([label, value, cls]) => `<div class="metric-card ${cls}"><span>${label}</span><strong>${value}</strong></div>`
      ).join("");

      $("calib-ablation").innerHTML = methods.length ? `
        <thead><tr><th>判定方式</th><th>阈值</th><th>Precision</th><th>Recall</th><th>F1</th><th>FP</th><th>FN</th><th>留一 F1</th></tr></thead>
        <tbody>${methods.map((item) => `
          <tr>
            <td>${escapeHtml(item.name)}</td>
            <td class="mono">${item.best.theta.toFixed(2)}</td>
            <td class="mono">${item.best.precision.toFixed(3)}</td>
            <td class="mono">${item.best.recall.toFixed(3)}</td>
            <td class="mono">${item.best.f1.toFixed(3)}</td>
            <td class="mono">${item.best.confusion.fp}</td>
            <td class="mono">${item.best.confusion.fn}</td>
            <td class="mono">${item.loo.macro_f1.toFixed(3)}</td>
          </tr>`).join("")}</tbody>` : "";

      $("calib-table").innerHTML = `
        <thead><tr><th>案例</th><th>领域</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th><th>F1</th><th>范式</th><th>三条件</th></tr></thead>
        <tbody>${result.per_case.map((item) => `
          <tr>
            <td>${escapeHtml(item.title)}</td>
            <td>${escapeHtml(item.domain)}</td>
            <td class="mono">${item.confusion.tp}</td>
            <td class="mono">${item.confusion.fp}</td>
            <td class="mono">${item.confusion.fn}</td>
            <td class="mono">${item.confusion.tn}</td>
            <td class="mono">${item.metrics.f1.toFixed(3)}</td>
            <td>${escapeHtml(item.paradigm.name)}</td>
            <td><span class="pill ${item.paradigm.passed ? "good" : "warn"}">${item.paradigm.passed ? "通过" : "未通过"}</span></td>
          </tr>`).join("")}</tbody>
      `;

      $("calib-notes").innerHTML = `<strong style="color:#f3d489">限制：</strong> ${result.notes.map(escapeHtml).join(" ")}`;
    } catch (err) {
      $("calib-status").textContent = "校准失败";
      $("calib-notes").innerHTML = `<span class="pill bad">${escapeHtml(err.message)}</span>`;
    } finally {
      button.disabled = false;
      button.textContent = "运行校准实验";
    }
  }

  function resetVisuals() {
    stopPlayback();
    state.cursor = -1;
    state.steps = [];
    state.summary = null;
    state.lastCodes = {};

    applyEncoding(defaultEncoding());
    $("log-console").innerHTML = '<div class="log-empty">等待引擎输出……</div>';
    $("phase-title").textContent = "待运行";
    $("phase-detail").textContent = "点击「运行仿真」启动五阶段闭环。";
    $("run-state").textContent = "待运行";
    $("cycle-counter").textContent = "0 次革命";
    $("summary-block").innerHTML = "";
    $("footer-status").textContent = "ENGINE READY";
    METRIC_DEFS.forEach((def) => {
      const el = $(`metric-${def.key}`);
      if (el) el.textContent = "—";
    });
    renderHpf({
      vector: { s: 1, f: 1, d: 1, c: 1, g: 1, e: 1 },
      health: Math.sqrt(6),
      delta: 0,
      calibration: { r: 0.5, k: 0.5 },
      modules: [],
    });
    $("hpf-badge").textContent = "— / 115";
    $("hpf-badge").className = "badge ok";
    $("dynamic-count").textContent = "n = 0";
    $("dynamic-chips").innerHTML = '<p class="muted">运行仿真后，这里显示活跃变量、出生与消亡。</p>';
    $("dynamic-events").innerHTML = "";
    $("dynamic-stats").innerHTML = "";
    $("dynamic-sparkline").innerHTML = "";
  }

  /* ---------------- 播放控制 ---------------- */

  function stopPlayback() {
    if (state.timer) {
      clearInterval(state.timer);
      state.timer = null;
    }
    state.playing = false;
  }

  function stepForward() {
    if (state.cursor >= state.steps.length - 1) {
      stopPlayback();
      $("run-state").textContent = "仿真完成";
      $("footer-status").textContent = "SIMULATION COMPLETE";
      return;
    }
    state.cursor += 1;
    applyStep(state.steps[state.cursor]);
  }

  function play() {
    stopPlayback();
    state.playing = true;
    state.timer = setInterval(stepForward, 850);
  }

  async function loadSimulation(autoPlay = true) {
    stopPlayback();
    $("btn-run").disabled = true;
    $("btn-step").disabled = true;
    $("footer-status").textContent = "RUNNING SIMULATION…";
    $("run-state").textContent = "引擎运行中";
    try {
      const data = await api("/api/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      state.steps = data.steps || [];
      state.cursor = -1;
      state.lastCodes = {};
      $("log-console").innerHTML = "";
      $("summary-block").innerHTML = "";
      if (autoPlay) play();
      else stepForward();
    } catch (err) {
      $("footer-status").textContent = "SIMULATION FAILED";
      $("run-state").textContent = "运行失败";
      $("log-console").innerHTML = `<div class="log-line bad"><span class="log-text">仿真失败：${escapeHtml(err.message)}</span></div>`;
    } finally {
      $("btn-run").disabled = false;
      $("btn-step").disabled = false;
    }
  }

  /* ---------------- 交互工具 ---------------- */

  function scheduleScore() {
    clearTimeout(state.scoreTimer);
    state.scoreTimer = setTimeout(runScore, 120);
  }

  async function runScore() {
    try {
      const payload = {
        R: Number($("slider-R").value),
        O: Number($("slider-O").value),
        M: Number($("slider-M").value),
        C: Number($("slider-C").value),
        N: Number($("slider-N").value),
        background: Number($("slider-BG").value),
        predicted: Number($("slider-PR").value),
        observed: Number($("slider-OB").value),
        scale: 1.0,
        pressure: Number($("pressure").value),
      };
      const result = await api("/api/score", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      $("score-value").textContent = result.quality.toFixed(3);
      $("score-anomaly").textContent = result.anomaly_evidence.toFixed(2);
      const pill = $("score-state");
      pill.textContent = result.label;
      const pillClass = result.is_anomaly ? "bad" : result.label === "有效变量" ? "good" : "warn";
      pill.className = "pill " + pillClass;
      $("score-threshold").textContent =
        `质量阈值 θ(P) = ${result.threshold.toFixed(2)} · 异常阈值 c = ${result.anomaly_threshold.toFixed(2)}`;
    } catch (err) {
      $("score-value").textContent = "ERR";
    }
  }

  async function runCausal() {
    const box = $("causal-result");
    try {
      const result = await api("/api/causal", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          relation: $("causal-relation").value,
          n_start: Number($("causal-n").value),
          n_end: Number($("causal-m").value),
        }),
      });
      const total = result.n_start + result.n_end;
      const startWidth = Math.max(8, (result.n_start / total) * 100);
      const endWidth = Math.max(8, (result.n_end / total) * 100);
      box.innerHTML = `
        <div class="verdict">
          <strong>${result.has_hole ? "存在因果空洞" : "逻辑闭环，无空洞"}</strong>
          <span class="pill ${result.has_hole ? "bad" : "good"}">${escapeHtml(result.kind)}</span>
          <span class="pill">损失 ${result.loss_bits} bit</span>
        </div>
        <div>${escapeHtml(result.mechanism)}</div>
        <div class="capacity-bar">
          <span>起点 n=${result.n_start}</span>
          <div class="cap-start" style="width:${startWidth}%"></div>
          <div class="cap-end" style="width:${endWidth}%"></div>
          <span>终点 m=${result.n_end}</span>
        </div>
        <div style="margin-top:6px;color:#8397b8">${escapeHtml(result.asymmetry.principle)}</div>
      `;
    } catch (err) {
      box.innerHTML = `<div class="pill bad">分析失败：${escapeHtml(err.message)}</div>`;
    }
  }

  async function runBoundary() {
    const box = $("boundary-result");
    try {
      const result = await api("/api/boundary", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          extractable: $("bd-extract").checked,
          polynomial: $("bd-poly").checked,
        }),
      });
      const cls = result.state.startsWith("ΩA") ? "bad" : result.state.startsWith("ΩB") ? "warn" : "good";
      box.innerHTML = `
        <div class="verdict">
          <strong>${escapeHtml(result.state)}</strong>
          <span class="pill ${cls}">${escapeHtml(result.action)}</span>
        </div>
        <div>${escapeHtml(result.p_vs_np)}</div>
        ${result.traversal ? `<div class="mono" style="margin-top:5px;color:#8397b8">${escapeHtml(result.traversal.complexity)}</div>` : ""}
      `;
    } catch (err) {
      box.innerHTML = `<div class="pill bad">判定失败：${escapeHtml(err.message)}</div>`;
    }
  }

  function bindEvents() {
    $("btn-run").addEventListener("click", () => loadSimulation(true));
    $("btn-step").addEventListener("click", async () => {
      if (!state.steps.length) {
        await loadSimulation(false);
      } else {
        stopPlayback();
        stepForward();
      }
    });
    $("btn-reset").addEventListener("click", resetVisuals);
    $("btn-causal").addEventListener("click", runCausal);
    $("btn-boundary").addEventListener("click", runBoundary);
    $("btn-calibrate").addEventListener("click", runCalibration);
    $("causal-relation").addEventListener("change", runCausal);
  }

  async function init() {
    try {
      state.meta = await api("/api/meta");
      renderSkeletons();
      bindEvents();
      resetVisuals();
      renderHpf({
        vector: { s: 1, f: 1, d: 1, c: 1, g: 1, e: 1 },
        health: Math.sqrt(6),
        delta: 0,
        calibration: { r: 0.5, k: 0.5 },
        modules: [],
      });
      runScore();
      runCausal();
      loadDataset();
      setTimeout(() => loadSimulation(true), 450);
    } catch (err) {
      $("footer-status").textContent = "INIT FAILED";
      $("log-console").innerHTML = `<div class="log-line bad"><span class="log-text">初始化失败：${escapeHtml(err.message)}</span></div>`;
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
