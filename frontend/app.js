/* AutoAnalytics Laboratory Frontend Controller */

const state = {
  mode: "lab",
  workspaces: [],
  workspaceId: null,
  workspace: null,
  versions: [],
  activeStageId: "dataset_upload",
  stagePayload: null,
  charts: [],
  selectedBenchRunId: null,
};

const $ = (id) => document.getElementById(id);

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const text = await res.text();
  let data = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { raw: text };
  }
  if (!res.ok) {
    throw new Error(data.detail || data.error || `HTTP ${res.status}`);
  }
  return data;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function destroyCharts() {
  for (const c of state.charts) {
    try { c.destroy(); } catch {}
  }
  state.charts = [];
  const grid = $("stageChartsGrid");
  grid.innerHTML = "";
  grid.classList.add("hidden");
}

function addChartCanvas(title, chartConfig) {
  const grid = $("stageChartsGrid");
  grid.classList.remove("hidden");
  const box = document.createElement("div");
  box.className = "chart-box";
  box.innerHTML = `<div class="muted mono" style="margin-bottom:4px;">${escapeHtml(title)}</div><canvas></canvas>`;
  grid.appendChild(box);
  const ctx = box.querySelector("canvas").getContext("2d");
  const chart = new Chart(ctx, chartConfig);
  state.charts.push(chart);
}

// ── Mode Switching ───────────────────────────────────────────────

function setMode(mode) {
  state.mode = mode;
  $("modeLabBtn").classList.toggle("active", mode === "lab");
  $("modeBenchBtn").classList.toggle("active", mode === "benchmark");
  $("labView").classList.toggle("hidden", mode !== "lab");
  $("benchmarkView").classList.toggle("hidden", mode !== "benchmark");
  $("workspaceControls").classList.toggle("hidden", mode !== "lab");
  $("versionControlGroup").classList.toggle("hidden", mode !== "lab");
  if (mode === "benchmark") {
    loadBenchmarkRuns();
  }
}

// ── Workspaces & Privacy ─────────────────────────────────────────

async function initWorkspaces() {
  const res = await api("/api/workspaces");
  state.workspaces = res.workspaces || [];
  if (state.workspaces.length === 0) {
    const created = await api("/api/workspaces", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: "Experiment Lab 01", privacy_mode: "STRICT" }),
    });
    state.workspaces = [created];
  }
  state.workspaceId = state.workspaces[0].id;
  renderWorkspaceSelect();
  await refreshWorkspace();
}

function renderWorkspaceSelect() {
  const sel = $("workspaceSelect");
  sel.innerHTML = state.workspaces
    .map((w) => `<option value="${escapeHtml(w.id)}">${escapeHtml(w.name)} (${escapeHtml(w.task_type)})</option>`)
    .join("");
  if (state.workspaceId) sel.value = state.workspaceId;
}

async function refreshWorkspace() {
  if (!state.workspaceId) return;
  const detail = await api(`/api/workspaces/${state.workspaceId}`);
  state.workspace = detail.workspace;
  state.versions = detail.versions || [];

  renderTopControls();
  renderWorkflowNav();
  await loadAssistantHistory();

  // Keep activeStageId valid in adaptive workflow
  const wf = state.workspace.workflow || [];
  if (!wf.some((s) => s.stage_id === state.activeStageId) && wf.length > 0) {
    state.activeStageId = wf[0].stage_id;
  }
  await inspectActiveStage();
}

function renderTopControls() {
  const ws = state.workspace;
  if (!ws) return;
  document.querySelectorAll(".priv-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.privacy === ws.privacy_mode);
  });
  $("chatPrivacyTag").textContent = ws.privacy_mode;
  $("assistantCtxMeta").textContent = `Stage: ${state.activeStageId} · Privacy: ${ws.privacy_mode}`;

  const vsel = $("versionSelect");
  if (state.versions.length === 0) {
    vsel.innerHTML = `<option value="">No dataset</option>`;
  } else {
    vsel.innerHTML = state.versions
      .map(
        (v) =>
          `<option value="${escapeHtml(v.id)}">${escapeHtml(v.version_tag)} (${v.row_count}x${v.col_count})</option>`
      )
      .join("");
    if (ws.active_version_id) vsel.value = ws.active_version_id;
  }
}

// ── Left Panel: Workflow Navigator ───────────────────────────────

function renderWorkflowNav() {
  const ws = state.workspace;
  const wf = ws.workflow || [];
  $("workflowTaskMeta").textContent =
    `Task: ${ws.task_type}` + (ws.target_column ? ` · Target: ${ws.target_column}` : "");
  $("stageCountPill").textContent = `${wf.length} stages`;

  const hitl = ws.pending_hitl;
  const hitlBox = $("hitlBanner");
  if (hitl && hitl.status === "pending") {
    hitlBox.classList.remove("hidden");
    $("hitlBannerTitle").textContent = hitl.title || "Human Confirmation Required";
    $("hitlBannerDesc").textContent = hitl.prompt || "";
  } else {
    hitlBox.classList.add("hidden");
  }

  const container = $("workflowList");
  container.innerHTML = wf
    .map((s) => {
      const activeCls = s.stage_id === state.activeStageId ? "active" : "";
      const staleBadge = s.stale ? `<span class="pill pill-warn">STALE</span>` : "";
      const deps = (s.depends_on || []).length ? `deps: ${s.depends_on.join(", ")}` : "root";
      return `
        <div class="wf-item ${activeCls}" data-stage="${escapeHtml(s.stage_id)}">
          <div class="wf-top">
            <span class="wf-title">${s.order}. ${escapeHtml(s.title)}</span>
            <span class="status-badge st-${escapeHtml(s.status)}">${escapeHtml(s.status)}</span>
          </div>
          <div class="wf-meta mono">
            <span>${escapeHtml(s.summary || deps)}</span>
            <span>${s.duration_ms ? Math.round(s.duration_ms) + "ms" : ""} ${staleBadge}</span>
          </div>
        </div>
      `;
    })
    .join("");

  container.querySelectorAll(".wf-item").forEach((el) => {
    el.addEventListener("click", async () => {
      state.activeStageId = el.dataset.stage;
      renderWorkflowNav();
      renderTopControls();
      await inspectActiveStage();
    });
  });
}

// ── Center Panel: 10-Section Stage Workspace ─────────────────────

async function inspectActiveStage() {
  if (!state.workspaceId || !state.activeStageId) return;
  const payload = await api(`/api/workspaces/${state.workspaceId}/stages/${state.activeStageId}/inspect`);
  state.stagePayload = payload;
  renderStageWorkspace(payload);
}

function renderStageWorkspace(p) {
  destroyCharts();
  const wfItem = (state.workspace.workflow || []).find((s) => s.stage_id === p.stage_id);
  const orderStr = wfItem ? `STAGE ${String(wfItem.order).padStart(2, "0")}` : "STAGE";
  $("stageEyebrow").textContent = `${orderStr} · ${(p.status || "pending").toUpperCase()}`;
  $("stageHeading").textContent = p.title || p.stage_id;

  $("stageDurationPill").textContent = `${Math.round(p.duration_ms || 0)} ms`;
  $("stageDurationPill").classList.toggle("hidden", !p.duration_ms);
  $("stageStalePill").classList.toggle("hidden", !p.stale);

  const staleBanner = $("stageStaleBanner");
  if (p.stale) {
    staleBanner.classList.remove("hidden");
    staleBanner.textContent = `Upstream Dependency Changed: ${p.stale_reason || "Rerun this stage to refresh outputs."}`;
  } else {
    staleBanner.classList.add("hidden");
  }

  $("uploadPanel").classList.toggle("hidden", p.stage_id !== "dataset_upload");
  const canCompare = ["preprocessing", "eda", "feature_engineering"].includes(p.stage_id);
  $("stageCompareBtn").classList.toggle("hidden", !canCompare);
  $("execAsyncBtn").classList.toggle("hidden", p.stage_id !== "model_training");

  $("secWhat").textContent = p.what || "—";
  $("secWhy").textContent = p.why || "—";
  $("secExpected").textContent = p.expected_output || "—";
  $("secInterpretation").textContent = p.interpretation || "Run this stage to generate an evidence-grounded interpretation.";

  // Section C: Options
  const opts = p.options || [];
  $("secOptions").innerHTML = opts.length
    ? opts
        .map(
          (o) => `
      <div class="option-item">
        <div class="option-head">
          <span>${escapeHtml(o.name || o.id)}</span>
          <span class="mono muted">${escapeHtml(o.compute_cost || "")}</span>
        </div>
        <div class="muted" style="margin-top:3px;">${escapeHtml(o.description || "")}</div>
        <div class="option-tags">Interpretability: ${escapeHtml(o.interpretability || "—")} · Pros: ${(o.pros || []).join(", ")}</div>
      </div>`
        )
        .join("")
    : `<div class="muted">No discrete sub-options exposed for this stage.</div>`;

  // Section D: Recommended
  const rec = p.recommended || {};
  $("secRecommended").innerHTML = Object.keys(rec).length
    ? `<pre class="report-pre" style="max-height:140px;margin:0;">${escapeHtml(JSON.stringify(rec, null, 2))}</pre>`
    : `<span class="muted">Review configuration parameters in Section E.</span>`;

  // Section E: Dynamic Config Form
  renderConfigForm(p.config_schema || {}, p.current_config || {});

  // Section H: Actual Results + Visualizations
  renderActualResults(p);

  // Section I: Comparison
  renderComparison(p.comparison || {});
}

function renderConfigForm(schema, current) {
  const form = $("secConfigForm");
  const keys = Object.keys(schema);
  if (keys.length === 0) {
    form.innerHTML = `<div class="muted field-full">No tunable parameters required for this stage.</div>`;
    return;
  }

  form.innerHTML = keys
    .map((k) => {
      const def = schema[k] || {};
      const val = current[k] !== undefined ? current[k] : def.default;
      if (def.type === "boolean") {
        return `
          <label class="field checkbox-row">
            <input type="checkbox" name="${escapeHtml(k)}" ${val ? "checked" : ""} />
            <span>${escapeHtml(k)}</span>
          </label>`;
      }
      if (def.type === "array" && Array.isArray(def.enum)) {
        const selectedSet = new Set(Array.isArray(val) ? val : def.default || []);
        return `
          <div class="field field-full">
            <span>${escapeHtml(k)} (select candidates)</span>
            <div style="display:flex;flex-wrap:wrap;gap:8px;">
              ${def.enum
                .map(
                  (opt) => `
                <label class="checkbox-row mono" style="font-size:11px;">
                  <input type="checkbox" data-array="${escapeHtml(k)}" value="${escapeHtml(opt)}" ${selectedSet.has(opt) ? "checked" : ""} />
                  <span>${escapeHtml(opt)}</span>
                </label>`
                )
                .join("")}
            </div>
          </div>`;
      }
      if (Array.isArray(def.enum)) {
        return `
          <label class="field">
            <span>${escapeHtml(k)}</span>
            <select name="${escapeHtml(k)}" class="ctrl-select mono">
              ${def.enum
                .map(
                  (opt) =>
                    `<option value="${escapeHtml(opt)}" ${String(opt) === String(val ?? "") ? "selected" : ""}>${escapeHtml(opt || "(none)")}</option>`
                )
                .join("")}
            </select>
          </label>`;
      }
      const inputType = def.type === "integer" || def.type === "number" ? "number" : "text";
      const step = def.type === "number" ? "0.05" : "1";
      return `
        <label class="field">
          <span>${escapeHtml(k)}</span>
          <input type="${inputType}" step="${step}" name="${escapeHtml(k)}" value="${escapeHtml(val ?? "")}" class="ctrl-input mono" />
        </label>`;
    })
    .join("");
}

function readConfigForm() {
  const schema = (state.stagePayload && state.stagePayload.config_schema) || {};
  const form = $("secConfigForm");
  const cfg = {};
  for (const [k, def] of Object.entries(schema)) {
    if (def.type === "array") {
      const checks = [...form.querySelectorAll(`input[data-array="${k}"]:checked`)];
      cfg[k] = checks.map((c) => c.value);
      continue;
    }
    const el = form.elements.namedItem(k);
    if (!el) continue;
    if (def.type === "boolean") cfg[k] = Boolean(el.checked);
    else if (def.type === "integer") cfg[k] = parseInt(el.value, 10);
    else if (def.type === "number") cfg[k] = parseFloat(el.value);
    else cfg[k] = el.value;
  }
  return cfg;
}

function renderActualResults(p) {
  const ar = p.actual_results;
  const container = $("secActualResults");
  const dlLink = $("downloadReportLink");
  dlLink.classList.add("hidden");

  if (!ar || Object.keys(ar).length === 0) {
    container.innerHTML = `<div class="empty-note">Stage not executed yet. Configure parameters in Section E and click Execute Stage.</div>`;
    return;
  }

  // Final report specialized view
  if (p.stage_id === "final_report" && ar.markdown) {
    dlLink.classList.remove("hidden");
    dlLink.href = URL.createObjectURL(new Blob([ar.markdown], { type: "text/markdown" }));
    const gr = ar.evidence_grounding || {};
    container.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-box"><div class="kpi-label">Evidence Grounded</div><div class="kpi-val">${gr.grounded ? "YES" : "REVIEW"}</div></div>
        <div class="kpi-box"><div class="kpi-label">Numbers Checked</div><div class="kpi-val">${gr.checked ?? 0}</div></div>
        <div class="kpi-box"><div class="kpi-label">Grounding Rate</div><div class="kpi-val">${((gr.grounding_rate ?? 1) * 100).toFixed(1)}%</div></div>
      </div>
      <pre class="report-pre">${escapeHtml(ar.markdown)}</pre>`;
    return;
  }

  // Evaluation leaderboard view + bar chart
  if (p.stage_id === "evaluation" && Array.isArray(ar.leaderboard)) {
    const metric = ar.primary_metric || "score";
    container.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-box"><div class="kpi-label">Best Candidate</div><div class="kpi-val" style="font-size:13px;">${escapeHtml(ar.best_algorithm || "—")}</div></div>
        <div class="kpi-box"><div class="kpi-label">Primary Metric</div><div class="kpi-val">${escapeHtml(metric)}</div></div>
        <div class="kpi-box"><div class="kpi-label">Experiments</div><div class="kpi-val">${ar.leaderboard.length}</div></div>
      </div>
      ${renderSimpleTable(
        ar.leaderboard.map((r) => ({
          algorithm: r.algorithm,
          val_score: r.val_primary,
          train_score: r.train_primary,
          gen_gap: r.generalization_gap,
          overfit_risk: r.overfitting_risk,
          cv_mean: r.cv_mean ?? "—",
          duration_ms: r.duration_ms,
        }))
      )}`;
    addChartCanvas(`Validation vs Train (${metric})`, {
      type: "bar",
      data: {
        labels: ar.leaderboard.map((r) => r.algorithm),
        datasets: [
          { label: `Validation ${metric}`, data: ar.leaderboard.map((r) => r.val_primary), backgroundColor: "#3b82f6" },
          { label: `Train ${metric}`, data: ar.leaderboard.map((r) => r.train_primary), backgroundColor: "#64748b" },
        ],
      },
      options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { labels: { color: "#e6ebf2" } } }, scales: { x: { ticks: { color: "#93a0b4" } }, y: { ticks: { color: "#93a0b4" } } } },
    });
    return;
  }

  // EDA specialized view + real Chart.js histogram & bivariate scatter
  if (p.stage_id === "eda" && ar.univariate) {
    const uni = ar.univariate;
    container.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-box"><div class="kpi-label">Primary Feature</div><div class="kpi-val" style="font-size:13px;">${escapeHtml(ar.primary_column || "—")}</div></div>
        <div class="kpi-box"><div class="kpi-label">Corr Method</div><div class="kpi-val">${escapeHtml(ar.corr_method || "pearson")}</div></div>
        <div class="kpi-box"><div class="kpi-label">Top Pair |r|</div><div class="kpi-val">${ar.top_correlation_pairs?.[0]?.r ?? "—"}</div></div>
      </div>
      ${ar.groupby_table?.length ? `<div class="muted mono" style="margin-top:6px;">Group-By Summary (${escapeHtml(ar.group_by)}):</div>${renderSimpleTable(ar.groupby_table)}` : ""}`;

    if (uni.labels?.length) {
      addChartCanvas(`Distribution: ${uni.column}`, {
        type: "bar",
        data: {
          labels: uni.labels,
          datasets: [{ label: "Count", data: uni.counts, backgroundColor: "#3b82f6" }],
        },
        options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { ticks: { color: "#93a0b4" } }, y: { ticks: { color: "#93a0b4" } } } },
      });
    }
    if (ar.bivariate?.points?.length) {
      addChartCanvas(`${ar.bivariate.x_col} vs ${ar.bivariate.y_col} (r=${ar.bivariate.correlation})`, {
        type: "scatter",
        data: {
          datasets: [{ label: "Observations", data: ar.bivariate.points, backgroundColor: "#10b981" }],
        },
        options: { responsive: true, maintainAspectRatio: false, scales: { x: { ticks: { color: "#93a0b4" } }, y: { ticks: { color: "#93a0b4" } } } },
      });
    }
    return;
  }

  // Explainability (SHAP) specialized view
  if (p.stage_id === "explainability" && ar.global_importance) {
    const topGlobal = ar.global_importance.slice(0, 10);
    const localContribs = ar.local_explanation?.top_contributions || [];
    container.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-box"><div class="kpi-label">Algorithm</div><div class="kpi-val" style="font-size:13px;">${escapeHtml(ar.algorithm)}</div></div>
        <div class="kpi-box"><div class="kpi-label">Explainer</div><div class="kpi-val" style="font-size:12px;">${escapeHtml(ar.method)}</div></div>
        <div class="kpi-box"><div class="kpi-label">Local Row #</div><div class="kpi-val">${ar.local_explanation?.dataset_row_index ?? "—"}</div></div>
      </div>
      <div class="muted" style="margin-bottom:6px;">${escapeHtml(ar.disclaimer || "")}</div>
      ${localContribs.length ? `<div class="muted mono">Local Prediction Attribution (actual=${ar.local_explanation.actual}, pred=${ar.local_explanation.predicted}):</div>${renderSimpleTable(localContribs)}` : ""}`;
    if (topGlobal.length) {
      addChartCanvas("Global SHAP Feature Attribution", {
        type: "bar",
        data: {
          labels: topGlobal.map((g) => g.feature),
          datasets: [{ label: "Mean |SHAP|", data: topGlobal.map((g) => g.mean_abs_shap ?? g.importance), backgroundColor: "#f59e0b" }],
        },
        options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { ticks: { color: "#93a0b4" } }, y: { ticks: { color: "#93a0b4" } } } },
      });
    }
    return;
  }

  // Default structured JSON + compact table fallback for profiling / prep / feature / understanding / training
  container.innerHTML = `<pre class="report-pre">${escapeHtml(JSON.stringify(ar, null, 2))}</pre>`;
}

function renderComparison(comp) {
  const el = $("secComparison");
  if (!comp || Object.keys(comp).length === 0) {
    el.innerHTML = `<div class="empty-note">Use "Compare Alternatives" or train multiple algorithms to populate side-by-side comparisons.</div>`;
    return;
  }
  if (Array.isArray(comp.rows) && comp.rows.length) {
    el.innerHTML = renderSimpleTable(comp.rows);
    return;
  }
  el.innerHTML = `<pre class="report-pre">${escapeHtml(JSON.stringify(comp, null, 2))}</pre>`;
}

function renderSimpleTable(rows) {
  if (!rows || rows.length === 0) return `<div class="muted">No rows.</div>`;
  const cols = Object.keys(rows[0]);
  return `
    <div class="table-wrap">
      <table class="data-table">
        <thead><tr>${cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr></thead>
        <tbody>
          ${rows
            .map(
              (r) =>
                `<tr>${cols
                  .map((c) => {
                    const v = typeof r[c] === "object" && r[c] !== null ? JSON.stringify(r[c]) : r[c];
                    return `<td class="mono">${escapeHtml(v)}</td>`;
                  })
                  .join("")}</tr>`
            )
            .join("")}
        </tbody>
      </table>
    </div>`;
}

// ── Stage Actions ────────────────────────────────────────────────

async function executeActiveStage() {
  const cfg = readConfigForm();
  $("stageRunBtn").disabled = true;
  $("execRunBtn").disabled = true;
  try {
    await api(`/api/workspaces/${state.workspaceId}/stages/${state.activeStageId}/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ config: cfg }),
    });
    await refreshWorkspace();
  } catch (err) {
    alert(`Stage execution error: ${err.message}`);
  } finally {
    $("stageRunBtn").disabled = false;
    $("execRunBtn").disabled = false;
  }
}

async function runAsyncExperiments() {
  const cfg = readConfigForm();
  const algos = cfg.algorithms && cfg.algorithms.length ? cfg.algorithms : ["Ridge", "RandomForestRegressor"];
  const statusEl = $("asyncJobStatus");
  statusEl.classList.remove("hidden");
  statusEl.textContent = "Submitting background experiment job...";
  try {
    const res = await api(`/api/workspaces/${state.workspaceId}/experiments/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        algorithms: algos,
        random_seed: cfg.random_seed || 42,
        test_size: cfg.test_size || 0.2,
        cv_folds: cfg.cv_folds || 5,
        run_async: true,
      }),
    });
    const jobId = res.job.id;
    const poll = setInterval(async () => {
      const job = await api(`/api/workspaces/${state.workspaceId}/jobs/${jobId}`);
      statusEl.textContent = `Job ${job.id}: ${job.status} (${Math.round((job.progress || 0) * 100)}%)`;
      if (job.status === "completed" || job.status === "failed") {
        clearInterval(poll);
        if (job.status === "completed") await refreshWorkspace();
      }
    }, 800);
  } catch (err) {
    statusEl.textContent = `Job error: ${err.message}`;
  }
}

// ── Right Panel: Context-Aware Assistant ─────────────────────────

async function loadAssistantHistory() {
  if (!state.workspaceId) return;
  const res = await api(`/api/workspaces/${state.workspaceId}/assistant/history`);
  renderChatMessages(res.messages || []);
}

function renderChatMessages(msgs) {
  const box = $("chatMessages");
  if (msgs.length === 0) {
    box.innerHTML = `
      <div class="msg msg-assistant">
        <div class="msg-meta">ASSISTANT · READY</div>
        <div class="msg-text">Workspace ready. Ask about active stage outputs, feature trade-offs, SHAP attributions, or ask me to run/compare a stage.</div>
      </div>`;
    return;
  }
  box.innerHTML = msgs
    .map((m, idx) => {
      const cls = m.role === "user" ? "msg msg-user" : "msg msg-assistant";
      const act = m.metadata && m.metadata.proposed_action;
      const actionCard =
        act && !m.metadata.action_executed
          ? `<div class="action-card">
               <span class="mono" style="font-size:11px;">${escapeHtml(act.label)}</span>
               <button class="btn btn-primary btn-sm exec-proposed-btn" data-idx="${idx}">Run Action</button>
             </div>`
          : "";
      return `
        <div class="${cls}">
          <div class="msg-meta">${escapeHtml(m.role.toUpperCase())}${m.stage_context ? " · " + escapeHtml(m.stage_context) : ""}</div>
          <div class="msg-text">${escapeHtml(m.content)}</div>
          ${actionCard}
        </div>`;
    })
    .join("");

  box.querySelectorAll(".exec-proposed-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const m = msgs[parseInt(btn.dataset.idx, 10)];
      btn.disabled = true;
      try {
        await api(`/api/workspaces/${state.workspaceId}/assistant/execute-action`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ proposed_action: m.metadata.proposed_action }),
        });
        await refreshWorkspace();
      } catch (err) {
        alert(err.message);
      }
    });
  });
  box.scrollTop = box.scrollHeight;
}

// ── Benchmark Mode ───────────────────────────────────────────────

async function loadBenchmarkRuns() {
  const res = await api("/api/benchmark/runs");
  const runs = res.runs || [];
  const tableEl = $("benchmarkRunsTable");
  if (runs.length === 0) {
    tableEl.innerHTML = `<div class="muted">No benchmark runs recorded yet. Sync DAEval and run a controlled trial above.</div>`;
    return;
  }
  tableEl.innerHTML = renderSimpleTable(
    runs.map((r) => ({
      select: r.id,
      run_name: r.run_name,
      baseline: r.baseline_name,
      privacy: r.privacy_mode,
      questions: r.total_questions,
      ABQ: r.metrics?.official_daeval?.ABQ ?? "—",
      PASQ: r.metrics?.official_daeval?.PASQ ?? "—",
      UASQ: r.metrics?.official_daeval?.UASQ ?? "—",
      Exec_Rate: r.metrics?.system_metrics?.execution_success_rate ?? "—",
      Avg_Latency_s: r.metrics?.system_metrics?.avg_latency_sec ?? "—",
    }))
  );
  // Make rows clickable to inspect run detail
  tableEl.querySelectorAll("tbody tr").forEach((tr, i) => {
    tr.style.cursor = "pointer";
    tr.addEventListener("click", () => loadBenchmarkDetail(runs[i].id));
  });
  await loadBenchmarkDetail(state.selectedBenchRunId || runs[0].id);
}

async function loadBenchmarkDetail(runId) {
  state.selectedBenchRunId = runId;
  const run = await api(`/api/benchmark/runs/${runId}`);
  const off = run.metrics?.official_daeval || {};
  const sys = run.metrics?.system_metrics || {};

  $("officialMetricsGrid").innerHTML = `
    <div class="kpi-box"><div class="kpi-label">ABQ</div><div class="kpi-val">${((off.ABQ || 0) * 100).toFixed(2)}%</div></div>
    <div class="kpi-box"><div class="kpi-label">PASQ</div><div class="kpi-val">${((off.PASQ || 0) * 100).toFixed(2)}%</div></div>
    <div class="kpi-box"><div class="kpi-label">UASQ</div><div class="kpi-val">${((off.UASQ || 0) * 100).toFixed(2)}%</div></div>
    <div class="kpi-box"><div class="kpi-label">&ge;2 Concepts ABQ</div><div class="kpi-val">${((off.ge_2_concepts_abq || 0) * 100).toFixed(2)}%</div></div>`;

  $("systemMetricsGrid").innerHTML = `
    <div class="kpi-box"><div class="kpi-label">Execution Success</div><div class="kpi-val">${((sys.execution_success_rate || 0) * 100).toFixed(1)}%</div></div>
    <div class="kpi-box"><div class="kpi-label">Evidence Grounded</div><div class="kpi-val">${((sys.evidence_grounding_rate || 0) * 100).toFixed(1)}%</div></div>
    <div class="kpi-box"><div class="kpi-label">Avg Latency</div><div class="kpi-val">${sys.avg_latency_sec ?? 0}s</div></div>
    <div class="kpi-box"><div class="kpi-label">Total Tokens</div><div class="kpi-val">${sys.total_tokens ?? 0}</div></div>`;

  const csvLink = $("exportBenchCsvLink");
  csvLink.classList.remove("hidden");
  csvLink.href = `/api/benchmark/runs/${runId}/export?fmt=csv`;

  const rows = (run.results || []).map((r) => ({
    id: r.id,
    file: r.file_name,
    level: r.level,
    abq: r.is_exact_abq,
    failure: r.failure_category || "ok",
    latency_s: r.latency_sec,
    extracted: JSON.stringify(r.extracted),
    expected: JSON.stringify(r.expected_answers),
  }));
  $("benchmarkDetailLog").innerHTML = renderSimpleTable(rows);
}

// ── Event Binding ────────────────────────────────────────────────

window.addEventListener("DOMContentLoaded", async () => {
  $("modeLabBtn").addEventListener("click", () => setMode("lab"));
  $("modeBenchBtn").addEventListener("click", () => setMode("benchmark"));

  $("newWorkspaceBtn").addEventListener("click", async () => {
    const name = prompt("Workspace name:", `Experiment ${state.workspaces.length + 1}`);
    if (!name) return;
    const created = await api("/api/workspaces", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, privacy_mode: "STRICT" }),
    });
    state.workspaces.unshift(created);
    state.workspaceId = created.id;
    renderWorkspaceSelect();
    await refreshWorkspace();
  });

  $("workspaceSelect").addEventListener("change", async (e) => {
    state.workspaceId = e.target.value;
    await refreshWorkspace();
  });

  $("versionSelect").addEventListener("change", async (e) => {
    if (!e.target.value) return;
    await api(`/api/workspaces/${state.workspaceId}/datasets/versions/${e.target.value}/activate`, { method: "POST" });
    await refreshWorkspace();
  });

  document.querySelectorAll(".priv-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!state.workspaceId) return;
      await api(`/api/workspaces/${state.workspaceId}/privacy`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: btn.dataset.privacy }),
      });
      await refreshWorkspace();
    });
  });

  $("uploadFileBtn").addEventListener("click", async () => {
    const file = $("datasetFileInput").files[0];
    if (!file) return alert("Select a CSV, Excel, or JSON file first.");
    const fd = new FormData();
    fd.append("file", file);
    await api(`/api/workspaces/${state.workspaceId}/datasets/upload`, { method: "POST", body: fd });
    await refreshWorkspace();
  });

  $("loadSampleBtn").addEventListener("click", async () => {
    await api(`/api/workspaces/${state.workspaceId}/datasets/upload?sample=sample_ecommerce.csv`, { method: "POST" });
    await refreshWorkspace();
  });

  $("hitlApproveBtn").addEventListener("click", async () => {
    const hitl = state.workspace?.pending_hitl;
    if (!hitl) return;
    await api(`/api/workspaces/${state.workspaceId}/hitl/approve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        stage_id: hitl.stage_id,
        approved: true,
        decision: hitl.proposed_decision,
      }),
    });
    await refreshWorkspace();
  });

  $("hitlRejectBtn").addEventListener("click", async () => {
    const hitl = state.workspace?.pending_hitl;
    if (!hitl) return;
    await api(`/api/workspaces/${state.workspaceId}/hitl/approve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ stage_id: hitl.stage_id, approved: false, user_notes: "Held for parameter changes." }),
    });
    await refreshWorkspace();
  });

  $("stageRefreshBtn").addEventListener("click", inspectActiveStage);
  $("stageRunBtn").addEventListener("click", executeActiveStage);
  $("execRunBtn").addEventListener("click", executeActiveStage);
  $("execAsyncBtn").addEventListener("click", runAsyncExperiments);

  $("stageCompareBtn").addEventListener("click", async () => {
    await api(`/api/workspaces/${state.workspaceId}/stages/${state.activeStageId}/compare`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ configs: [] }),
    });
    await inspectActiveStage();
  });

  $("chatForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const msg = $("chatInput").value.trim();
    if (!msg || !state.workspaceId) return;
    $("chatInput").value = "";
    $("chatSendBtn").disabled = true;
    try {
      await api(`/api/workspaces/${state.workspaceId}/assistant/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: msg, active_stage: state.activeStageId }),
      });
      await loadAssistantHistory();
    } catch (err) {
      alert(`Assistant error: ${err.message}`);
    } finally {
      $("chatSendBtn").disabled = false;
    }
  });

  $("syncDaevalBtn").addEventListener("click", async () => {
    $("benchStatusBanner").textContent = "Syncing InfiAgent-DABench metadata and CSV tables from GitHub...";
    try {
      const res = await api("/api/benchmark/daeval/sync", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ max_tables: 30, force: false }),
      });
      $("benchStatusBanner").textContent = `Synced ${res.total_questions} questions and ${res.tables_synced} tables.`;
    } catch (err) {
      $("benchStatusBanner").textContent = `Sync error: ${err.message}`;
    }
  });

  $("runBenchmarkBtn").addEventListener("click", async () => {
    $("runBenchmarkBtn").disabled = true;
    $("benchStatusBanner").textContent = "Executing benchmark trial...";
    try {
      const res = await api("/api/benchmark/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          baseline_name: $("benchBaseline").value,
          limit: parseInt($("benchLimit").value, 10) || 5,
          level: $("benchLevel").value || null,
          run_name: $("benchRunName").value.trim(),
          privacy_mode: state.workspace?.privacy_mode || "STRICT",
        }),
      });
      state.selectedBenchRunId = res.id;
      $("benchStatusBanner").textContent = `Completed run ${res.id} (${res.total_questions} questions).`;
      await loadBenchmarkRuns();
    } catch (err) {
      $("benchStatusBanner").textContent = `Run error: ${err.message}`;
    } finally {
      $("runBenchmarkBtn").disabled = false;
    }
  });

  await initWorkspaces();
});
