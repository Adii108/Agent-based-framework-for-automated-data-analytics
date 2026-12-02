/* AutoAnalytics Interactive Studio Controller */

const state = {
  workspaces: [],
  workspaceId: null,
  workspace: null,
  versions: [],
  activeStageId: "dataset_upload",
  activeSubtab: "configure",
  stagePayload: null,
  charts: [],
};

const $ = (id) => document.getElementById(id);

const STATUS_LABELS = {
  pending: "Ready",
  in_progress: "Running",
  completed: "Done",
  needs_attention: "Review",
  failed: "Issue",
};

const CHART_PALETTE = {
  primary: "#1d4e5f",
  secondary: "#9e4c2e",
  tertiary: "#256b49",
  amber: "#b86b11",
  tick: "#655e54",
  grid: "#ebe4d5",
  legend: "#222629",
};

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

function _prettyLabel(key) {
  return String(key || "")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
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
  box.innerHTML = `<div class="muted" style="font-weight:600;margin-bottom:4px;">${escapeHtml(title)}</div><canvas></canvas>`;
  grid.appendChild(box);
  const ctx = box.querySelector("canvas").getContext("2d");
  const chart = new Chart(ctx, chartConfig);
  state.charts.push(chart);
}

// ── Focus Sub-Tabs (No Heavy Scrolling) ──────────────────────────

function setSubtab(tab) {
  state.activeSubtab = tab;
  document.querySelectorAll(".subtab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.subtab === tab);
  });
  const showAll = tab === "all";
  $("groupGuide").classList.toggle("hidden", !(showAll || tab === "guide"));
  $("groupConfigure").classList.toggle("hidden", !(showAll || tab === "configure"));
  $("groupResults").classList.toggle("hidden", !(showAll || tab === "results"));
  const body = $("workspaceBody");
  if (body) body.scrollTop = 0;
}

function chooseDefaultSubtabForStage(p) {
  if (!p) return "configure";
  const hasResults = p.actual_results && Object.keys(p.actual_results).length > 0;
  if (p.status === "completed" && hasResults) return "results";
  return "configure";
}

// ── Workspaces & Privacy ─────────────────────────────────────────

async function initWorkspaces() {
  const res = await api("/api/workspaces");
  state.workspaces = res.workspaces || [];
  if (state.workspaces.length === 0) {
    const created = await api("/api/workspaces", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: "Analysis Workspace 1", privacy_mode: "STRICT" }),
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
    .map((w) => {
      const tag = w.task_type && w.task_type !== "unassigned" ? ` · ${_prettyLabel(w.task_type)}` : "";
      return `<option value="${escapeHtml(w.id)}">${escapeHtml(w.name)}${escapeHtml(tag)}</option>`;
    })
    .join("");
  if (state.workspaceId) sel.value = state.workspaceId;
}

async function refreshWorkspace(preferredSubtab = null) {
  if (!state.workspaceId) return;
  const detail = await api(`/api/workspaces/${state.workspaceId}`);
  state.workspace = detail.workspace;
  state.versions = detail.versions || [];

  const wf = state.workspace.workflow || [];
  if (!wf.some((s) => s.stage_id === state.activeStageId) && wf.length > 0) {
    state.activeStageId = wf[0].stage_id;
  }

  renderWorkspaceSelect();
  renderTopControls();
  renderWorkflowNav();
  await loadAssistantHistory();
  await inspectActiveStage(preferredSubtab);
}

function renderTopControls() {
  const ws = state.workspace;
  if (!ws) return;
  document.querySelectorAll(".priv-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.privacy === ws.privacy_mode);
  });
  const privNice = _prettyLabel(ws.privacy_mode.toLowerCase()) + " Privacy";
  $("chatPrivacyTag").textContent = privNice;

  const wfItem = (ws.workflow || []).find((s) => s.stage_id === state.activeStageId);
  const stageLabel = wfItem ? wfItem.title : _prettyLabel(state.activeStageId);
  $("assistantCtxMeta").textContent = `Step: ${stageLabel} · ${privNice}`;

  const vsel = $("versionSelect");
  if (state.versions.length === 0) {
    vsel.innerHTML = `<option value="">No dataset yet</option>`;
  } else {
    vsel.innerHTML = state.versions
      .map(
        (v) =>
          `<option value="${escapeHtml(v.id)}">${escapeHtml(v.original_filename || v.version_tag)} [${escapeHtml(v.version_tag)}] (${v.row_count}×${v.col_count})</option>`
      )
      .join("");
    if (ws.active_version_id) vsel.value = ws.active_version_id;
  }
}

// ── Left Panel: Analysis Roadmap ─────────────────────────────────

function renderWorkflowNav() {
  const ws = state.workspace;
  const wf = ws.workflow || [];
  const taskNice = ws.task_type && ws.task_type !== "unassigned" ? _prettyLabel(ws.task_type) : "Goal not set yet";
  $("workflowTaskMeta").textContent =
    taskNice + (ws.target_column ? ` · Target: ${ws.target_column}` : "");
  $("stageCountPill").textContent = `${wf.length} steps`;

  const hitl = ws.pending_hitl;
  const hitlBox = $("hitlBanner");
  if (hitl && hitl.status === "pending") {
    hitlBox.classList.remove("hidden");
    $("hitlBannerTitle").textContent = hitl.title || "Decision Needed";
    $("hitlBannerDesc").textContent = hitl.prompt || "";
  } else {
    hitlBox.classList.add("hidden");
  }

  const container = $("workflowList");
  container.innerHTML = wf
    .map((s) => {
      const activeCls = s.stage_id === state.activeStageId ? "active" : "";
      const staleBadge = s.stale ? `<span class="pill pill-warn">Refresh</span>` : "";
      const badgeLabel = STATUS_LABELS[s.status] || s.status;
      return `
        <div class="wf-item ${activeCls}" data-stage="${escapeHtml(s.stage_id)}">
          <div class="wf-top">
            <span class="wf-title">${s.order}. ${escapeHtml(s.title)}</span>
            <span class="status-badge st-${escapeHtml(s.status)}">${escapeHtml(badgeLabel)}</span>
          </div>
          <div class="wf-meta tabular">
            <span>${escapeHtml(s.summary || "Click to open step")}</span>
            <span>${s.duration_ms ? Math.round(s.duration_ms) + "ms" : ""} ${staleBadge}</span>
          </div>
        </div>
      `;
    })
    .join("");

  container.querySelectorAll(".wf-item").forEach((el) => {
    el.addEventListener("click", async () => {
      await navigateToStage(el.dataset.stage);
    });
  });
}

// ── Center Panel Navigation & Workspace ──────────────────────────

async function navigateToStage(stageId, presetConfig = null, preferredSubtab = null) {
  state.activeStageId = stageId;
  renderWorkflowNav();
  renderTopControls();
  await inspectActiveStage(preferredSubtab || (presetConfig ? "configure" : null));
  if (presetConfig && typeof presetConfig === "object") {
    applyConfigToForm(presetConfig);
  }
}

async function inspectActiveStage(preferredSubtab = null) {
  if (!state.workspaceId || !state.activeStageId) return;
  const payload = await api(`/api/workspaces/${state.workspaceId}/stages/${state.activeStageId}/inspect`);
  state.stagePayload = payload;
  renderStageWorkspace(payload, preferredSubtab);
}

function applyConfigToForm(params) {
  const form = $("secConfigForm");
  if (!form || !params) return;
  for (const [k, v] of Object.entries(params)) {
    const el = form.elements.namedItem(k);
    if (el) {
      if (el.type === "checkbox") el.checked = Boolean(v);
      else el.value = v ?? "";
    }
  }
}

function _renderInlineHitl(p) {
  const box = $("inlineHitlBox");
  const hitl = state.workspace?.pending_hitl;
  if (!hitl || hitl.status !== "pending" || hitl.stage_id !== p.stage_id) {
    box.classList.add("hidden");
    box.innerHTML = "";
    return;
  }
  box.classList.remove("hidden");
  box.innerHTML = `
    <div>
      <div class="hitl-title">${escapeHtml(hitl.title || "Decision Confirmation")}</div>
      <div class="muted">${escapeHtml(hitl.prompt || "")}</div>
    </div>
    <div style="display:flex;gap:8px;">
      <button id="inlineHitlApproveBtn" class="btn btn-primary btn-sm">Confirm &amp; Unlock Next Steps</button>
      <button id="inlineHitlRejectBtn" class="btn btn-sm">Hold</button>
    </div>`;
  $("inlineHitlApproveBtn").addEventListener("click", () => resolveHitl(true));
  $("inlineHitlRejectBtn").addEventListener("click", () => resolveHitl(false));
}

async function resolveHitl(approved) {
  const hitl = state.workspace?.pending_hitl;
  if (!hitl) return;
  await api(`/api/workspaces/${state.workspaceId}/hitl/approve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      stage_id: hitl.stage_id,
      approved,
      decision: hitl.proposed_decision,
      user_notes: approved ? "" : "Held for parameter changes.",
    }),
  });
  await refreshWorkspace("results");
}

function renderStageWorkspace(p, preferredSubtab = null) {
  destroyCharts();
  $("preRunReviewCard").classList.add("hidden");
  $("presetAppliedPill").classList.add("hidden");

  const wf = state.workspace.workflow || [];
  const wfIdx = wf.findIndex((s) => s.stage_id === p.stage_id);
  const wfItem = wfIdx >= 0 ? wf[wfIdx] : null;
  const statusNice = STATUS_LABELS[p.status] || "Ready";
  const stepText = wfItem ? `Step ${wfItem.order} of ${wf.length} · ${statusNice}` : statusNice;

  $("stageEyebrow").textContent = stepText;
  $("stageHeading").textContent = p.title || _prettyLabel(p.stage_id);

  $("prevStageBtn").disabled = wfIdx <= 0;
  $("nextStageBtn").disabled = wfIdx < 0 || wfIdx >= wf.length - 1;

  $("stageDurationPill").textContent = `${Math.round(p.duration_ms || 0)} ms`;
  $("stageDurationPill").classList.toggle("hidden", !p.duration_ms);
  $("stageStalePill").classList.toggle("hidden", !p.stale);

  const staleBanner = $("stageStaleBanner");
  if (p.stale) {
    staleBanner.classList.remove("hidden");
    staleBanner.textContent = `Heads up: ${p.stale_reason || "Earlier data or settings changed — re-run this step to update its results."}`;
  } else {
    staleBanner.classList.add("hidden");
  }

  _renderInlineHitl(p);

  $("uploadPanel").classList.toggle("hidden", p.stage_id !== "dataset_upload");
  const canCompare = ["preprocessing", "eda", "feature_engineering"].includes(p.stage_id);
  $("stageCompareBtn").classList.toggle("hidden", !canCompare);
  $("inlineCompareBtn").classList.toggle("hidden", !canCompare);
  $("execAsyncBtn").classList.toggle("hidden", p.stage_id !== "model_training");

  $("secWhat").textContent = p.what || "—";
  $("secWhy").textContent = p.why || "—";
  $("secExpected").textContent = p.expected_output || "—";
  $("secInterpretation").innerHTML = renderFormattedChat(
    p.interpretation || "Run this step to view a plain-language summary of its findings."
  );

  // Interactive Option Cards
  const opts = p.options || [];
  $("secOptions").innerHTML = opts.length
    ? opts
        .map(
          (o, idx) => `
      <div class="option-item interactive" data-opt-idx="${idx}" title="Click to load these settings">
        <div class="option-head">
          <span>${escapeHtml(o.name || o.id)}</span>
          <span class="pill">${escapeHtml(o.compute_cost || "Use Option")}</span>
        </div>
        <div class="muted" style="margin-top:4px;">${escapeHtml(o.description || "")}</div>
        <div class="option-tags">Interpretability: ${escapeHtml(o.interpretability || "—")}${
            (o.pros || []).length ? " · Strengths: " + escapeHtml(o.pros.join(", ")) : ""
          }</div>
      </div>`
        )
        .join("")
    : `<div class="muted">This step adjusts automatically based on your dataset and goal.</div>`;

  $("secOptions").querySelectorAll(".option-item.interactive").forEach((el) => {
    el.addEventListener("click", () => {
      $("secOptions").querySelectorAll(".option-item").forEach((x) => x.classList.remove("selected"));
      el.classList.add("selected");
      const opt = opts[parseInt(el.dataset.optIdx, 10)];
      if (opt && opt.recommended_params) {
        applyConfigToForm(opt.recommended_params);
        $("presetAppliedPill").classList.remove("hidden");
      }
      setSubtab("configure");
    });
  });

  $("secRecommended").innerHTML = _renderRecommendedCard(p.recommended || {});
  renderConfigForm(p.config_schema || {}, p.current_config || {});
  renderActualResults(p);
  renderComparison(p.comparison || {});

  const nextTab = preferredSubtab || chooseDefaultSubtabForStage(p);
  setSubtab(nextTab);
}

function _renderRecommendedCard(rec) {
  if (!rec || Object.keys(rec).length === 0) {
    return `<div class="muted">Review your settings in <strong>Configure &amp; Run</strong> when ready.</div>`;
  }
  const pills = [];
  if (rec.task_type) pills.push(`<span class="pill">Suggested Goal: ${escapeHtml(_prettyLabel(rec.task_type))}</span>`);
  if (Array.isArray(rec.suggested_targets) && rec.suggested_targets.length) {
    pills.push(`<span class="pill">Candidate Targets: ${escapeHtml(rec.suggested_targets.join(", "))}</span>`);
  }
  if (Array.isArray(rec.selected_algorithms) && rec.selected_algorithms.length) {
    pills.push(`<span class="pill">Candidates: ${escapeHtml(rec.selected_algorithms.join(", "))}</span>`);
  }
  const headline = rec.reason || "Recommended starting approach based on your active dataset.";
  return `
    <div class="rec-box">
      <div class="rec-title">${escapeHtml(headline)}</div>
      ${pills.length ? `<div class="pill-list">${pills.join("")}</div>` : ""}
    </div>`;
}

function renderConfigForm(schema, current) {
  const form = $("secConfigForm");
  const keys = Object.keys(schema);
  if (keys.length === 0) {
    form.innerHTML = `<div class="muted field-full">No manual settings needed — ready for pre-run review.</div>`;
    return;
  }

  form.innerHTML = keys
    .map((k) => {
      const def = schema[k] || {};
      const val = current[k] !== undefined ? current[k] : def.default;
      const label = _prettyLabel(k);
      if (def.type === "boolean") {
        return `
          <label class="field checkbox-row">
            <input type="checkbox" name="${escapeHtml(k)}" ${val ? "checked" : ""} />
            <span>${escapeHtml(label)}</span>
          </label>`;
      }
      if (def.type === "array" && Array.isArray(def.enum)) {
        const selectedSet = new Set(Array.isArray(val) ? val : def.default || []);
        return `
          <div class="field field-full">
            <span>${escapeHtml(label)}</span>
            <div style="display:flex;flex-wrap:wrap;gap:10px;margin-top:3px;">
              ${def.enum
                .map(
                  (opt) => `
                <label class="field checkbox-row" style="font-size:12.5px;">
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
            <span>${escapeHtml(label)}</span>
            <select name="${escapeHtml(k)}" class="ctrl-select">
              ${def.enum
                .map(
                  (opt) =>
                    `<option value="${escapeHtml(opt)}" ${String(opt) === String(val ?? "") ? "selected" : ""}>${escapeHtml(opt || "(None)")}</option>`
                )
                .join("")}
            </select>
          </label>`;
      }
      const inputType = def.type === "integer" || def.type === "number" ? "number" : "text";
      const step = def.type === "number" ? "0.05" : "1";
      return `
        <label class="field">
          <span>${escapeHtml(label)}</span>
          <input type="${inputType}" step="${step}" name="${escapeHtml(k)}" value="${escapeHtml(val ?? "")}" class="ctrl-input tabular" />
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

// ── Pre-Execution Review Gate (Verify Before Running) ────────────

function openPreRunReview() {
  const p = state.stagePayload;
  if (!p) return;
  setSubtab("configure");

  const cfg = readConfigForm();
  const ws = state.workspace || {};
  const activeVer = state.versions.find((v) => v.id === ws.active_version_id);
  const points = [];

  points.push({
    label: activeVer
      ? `Active dataset: "${activeVer.original_filename || activeVer.version_tag}" (${activeVer.version_tag}, ${activeVer.row_count} rows × ${activeVer.col_count} columns).`
      : "No dataset uploaded yet — confirm dataset requirement.",
  });

  if (ws.task_type && ws.task_type !== "unassigned") {
    points.push({
      label: `Current goal: ${_prettyLabel(ws.task_type)}` + (ws.target_column ? ` predicting "${ws.target_column}"` : "") + ".",
    });
  }

  const cfgEntries = Object.entries(cfg).filter(([, v]) => v !== "" && v !== undefined && !(Array.isArray(v) && v.length === 0));
  if (cfgEntries.length > 0) {
    const summaryText = cfgEntries
      .map(([k, v]) => `${_prettyLabel(k)}: ${Array.isArray(v) ? v.join(", ") : v}`)
      .join(" · ");
    points.push({ label: `Chosen settings: ${summaryText}` });
  } else {
    points.push({ label: `Default configuration will be used for "${p.title}".` });
  }

  points.push({
    label: `Privacy boundary: ${_prettyLabel((ws.privacy_mode || "STRICT").toLowerCase())} mode active (raw rows remain on your local machine).`,
  });

  if (p.status === "completed") {
    points.push({
      label: "Re-running this step will mark dependent downstream steps so they can be refreshed cleanly.",
    });
  }

  const listEl = $("preRunChecklist");
  listEl.innerHTML = points
    .map(
      (pt, i) => `
    <label class="review-item">
      <input type="checkbox" class="review-check" data-idx="${i}" />
      <span>${escapeHtml(pt.label)}</span>
    </label>`
    )
    .join("");

  const confirmBtn = $("reviewConfirmBtn");
  confirmBtn.disabled = true;

  const updateGate = () => {
    const checks = [...listEl.querySelectorAll(".review-check")];
    confirmBtn.disabled = !checks.every((c) => c.checked);
  };

  listEl.querySelectorAll(".review-check").forEach((c) => c.addEventListener("change", updateGate));

  const card = $("preRunReviewCard");
  card.classList.remove("hidden");
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function executeConfirmedStage() {
  const cfg = readConfigForm();
  $("stageRunBtn").disabled = true;
  $("execRunBtn").disabled = true;
  $("reviewConfirmBtn").disabled = true;
  $("reviewConfirmBtn").textContent = "Running...";
  try {
    await api(`/api/workspaces/${state.workspaceId}/stages/${state.activeStageId}/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ config: cfg }),
    });
    await refreshWorkspace("results");
  } catch (err) {
    alert(`Could not run step: ${err.message}`);
  } finally {
    $("stageRunBtn").disabled = false;
    $("execRunBtn").disabled = false;
    $("reviewConfirmBtn").textContent = "Confirm & Execute Step";
  }
}

// ── Results Renderers (Clean, Human-Readable) ────────────────────

function _chartAxisOptions(extra = {}) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    plugins: { legend: { labels: { color: CHART_PALETTE.legend, font: { family: "Plus Jakarta Sans" } } } },
    scales: {
      x: { ticks: { color: CHART_PALETTE.tick }, grid: { color: CHART_PALETTE.grid } },
      y: { ticks: { color: CHART_PALETTE.tick }, grid: { color: CHART_PALETTE.grid } },
    },
    ...extra,
  };
}

function renderActualResults(p) {
  const ar = p.actual_results;
  const container = $("secActualResults");
  const dlLink = $("downloadReportLink");
  dlLink.classList.add("hidden");

  if (!ar || Object.keys(ar).length === 0) {
    container.innerHTML = `<div class="empty-note">This step has not been run yet. Switch to <strong>Configure &amp; Run</strong> to check your settings and execute it.</div>`;
    return;
  }

  // 1 · Dataset Upload
  if (p.stage_id === "dataset_upload") {
    const colRows = (ar.column_overview || []).map((c) => ({
      Column: c.name,
      Role: _prettyLabel(c.semantic_type),
      Format: c.dtype,
      Missing: `${c.null_count} (${c.null_percentage}%)`,
      Unique: c.unique_count,
    }));
    container.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-box"><div class="kpi-label">File Name</div><div class="kpi-val" style="font-size:14px;">${escapeHtml(ar.filename || "—")}</div></div>
        <div class="kpi-box"><div class="kpi-label">Snapshot Version</div><div class="kpi-val">${escapeHtml(ar.version_tag || "v1_raw")}</div></div>
        <div class="kpi-box"><div class="kpi-label">Dimensions</div><div class="kpi-val">${ar.row_count ?? 0} &times; ${ar.col_count ?? 0}</div></div>
        <div class="kpi-box"><div class="kpi-label">Num / Cat / Date</div><div class="kpi-val">${(ar.numeric_columns || []).length} / ${(ar.categorical_columns || []).length} / ${(ar.datetime_columns || []).length}</div></div>
      </div>
      ${colRows.length ? `<div class="sec-tag" style="margin-top:8px;">Columns Detected</div>${renderSimpleTable(colRows)}` : ""}
      ${(ar.preview_rows || []).length ? `<div class="sec-tag" style="margin-top:14px;">First ${ar.preview_rows.length} Rows Preview</div>${renderSimpleTable(ar.preview_rows)}` : ""}`;
    return;
  }

  // 2 · Dataset Identification
  if (p.stage_id === "dataset_identification" && ar.understanding_report) {
    const ur = ar.understanding_report || {};
    const tasks = ar.signals?.candidate_tasks || [];
    const risks = ur.key_risks || ar.warnings || [];
    container.innerHTML = `
      <div class="rec-box">
        <div class="rec-title">${escapeHtml(ur.domain_assessment || "")}</div>
        <div class="muted" style="margin-top:4px;"><strong>Record level:</strong> ${escapeHtml(ur.entity_granularity || "One row per observation")}</div>
      </div>
      ${risks.length ? `<div class="warn-list"><strong>Notes to keep in mind:</strong><ul>${risks.map((w) => `<li>${escapeHtml(w)}</li>`).join("")}</ul></div>` : ""}
      <div class="sec-tag" style="margin-top:12px;">Possible ways to analyze this dataset</div>
      <div class="task-cards-grid">
        ${tasks
          .map(
            (t) => `
          <div class="task-card">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <strong>${escapeHtml(_prettyLabel(t.task_type))}</strong>
              <span class="pill pill-ok">Suitable</span>
            </div>
            <div class="muted">${escapeHtml(t.reason || "")}</div>
            ${(t.candidate_targets || []).length ? `<div class="muted">Possible targets: <strong>${escapeHtml(t.candidate_targets.slice(0, 4).join(", "))}</strong></div>` : ""}
            <button type="button" class="btn btn-sm use-task-btn" data-task="${escapeHtml(t.task_type)}">Choose ${_prettyLabel(t.task_type)} &rarr;</button>
          </div>`
          )
          .join("")}
      </div>`;
    container.querySelectorAll(".use-task-btn").forEach((btn) => {
      btn.addEventListener("click", () => navigateToStage("problem_formulation", { task_type: btn.dataset.task }, "configure"));
    });
    return;
  }

  // 3 · Data Profiling & Quality
  if (p.stage_id === "data_profiling" && ar.profile) {
    const colsObj = ar.profile.columns || {};
    const colRows = Object.values(colsObj).map((c) => {
      const st = c.stats || {};
      const out = (ar.outlier_summary || {})[c.name];
      const skew = (ar.skewed_columns || {})[c.name];
      return {
        Column: c.name,
        Type: _prettyLabel(c.semantic_type),
        Missing: `${c.null_count} (${c.null_percentage}%)`,
        Unique: c.unique_count,
        Mean: st.mean ?? "—",
        Median: st.median ?? "—",
        Range: st.min !== undefined ? `${st.min} .. ${st.max}` : "—",
        Outliers: out ? `${out.outlier_count} (${out.outlier_pct}%)` : 0,
        Skew: skew ?? "—",
      };
    });
    const warns = ar.warnings || [];
    container.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-box"><div class="kpi-label">Rows &times; Columns</div><div class="kpi-val">${ar.row_count} &times; ${ar.column_count}</div></div>
        <div class="kpi-box"><div class="kpi-label">Missing Values</div><div class="kpi-val">${ar.total_missing_cells} (${ar.missing_cell_pct}%)</div></div>
        <div class="kpi-box"><div class="kpi-label">Duplicate Rows</div><div class="kpi-val">${ar.duplicate_rows} (${ar.duplicate_pct}%)</div></div>
        <div class="kpi-box"><div class="kpi-label">Columns w/ Outliers</div><div class="kpi-val">${Object.keys(ar.outlier_summary || {}).length}</div></div>
      </div>
      ${warns.length ? `<div class="warn-list"><strong>Quality observations:</strong><ul>${warns.map((w) => `<li>${escapeHtml(w)}</li>`).join("")}</ul></div>` : ""}
      ${renderSimpleTable(colRows)}`;

    const outlierEntries = Object.entries(ar.outlier_summary || {});
    if (outlierEntries.length) {
      addChartCanvas("Outliers Detected per Column (IQR)", {
        type: "bar",
        data: {
          labels: outlierEntries.map(([k]) => k),
          datasets: [{ label: "Outlier Rows", data: outlierEntries.map(([, v]) => v.outlier_count), backgroundColor: CHART_PALETTE.amber }],
        },
        options: {
          ..._chartAxisOptions(),
          indexAxis: "y",
          plugins: { legend: { display: false } },
        },
      });
    }
    return;
  }

  // 4 · Problem Formulation
  if (p.stage_id === "problem_formulation") {
    const chain = (ar.adapted_stage_ids || []).map((id, i) => `<span class="pill">${i + 1}. ${escapeHtml(_prettyLabel(id))}</span>`).join("");
    container.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-box"><div class="kpi-label">Selected Goal</div><div class="kpi-val">${escapeHtml(_prettyLabel(ar.task_type || "—"))}</div></div>
        <div class="kpi-box"><div class="kpi-label">Target Column</div><div class="kpi-val" style="font-size:14px;">${escapeHtml(ar.target_column || "None (Unsupervised)")}</div></div>
        <div class="kpi-box"><div class="kpi-label">Steps in Roadmap</div><div class="kpi-val">${(ar.adapted_stage_ids || []).length}</div></div>
      </div>
      <div class="rec-box">
        <div class="rec-title">Objective: ${escapeHtml(ar.objective || "—")}</div>
        <div class="pipeline-chain">${chain}</div>
      </div>`;
    return;
  }

  // 5 · Preprocessing
  if (p.stage_id === "preprocessing" && ar.before_shape) {
    container.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-box"><div class="kpi-label">Saved Version</div><div class="kpi-val" style="font-size:13px;">${escapeHtml(ar.new_version_tag || "—")}</div></div>
        <div class="kpi-box"><div class="kpi-label">Rows Kept</div><div class="kpi-val">${ar.before_shape.rows} &rarr; ${ar.after_shape.rows} (${ar.rows_retained_pct}%)</div></div>
        <div class="kpi-box"><div class="kpi-label">Missing Cleared</div><div class="kpi-val">${ar.before_missing_cells} &rarr; ${ar.after_missing_cells}</div></div>
      </div>
      <div class="sec-tag" style="margin-top:8px;">Changes Applied</div>
      <ul class="chat-list">${(ar.actions || []).map((a) => `<li>${escapeHtml(a)}</li>`).join("")}</ul>`;
    return;
  }

  // 6 · Exploratory Data Analysis
  if (p.stage_id === "eda" && ar.univariate) {
    const uni = ar.univariate;
    container.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-box"><div class="kpi-label">Primary Feature</div><div class="kpi-val" style="font-size:14px;">${escapeHtml(ar.primary_column || "—")}</div></div>
        <div class="kpi-box"><div class="kpi-label">Correlation Type</div><div class="kpi-val">${escapeHtml(_prettyLabel(ar.corr_method || "pearson"))}</div></div>
        <div class="kpi-box"><div class="kpi-label">Strongest Correlation</div><div class="kpi-val">${ar.top_correlation_pairs?.[0]?.r ?? "—"}</div></div>
      </div>
      ${ar.groupby_table?.length ? `<div class="sec-tag" style="margin-top:8px;">Breakdown by ${escapeHtml(ar.group_by)}</div>${renderSimpleTable(ar.groupby_table)}` : ""}
      ${ar.top_correlation_pairs?.length ? `<div class="sec-tag" style="margin-top:12px;">Strongest Feature Relationships</div>${renderSimpleTable(ar.top_correlation_pairs.slice(0, 8))}` : ""}
      ${ar.summary_stats?.length ? `<div class="sec-tag" style="margin-top:12px;">Numeric Summary Table</div>${renderSimpleTable(ar.summary_stats)}` : ""}`;

    if (uni.labels?.length) {
      addChartCanvas(`Distribution of ${uni.column}`, {
        type: "bar",
        data: { labels: uni.labels, datasets: [{ label: "Count", data: uni.counts, backgroundColor: CHART_PALETTE.primary }] },
        options: { ..._chartAxisOptions(), plugins: { legend: { display: false } } },
      });
    }
    if (ar.bivariate?.points?.length) {
      addChartCanvas(`${ar.bivariate.x_col} vs ${ar.bivariate.y_col} (r = ${ar.bivariate.correlation})`, {
        type: "scatter",
        data: { datasets: [{ label: "Records", data: ar.bivariate.points, backgroundColor: CHART_PALETTE.tertiary }] },
        options: _chartAxisOptions(),
      });
    }
    return;
  }

  // 7 · Feature Engineering
  if (p.stage_id === "feature_engineering" && ar.before_columns_count !== undefined) {
    const mi = (ar.mutual_info_ranking || []).slice(0, 10);
    container.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-box"><div class="kpi-label">Saved Version</div><div class="kpi-val" style="font-size:13px;">${escapeHtml(ar.new_version_tag || "—")}</div></div>
        <div class="kpi-box"><div class="kpi-label">Feature Count</div><div class="kpi-val">${ar.before_columns_count} &rarr; ${ar.after_columns_count}</div></div>
        <div class="kpi-box"><div class="kpi-label">Added / Removed</div><div class="kpi-val">+${(ar.added_columns || []).length} / -${(ar.dropped_columns || []).length}</div></div>
      </div>
      ${(ar.added_columns || []).length ? `<div class="muted" style="margin-bottom:6px;"><strong>New features:</strong> ${escapeHtml(ar.added_columns.join(", "))}</div>` : ""}
      ${mi.length ? renderSimpleTable(mi) : ""}`;
    if (mi.length) {
      addChartCanvas("Predictive Signal Ranking (Mutual Information)", {
        type: "bar",
        data: { labels: mi.map((m) => m.feature), datasets: [{ label: "Mutual Info", data: mi.map((m) => m.mutual_info), backgroundColor: CHART_PALETTE.tertiary }] },
        options: { ..._chartAxisOptions(), indexAxis: "y", plugins: { legend: { display: false } } },
      });
    }
    return;
  }

  // 8 · Algorithm Selection
  if (p.stage_id === "algorithm_selection" && ar.selected_algorithms) {
    container.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-box"><div class="kpi-label">Goal</div><div class="kpi-val">${escapeHtml(_prettyLabel(ar.task_type))}</div></div>
        <div class="kpi-box"><div class="kpi-label">Reproducibility Seed</div><div class="kpi-val">${ar.random_seed}</div></div>
        <div class="kpi-box"><div class="kpi-label">Validation Split</div><div class="kpi-val">${Math.round((ar.test_size || 0.2) * 100)}% test / ${ar.cv_folds}-fold CV</div></div>
      </div>
      <div class="rec-box">
        <div class="rec-title">Chosen Models (${ar.selected_algorithms.length})</div>
        <div class="pill-list">${ar.selected_algorithms.map((a) => `<span class="pill">${escapeHtml(a)}</span>`).join("")}</div>
      </div>`;
    return;
  }

  // 9 · Model Training
  if (p.stage_id === "model_training" && Array.isArray(ar.experiments)) {
    container.innerHTML = `
      <div class="exp-cards-grid">
        ${ar.experiments
          .map(
            (e) => `
          <div class="exp-card">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <strong>${escapeHtml(e.algorithm)}</strong>
              <span class="status-badge st-${escapeHtml(e.status)}">${escapeHtml(STATUS_LABELS[e.status] || e.status)}</span>
            </div>
            <div class="muted tabular">Time: ${e.duration_ms} ms · Seed: ${e.random_seed}</div>
            <div class="muted tabular">${escapeHtml(Object.entries(e.val_metrics || {}).filter(([,v]) => typeof v !== "object").map(([k, v]) => `${k}: ${v}`).join(" · "))}</div>
          </div>`
          )
          .join("")}
      </div>`;
    return;
  }

  // 10 · Evaluation & Comparison
  if (p.stage_id === "evaluation" && Array.isArray(ar.leaderboard)) {
    const metric = ar.primary_metric || "score";
    container.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-box"><div class="kpi-label">Top Performing</div><div class="kpi-val" style="font-size:14px;">${escapeHtml(ar.best_algorithm || "—")}</div></div>
        <div class="kpi-box"><div class="kpi-label">Primary Metric</div><div class="kpi-val">${escapeHtml(metric.toUpperCase())}</div></div>
        <div class="kpi-box"><div class="kpi-label">Models Compared</div><div class="kpi-val">${ar.leaderboard.length}</div></div>
      </div>
      ${renderSimpleTable(
        ar.leaderboard.map((r) => ({
          Model: r.algorithm,
          Validation: r.val_primary,
          Training: r.train_primary,
          Overfit_Gap: r.generalization_gap,
          Risk: _prettyLabel(r.overfitting_risk),
          CV_Mean: r.cv_mean ?? "—",
          Time_ms: r.duration_ms,
        }))
      )}`;
    addChartCanvas(`Validation vs Training Score (${metric.toUpperCase()})`, {
      type: "bar",
      data: {
        labels: ar.leaderboard.map((r) => r.algorithm),
        datasets: [
          { label: `Validation (${metric})`, data: ar.leaderboard.map((r) => r.val_primary), backgroundColor: CHART_PALETTE.primary },
          { label: `Training (${metric})`, data: ar.leaderboard.map((r) => r.train_primary), backgroundColor: CHART_PALETTE.secondary },
        ],
      },
      options: _chartAxisOptions(),
    });
    return;
  }

  // 11 · Explainability & Error Analysis
  if (p.stage_id === "explainability" && ar.global_importance) {
    const topGlobal = ar.global_importance.slice(0, 10);
    const localContribs = ar.local_explanation?.top_contributions || [];
    container.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-box"><div class="kpi-label">Model Explained</div><div class="kpi-val" style="font-size:14px;">${escapeHtml(ar.algorithm)}</div></div>
        <div class="kpi-box"><div class="kpi-label">Method</div><div class="kpi-val" style="font-size:13px;">${escapeHtml(ar.method)}</div></div>
        <div class="kpi-box"><div class="kpi-label">Sample Row</div><div class="kpi-val">#${ar.local_explanation?.dataset_row_index ?? "—"}</div></div>
      </div>
      <div class="warn-list">${escapeHtml(ar.disclaimer || "")}</div>
      ${localContribs.length ? `<div class="sec-tag" style="margin-top:8px;">Single-Record Prediction Breakdown (Actual: ${ar.local_explanation.actual}, Predicted: ${ar.local_explanation.predicted})</div>${renderSimpleTable(localContribs)}` : ""}`;
    if (topGlobal.length) {
      addChartCanvas("Global Feature Influence (Mean |SHAP|)", {
        type: "bar",
        data: { labels: topGlobal.map((g) => g.feature), datasets: [{ label: "Mean |SHAP|", data: topGlobal.map((g) => g.mean_abs_shap ?? g.importance), backgroundColor: CHART_PALETTE.secondary }] },
        options: { ..._chartAxisOptions(), indexAxis: "y", plugins: { legend: { display: false } } },
      });
    }
    return;
  }

  // 12 · Final Report
  if (p.stage_id === "final_report" && ar.markdown) {
    dlLink.classList.remove("hidden");
    dlLink.href = URL.createObjectURL(new Blob([ar.markdown], { type: "text/markdown" }));
    const gr = ar.evidence_grounding || {};
    container.innerHTML = `
      <div class="kpi-grid">
        <div class="kpi-box"><div class="kpi-label">Numbers Verified</div><div class="kpi-val">${gr.grounded ? "All Verified" : "Check Needed"}</div></div>
        <div class="kpi-box"><div class="kpi-label">Figures Audited</div><div class="kpi-val">${gr.checked ?? 0}</div></div>
        <div class="kpi-box"><div class="kpi-label">Grounding Rate</div><div class="kpi-val">${((gr.grounding_rate ?? 1) * 100).toFixed(1)}%</div></div>
      </div>
      <div class="report-rendered msg-text">${renderFormattedChat(ar.markdown)}</div>`;
    return;
  }

  container.innerHTML = `<div class="muted">Step completed cleanly.</div><details class="raw-toggle"><summary>View technical details</summary><pre class="report-pre">${escapeHtml(JSON.stringify(ar, null, 2))}</pre></details>`;
}

function renderComparison(comp) {
  const el = $("secComparison");
  if (!comp || Object.keys(comp).length === 0) {
    el.innerHTML = `<div class="empty-note">No side-by-side comparison run yet for this step.</div>`;
    return;
  }
  if (Array.isArray(comp.rows) && comp.rows.length) {
    el.innerHTML =
      (comp.interpretation ? `<div class="rec-box" style="margin-bottom:8px;"><div class="rec-title">${escapeHtml(comp.interpretation)}</div></div>` : "")
      + renderSimpleTable(comp.rows);
    return;
  }
  if (Array.isArray(comp.pearson_top_pairs) && Array.isArray(comp.spearman_top_pairs)) {
    el.innerHTML = `
      <div class="two-col">
        <div><div class="sec-tag">Pearson (Linear)</div>${renderSimpleTable(comp.pearson_top_pairs)}</div>
        <div><div class="sec-tag">Spearman (Rank)</div>${renderSimpleTable(comp.spearman_top_pairs)}</div>
      </div>`;
    return;
  }
  el.innerHTML = `<details class="raw-toggle"><summary>View comparison details</summary><pre class="report-pre">${escapeHtml(JSON.stringify(comp, null, 2))}</pre></details>`;
}

function renderSimpleTable(rows) {
  if (!rows || rows.length === 0) return `<div class="muted">No records to display.</div>`;
  const cols = Object.keys(rows[0]);
  return `
    <div class="table-wrap">
      <table class="data-table">
        <thead><tr>${cols.map((c) => `<th>${escapeHtml(_prettyLabel(c))}</th>`).join("")}</tr></thead>
        <tbody>
          ${rows
            .map(
              (r) =>
                `<tr>${cols
                  .map((c) => {
                    const v = typeof r[c] === "object" && r[c] !== null ? JSON.stringify(r[c]) : r[c];
                    const cls = typeof r[c] === "number" ? "tabular" : "";
                    return `<td class="${cls}">${escapeHtml(v)}</td>`;
                  })
                  .join("")}</tr>`
            )
            .join("")}
        </tbody>
      </table>
    </div>`;
}

// ── Async Experiments ────────────────────────────────────────────

async function runAsyncExperiments() {
  const cfg = readConfigForm();
  const algos = cfg.algorithms && cfg.algorithms.length ? cfg.algorithms : ["Ridge", "RandomForestRegressor"];
  const statusEl = $("asyncJobStatus");
  statusEl.classList.remove("hidden");
  statusEl.textContent = "Starting background training job...";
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
      statusEl.textContent = `Training job: ${job.status} (${Math.round((job.progress || 0) * 100)}%)`;
      if (job.status === "completed" || job.status === "failed") {
        clearInterval(poll);
        if (job.status === "completed") await refreshWorkspace("results");
      }
    }, 800);
  } catch (err) {
    statusEl.textContent = `Job error: ${err.message}`;
  }
}

// ── Right Panel: Humanized Data Assistant ────────────────────────

async function loadAssistantHistory() {
  if (!state.workspaceId) return;
  const res = await api(`/api/workspaces/${state.workspaceId}/assistant/history`);
  renderChatMessages(res.messages || []);
}

function _formatInlineMarkdown(raw) {
  let html = escapeHtml(raw);
  html = html.replace(
    /(\*\*)?\[(Computed Result|Computed)\]\s*(\*\*)?/gi,
    '<span class="etag etag-computed">Verified Result</span>'
  );
  html = html.replace(
    /(\*\*)?\[AI Recommendation\]\s*(\*\*)?/gi,
    '<span class="etag etag-rec">Suggested Step</span>'
  );
  html = html.replace(
    /(\*\*)?\[Hypothesis\]\s*(\*\*)?/gi,
    '<span class="etag etag-hyp">Hypothesis</span>'
  );
  html = html.replace(
    /(\*\*)?\[Unverified Suggestion\]\s*(\*\*)?/gi,
    '<span class="etag etag-unv">Unverified</span>'
  );
  html = html.replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>');
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
  return html;
}

function renderFormattedChat(content) {
  const src = String(content || "").replace(/\r\n/g, "\n");
  const segments = src.split(/(```[\s\S]*?```)/g);
  const out = [];

  for (const seg of segments) {
    if (seg.startsWith("```") && seg.endsWith("```")) {
      const codeBody = seg.replace(/^```[a-zA-Z0-9_-]*\n?/, "").replace(/```$/, "");
      out.push(`<pre class="chat-code">${escapeHtml(codeBody)}</pre>`);
      continue;
    }

    const lines = seg.split("\n");
    let inUl = false;
    let inSubUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inSubUl) { out.push("</ul>"); inSubUl = false; }
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (inOl) { out.push("</ol>"); inOl = false; }
    };

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) {
        closeLists();
        continue;
      }

      const subMatch = line.match(/^\s{2,}[*-]\s+(.*)$/);
      if (subMatch) {
        if (inOl) { out.push("</ol>"); inOl = false; }
        if (!inUl) { out.push('<ul class="chat-list">'); inUl = true; }
        if (!inSubUl) { out.push('<ul class="chat-sublist">'); inSubUl = true; }
        out.push(`<li>${_formatInlineMarkdown(subMatch[1])}</li>`);
        continue;
      }

      const ulMatch = trimmed.match(/^[*-]\s+(.*)$/);
      if (ulMatch) {
        if (inSubUl) { out.push("</ul>"); inSubUl = false; }
        if (inOl) { out.push("</ol>"); inOl = false; }
        if (!inUl) { out.push('<ul class="chat-list">'); inUl = true; }
        out.push(`<li>${_formatInlineMarkdown(ulMatch[1])}</li>`);
        continue;
      }

      const olMatch = trimmed.match(/^\d+\.\s+(.*)$/);
      if (olMatch) {
        if (inSubUl) { out.push("</ul>"); inSubUl = false; }
        if (inUl) { out.push("</ul>"); inUl = false; }
        if (!inOl) { out.push('<ol class="chat-list">'); inOl = true; }
        out.push(`<li>${_formatInlineMarkdown(olMatch[1])}</li>`);
        continue;
      }

      closeLists();

      const hMatch = trimmed.match(/^#{1,4}\s+(.*)$/);
      if (hMatch) {
        out.push(`<h4 class="chat-heading">${_formatInlineMarkdown(hMatch[1])}</h4>`);
        continue;
      }
      if (/^\*\*[^*]+\*\*$/.test(trimmed)) {
        out.push(`<h4 class="chat-heading">${_formatInlineMarkdown(trimmed.slice(2, -2))}</h4>`);
        continue;
      }

      out.push(`<p>${_formatInlineMarkdown(trimmed)}</p>`);
    }
    closeLists();
  }

  return out.join("");
}

function renderChatMessages(msgs) {
  const box = $("chatMessages");
  if (msgs.length === 0) {
    box.innerHTML = `
      <div class="msg msg-assistant">
        <div class="msg-meta">Assistant</div>
        <div class="msg-text">${renderFormattedChat(
          "Welcome! Upload a CSV, Excel, or JSON dataset on the left to get started. Ask me anything about your columns, patterns, or model choices anytime."
        )}</div>
      </div>`;
    return;
  }
  box.innerHTML = msgs
    .map((m, idx) => {
      const cls = m.role === "user" ? "msg msg-user" : "msg msg-assistant";
      const roleLabel = m.role === "user" ? "You" : "Assistant";
      const ctxLabel = m.stage_context ? ` · ${_prettyLabel(m.stage_context)}` : "";
      const act = m.metadata && m.metadata.proposed_action;
      const actionCard =
        act && !m.metadata.action_executed
          ? `<div class="action-card">
               <span style="font-size:12px;font-weight:500;">${escapeHtml(act.label)}</span>
               <button class="btn btn-primary btn-sm exec-proposed-btn" data-idx="${idx}">Run Action</button>
             </div>`
          : "";
      return `
        <div class="${cls}">
          <div class="msg-meta">${escapeHtml(roleLabel + ctxLabel)}</div>
          <div class="msg-text">${m.role === "user" ? escapeHtml(m.content) : renderFormattedChat(m.content)}</div>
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
        await refreshWorkspace("results");
      } catch (err) {
        alert(err.message);
      }
    });
  });
  box.scrollTop = box.scrollHeight;
}

// ── Event Listeners ──────────────────────────────────────────────

window.addEventListener("DOMContentLoaded", async () => {
  document.querySelectorAll(".subtab-btn").forEach((btn) => {
    btn.addEventListener("click", () => setSubtab(btn.dataset.subtab));
  });

  $("newWorkspaceBtn").addEventListener("click", async () => {
    const name = prompt("Name your new workspace:", `Analysis Workspace ${state.workspaces.length + 1}`);
    if (!name) return;
    const created = await api("/api/workspaces", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, privacy_mode: "STRICT" }),
    });
    state.workspaces.unshift(created);
    state.workspaceId = created.id;
    state.activeStageId = "dataset_upload";
    renderWorkspaceSelect();
    await refreshWorkspace("configure");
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

  async function uploadSelectedFile(file) {
    if (!file) return alert("Select a CSV, Excel, or JSON file first.");
    const statusEl = $("uploadStatusMsg");
    statusEl.classList.remove("hidden");
    statusEl.textContent = `Uploading and inspecting ${file.name} (${(file.size / 1024).toFixed(1)} KB)...`;
    $("uploadFileBtn").disabled = true;
    try {
      const fd = new FormData();
      fd.append("file", file);
      await api(`/api/workspaces/${state.workspaceId}/datasets/upload`, { method: "POST", body: fd });
      statusEl.textContent = `Uploaded ${file.name}.`;
      state.activeStageId = "dataset_upload";
      await refreshWorkspace("results");
    } catch (err) {
      statusEl.textContent = `Upload failed: ${err.message}`;
    } finally {
      $("uploadFileBtn").disabled = false;
    }
  }

  $("datasetFileInput").addEventListener("change", () => {
    const f = $("datasetFileInput").files[0];
    if (f) {
      $("selectedFileLabel").textContent = `Selected: ${f.name} (${(f.size / 1024).toFixed(1)} KB)`;
    }
  });

  $("uploadFileBtn").addEventListener("click", () => uploadSelectedFile($("datasetFileInput").files[0]));

  const dz = $("uploadDropzone");
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", async (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) await uploadSelectedFile(file);
  });

  $("prevStageBtn").addEventListener("click", async () => {
    const wf = state.workspace?.workflow || [];
    const idx = wf.findIndex((s) => s.stage_id === state.activeStageId);
    if (idx > 0) await navigateToStage(wf[idx - 1].stage_id);
  });

  $("nextStageBtn").addEventListener("click", async () => {
    const wf = state.workspace?.workflow || [];
    const idx = wf.findIndex((s) => s.stage_id === state.activeStageId);
    if (idx >= 0 && idx < wf.length - 1) await navigateToStage(wf[idx + 1].stage_id);
  });

  $("hitlApproveBtn").addEventListener("click", () => resolveHitl(true));
  $("hitlRejectBtn").addEventListener("click", () => resolveHitl(false));

  // Pre-execution Review Gate Triggers (never executes blindly!)
  $("stageRunBtn").addEventListener("click", openPreRunReview);
  $("execRunBtn").addEventListener("click", openPreRunReview);

  $("reviewSelectAllBtn").addEventListener("click", () => {
    const checks = [...$("preRunChecklist").querySelectorAll(".review-check")];
    const allChecked = checks.every((c) => c.checked);
    checks.forEach((c) => { c.checked = !allChecked; });
    $("reviewConfirmBtn").disabled = allChecked;
  });

  $("reviewCancelBtn").addEventListener("click", () => {
    $("preRunReviewCard").classList.add("hidden");
  });

  $("reviewConfirmBtn").addEventListener("click", executeConfirmedStage);
  $("execAsyncBtn").addEventListener("click", runAsyncExperiments);

  async function runComparison() {
    await api(`/api/workspaces/${state.workspaceId}/stages/${state.activeStageId}/compare`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ configs: [] }),
    });
    await inspectActiveStage("results");
  }
  $("stageCompareBtn").addEventListener("click", runComparison);
  $("inlineCompareBtn").addEventListener("click", runComparison);

  $("chatInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("chatForm").requestSubmit();
    }
  });

  $("chatForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const msg = $("chatInput").value.trim();
    if (!msg || !state.workspaceId) return;
    $("chatInput").value = "";
    $("chatSendBtn").disabled = true;
    const box = $("chatMessages");
    box.insertAdjacentHTML(
      "beforeend",
      `<div class="msg msg-user"><div class="msg-meta">You</div><div class="msg-text">${escapeHtml(msg)}</div></div>`
      + `<div class="msg msg-assistant" id="chatThinkingMsg"><div class="msg-meta">Assistant</div><div class="msg-text muted">Thinking...</div></div>`
    );
    box.scrollTop = box.scrollHeight;
    try {
      await api(`/api/workspaces/${state.workspaceId}/assistant/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: msg, active_stage: state.activeStageId }),
      });
      await loadAssistantHistory();
    } catch (err) {
      $("chatThinkingMsg")?.remove();
      alert(`Assistant error: ${err.message}`);
    } finally {
      $("chatSendBtn").disabled = false;
    }
  });

  await initWorkspaces();
});
