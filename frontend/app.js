/**
 * AutoAnalytics — Frontend Logic & Reactive Analytics Experience
 */

const API_BASE = window.location.origin.includes('localhost') || window.location.origin.includes('127.0.0.1')
  ? window.location.origin
  : 'http://localhost:8000';

function getOrCreateSessionId() {
  let sid = sessionStorage.getItem('aa_session_id');
  if (!sid) {
    sid = 'sess_' + Math.random().toString(36).slice(2, 10);
    sessionStorage.setItem('aa_session_id', sid);
  }
  return sid;
}

// Global application state
const appState = {
  conversationId: getOrCreateSessionId(),
  loaded: false,
  dataset: null,
  numRows: 0,
  numColumns: 0,
  privacyMode: 'STRICT',
  pipelineResults: null,
  activeTab: 'chat',
  activeAdvTab: 'overview',
  lastAnalysisDetails: null,
};

let revenueChart = null;
let categoryChart = null;
let shapChart = null;

document.addEventListener('DOMContentLoaded', () => {
  checkBackendStatus();
});

const ICONS = {
  assistant: `
    <div class="msg-avatar-icon" title="AutoAnalytics Assistant">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <circle cx="12" cy="12" r="3"/>
        <path d="M12 2v2m0 16v2m-10-10h2m16 0h2"/>
      </svg>
    </div>`,
  user: `
    <div class="msg-avatar-icon" title="You">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/>
        <circle cx="12" cy="7" r="4"/>
      </svg>
    </div>`,
  details: `
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <circle cx="11" cy="11" r="8"/>
      <line x1="21" y1="21" x2="16.65" y2="16.65"/>
    </svg>`,
};

// ── Status & Privacy Initialization ───────────────────────────────

function updatePrivacyUi(mode) {
  appState.privacyMode = mode || 'STRICT';
  const label = document.getElementById('header-privacy-label');
  const select = document.getElementById('privacy-tier-select');
  const map = {
    STRICT: 'STRICT PRIVACY',
    STANDARD: 'STANDARD PRIVACY',
    FULL: 'FULL ACCESS',
  };
  if (label) label.innerText = map[appState.privacyMode] || `${appState.privacyMode} PRIVACY`;
  if (select && select.value !== appState.privacyMode) select.value = appState.privacyMode;
}

async function checkBackendStatus() {
  try {
    const res = await fetch(`${API_BASE}/status?conversation_id=${encodeURIComponent(appState.conversationId)}`);
    if (res.ok) {
      const data = await res.json();
      updatePrivacyUi(data.privacy_mode || 'STRICT');
      if (data.loaded) {
        setDatasetLoadedState(data);
        await fetchPipelineResults();
      } else {
        setEmptyState();
      }
    } else {
      setEmptyState();
    }
  } catch (err) {
    console.warn('Backend status check failed:', err);
    setEmptyState();
  }
}

function setEmptyState() {
  appState.loaded = false;
  appState.dataset = null;

  const pill = document.getElementById('header-dataset-pill');
  if (pill) pill.style.display = 'none';

  const hero = document.getElementById('hero-upload-container');
  if (hero) hero.style.display = 'block';

  const banner = document.getElementById('active-dataset-banner');
  if (banner) banner.style.display = 'none';

  const notice = document.getElementById('adv-empty-notice');
  const overview = document.getElementById('adv-subview-overview');
  if (notice) notice.style.display = 'block';
  if (overview) overview.style.display = 'none';
}

function setDatasetLoadedState(info) {
  appState.loaded = true;
  appState.dataset = info.dataset || 'dataset.csv';
  appState.numRows = info.num_rows || 0;
  appState.numColumns = info.num_columns || 0;
  if (info.privacy_mode) updatePrivacyUi(info.privacy_mode);

  const pill = document.getElementById('header-dataset-pill');
  const nameEl = document.getElementById('header-dataset-name');
  const metaEl = document.getElementById('header-dataset-meta');
  if (pill) pill.style.display = 'inline-flex';
  if (nameEl) nameEl.innerText = appState.dataset;
  if (metaEl) metaEl.innerText = `${appState.numRows.toLocaleString()} rows · ${appState.numColumns} cols`;

  const banner = document.getElementById('active-dataset-banner');
  const bannerName = document.getElementById('banner-dataset-name');
  const bannerMeta = document.getElementById('banner-dataset-meta');
  if (banner) banner.style.display = 'flex';
  if (bannerName) bannerName.innerText = appState.dataset;
  if (bannerMeta) bannerMeta.innerText = `${appState.numRows.toLocaleString()} rows · ${appState.numColumns} columns · Ready for queries`;

  const hero = document.getElementById('hero-upload-container');
  if (hero) hero.style.display = 'none';

  const notice = document.getElementById('adv-empty-notice');
  if (notice) notice.style.display = 'none';
  switchAdvTab(appState.activeAdvTab || 'overview');
}

async function fetchPipelineResults() {
  try {
    const res = await fetch(`${API_BASE}/results?conversation_id=${encodeURIComponent(appState.conversationId)}`);
    if (res.ok) {
      const data = await res.json();
      appState.pipelineResults = data;
      if (data.privacy_mode) updatePrivacyUi(data.privacy_mode);
      updateAdvancedDashboard(data);
    }
  } catch (err) {
    console.error('Failed to fetch pipeline results:', err);
  }
}

// ── Tab & Navigation Switching ────────────────────────────────────

function switchMainTab(tabName) {
  appState.activeTab = tabName;

  document.getElementById('tab-btn-chat')?.classList.toggle('active', tabName === 'chat');
  document.getElementById('tab-btn-advanced')?.classList.toggle('active', tabName === 'advanced');

  const chatWs = document.getElementById('view-chat-workspace');
  const advWs = document.getElementById('view-advanced-workspace');

  if (tabName === 'chat') {
    if (chatWs) chatWs.style.display = 'flex';
    if (advWs) advWs.style.display = 'none';
  } else {
    if (chatWs) chatWs.style.display = 'none';
    if (advWs) advWs.style.display = 'flex';
    switchAdvTab(appState.activeAdvTab || 'overview');
    if (appState.loaded && appState.pipelineResults) {
      updateAdvancedDashboard(appState.pipelineResults);
    }
  }
}

function switchAdvTab(subTabName) {
  appState.activeAdvTab = subTabName;

  document.querySelectorAll('.adv-tab').forEach(b => b.classList.remove('active'));
  document.getElementById(`adv-tab-${subTabName}`)?.classList.add('active');

  const subviews = ['overview', 'predictive', 'dataset', 'sql'];
  subviews.forEach(name => {
    const el = document.getElementById(`adv-subview-${name}`);
    if (el) el.style.display = (name === subTabName && appState.loaded) ? 'block' : 'none';
  });

  if (subTabName === 'predictive' && appState.pipelineResults) {
    initOrUpdateShapChart(appState.pipelineResults);
  }
}

// ── File Upload & Ingestion ───────────────────────────────────────

function triggerFileInput() {
  const input = document.getElementById('global-file-input');
  if (input) input.click();
}

function handleDragOver(event) {
  event.preventDefault();
  event.stopPropagation();
  document.getElementById('upload-dropzone')?.classList.add('drag-over');
}

function handleDragLeave(event) {
  event.preventDefault();
  event.stopPropagation();
  document.getElementById('upload-dropzone')?.classList.remove('drag-over');
}

function handleFileDrop(event) {
  event.preventDefault();
  event.stopPropagation();
  document.getElementById('upload-dropzone')?.classList.remove('drag-over');
  const files = event.dataTransfer?.files;
  if (files && files.length > 0) uploadDatasetFile(files[0]);
}

function handleFileSelected(event) {
  const files = event.target?.files;
  if (files && files.length > 0) uploadDatasetFile(files[0]);
}

async function uploadDatasetFile(file) {
  if (!file) return;

  const overlay = document.getElementById('upload-loading-overlay');
  const statusText = document.getElementById('upload-status-text');
  if (overlay) overlay.style.display = 'flex';
  if (statusText) statusText.innerText = `Ingesting & analyzing "${file.name}"...`;

  const formData = new FormData();
  formData.append('file', file);

  try {
    const res = await fetch(
      `${API_BASE}/upload?conversation_id=${encodeURIComponent(appState.conversationId)}`,
      { method: 'POST', body: formData }
    );

    if (overlay) overlay.style.display = 'none';

    if (res.ok) {
      const data = await res.json();
      const numRows = data.cleaning_summary?.final_rows || data.schema?.num_rows || 0;
      const numCols = data.schema?.num_columns || 0;

      setDatasetLoadedState({
        dataset: file.name,
        num_rows: numRows,
        num_columns: numCols,
        privacy_mode: data.privacy_mode,
      });

      await fetchPipelineResults();
      postInitialAnalysisChatMessage(file.name, numRows, numCols, data);
    } else {
      const err = await res.json();
      alert(`Upload error: ${err.detail || 'Could not process dataset'}`);
    }
  } catch (err) {
    if (overlay) overlay.style.display = 'none';
    console.error('Upload failed:', err);
    alert(`Upload failed: ${err.message || 'Network error'}`);
  }
}

function postInitialAnalysisChatMessage(filename, rows, cols, uploadSummary) {
  const container = document.getElementById('chat-messages-container');
  if (!container) return;

  const agentMsg = document.createElement('div');
  agentMsg.className = 'chat-msg msg-agent';

  let insightsHtml = `
    <p><strong>Dataset ingested: <code>${escapeHtml(filename)}</code></strong> (${rows.toLocaleString()} cleaned records, ${cols} columns).</p>
    <p>Automated profiling summary:</p>
    <ul>
  `;

  if (uploadSummary.cleaning_summary) {
    insightsHtml += `<li>Handled <strong>${uploadSummary.cleaning_summary.missing_values_handled || 0} missing values</strong> and removed <strong>${uploadSummary.cleaning_summary.duplicates_removed || 0} duplicate rows</strong>.</li>`;
  }
  if (uploadSummary.churn_summary) {
    insightsHtml += `<li><strong>Customer Churn Model:</strong> Profiled ${uploadSummary.churn_summary.total_customers} customers; identified ${uploadSummary.churn_summary.predicted_churned} at-risk entities (accuracy: ${(uploadSummary.churn_summary.model_accuracy * 100).toFixed(1)}%).</li>`;
  }
  if (uploadSummary.forecast_summary) {
    insightsHtml += `<li><strong>90-Day Revenue Trend:</strong> Projected trajectory is <strong>${escapeHtml(uploadSummary.forecast_summary.trend)}</strong>.</li>`;
  }
  insightsHtml += `
    </ul>
    <p>Ask any question in plain English (SQL lookups, statistical tests, Python analysis, predictions, or business insights).</p>
  `;

  const detailsObj = {
    intent: 'Dataset Ingestion & Profiling',
    privacy_mode: appState.privacyMode,
    task_understood: true,
    relevant_data_identified: true,
    analysis_executed: true,
    evidence_collected: true,
    result_validated: true,
    steps_executed: 1,
  };

  const detailsJson = encodeURIComponent(JSON.stringify(detailsObj));
  agentMsg.innerHTML = `
    ${ICONS.assistant}
    <div class="msg-bubble">
      ${insightsHtml}
      <button class="btn-details" onclick="openAnalysisDetails('${detailsJson}')">
        ${ICONS.details} View Execution Trace
      </button>
    </div>
  `;

  container.appendChild(agentMsg);
  container.scrollTop = container.scrollHeight;
}

// ── Conversational Chat ───────────────────────────────────────────

function sendPrompt(promptText) {
  const input = document.getElementById('chat-input');
  if (input) {
    input.value = promptText;
    handleSendChat();
  }
}

function handleChatKeydown(event) {
  if (event.key === 'Enter') handleSendChat();
}

async function handleSendChat() {
  const input = document.getElementById('chat-input');
  const message = input?.value.trim();
  if (!message) return;

  const container = document.getElementById('chat-messages-container');
  if (!container) return;

  const userMsg = document.createElement('div');
  userMsg.className = 'chat-msg msg-user';
  userMsg.innerHTML = `${ICONS.user}<div class="msg-bubble">${escapeHtml(message)}</div>`;
  container.appendChild(userMsg);
  input.value = '';
  container.scrollTop = container.scrollHeight;

  if (!appState.loaded) {
    const replyMsg = document.createElement('div');
    replyMsg.className = 'chat-msg msg-agent';
    replyMsg.innerHTML = `
      ${ICONS.assistant}
      <div class="msg-bubble">
        <p>Please upload a dataset (CSV, XLSX, or JSON) using the dropzone above first.</p>
      </div>
    `;
    container.appendChild(replyMsg);
    container.scrollTop = container.scrollHeight;
    return;
  }

  const useResearch = Boolean(document.getElementById('toggle-research-mode')?.checked);
  const typingMsg = document.createElement('div');
  typingMsg.className = 'chat-msg msg-agent';
  typingMsg.id = 'chat-typing-indicator';
  typingMsg.innerHTML = `
    ${ICONS.assistant}
    <div class="msg-bubble" style="color: var(--text-muted); display: flex; align-items: center; gap: 8px;">
      <div class="spinner" style="width: 14px; height: 14px; border-width: 2px;"></div>
      <span>${useResearch ? 'Running adaptive research pipeline in sandbox...' : 'Analyzing dataset and formulating grounded answer...'}</span>
    </div>
  `;
  container.appendChild(typingMsg);
  container.scrollTop = container.scrollHeight;

  try {
    const res = await fetch(`${API_BASE}/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message,
        conversation_id: appState.conversationId,
        privacy_mode: appState.privacyMode,
        use_research: useResearch,
      }),
    });

    typingMsg.remove();

    if (res.ok) {
      const data = await res.json();
      renderAgentChatMessage(container, data);
    } else {
      const err = await res.json();
      renderErrorMessage(container, err.detail || 'Could not process chat request.');
    }
  } catch (err) {
    typingMsg.remove();
    console.error('Chat error:', err);
    renderErrorMessage(container, 'Failed to connect to AI analyst backend. Please try again.');
  }

  container.scrollTop = container.scrollHeight;
}

function renderAgentChatMessage(container, data) {
  const agentMsg = document.createElement('div');
  agentMsg.className = 'chat-msg msg-agent';

  let answerHtml = formatMarkdown(data.answer || 'Analysis complete.');

  if (data.columns && data.data && Array.isArray(data.data) && data.data.length > 0) {
    answerHtml += '<div class="chat-table-wrapper"><table class="data-table"><thead><tr>';
    data.columns.forEach(col => {
      answerHtml += `<th>${escapeHtml(col)}</th>`;
    });
    answerHtml += '</tr></thead><tbody>';
    data.data.slice(0, 10).forEach(row => {
      answerHtml += '<tr>';
      data.columns.forEach(col => {
        const val = row[col] !== undefined && row[col] !== null ? row[col] : '';
        answerHtml += `<td>${escapeHtml(String(val))}</td>`;
      });
      answerHtml += '</tr>';
    });
    answerHtml += '</tbody></table>';
    if (data.data.length > 10) {
      answerHtml += `<div style="font-size: 11px; color: var(--text-muted); padding: 6px 10px;">Showing top 10 of ${data.data.length} records.</div>`;
    }
    answerHtml += '</div>';
  }

  const detailsObj = data.analysis_details || {
    intent: data.intent || 'General Query',
    privacy_mode: data.privacy_mode || appState.privacyMode,
    task_understood: true,
    relevant_data_identified: true,
    analysis_executed: true,
    evidence_collected: true,
    result_validated: true,
    sql_query: data.sql || null,
  };

  const detailsJson = encodeURIComponent(JSON.stringify(detailsObj));
  agentMsg.innerHTML = `
    ${ICONS.assistant}
    <div class="msg-bubble">
      ${answerHtml}
      <button class="btn-details" onclick="openAnalysisDetails('${detailsJson}')">
        ${ICONS.details} View Execution Trace
      </button>
    </div>
  `;
  container.appendChild(agentMsg);
}

function renderErrorMessage(container, errorText) {
  const agentMsg = document.createElement('div');
  agentMsg.className = 'chat-msg msg-agent';
  agentMsg.innerHTML = `
    ${ICONS.assistant}
    <div class="msg-bubble" style="border: 1px solid rgba(239, 68, 68, 0.25); background: var(--bg-surface-elevated); padding: 12px 14px;">
      <p style="color: var(--status-danger); font-weight: 500;">Notice: ${escapeHtml(errorText)}</p>
      <p style="font-size: 12px; color: var(--text-muted); margin-top: 4px;">Try rephrasing your question or toggling Deep Research Mode.</p>
    </div>
  `;
  container.appendChild(agentMsg);
}

function clearChatHistory() {
  const container = document.getElementById('chat-messages-container');
  if (!container) return;
  container.innerHTML = `
    <div class="chat-msg msg-agent">
      ${ICONS.assistant}
      <div class="msg-bubble">
        <p><strong>Chat session cleared.</strong></p>
        <p>Ask any analytical question about your data to begin a new investigation.</p>
      </div>
    </div>
  `;
}

// ── Analysis Details Drawer ───────────────────────────────────────

function openAnalysisDetails(encodedDetails) {
  try {
    const details = JSON.parse(decodeURIComponent(encodedDetails));
    appState.lastAnalysisDetails = details;

    const drawer = document.getElementById('analysis-drawer');
    const backdrop = document.getElementById('analysis-drawer-backdrop');

    const intentTag = document.getElementById('drawer-intent-tag');
    const privTag = document.getElementById('drawer-privacy-tag');
    const valTag = document.getElementById('drawer-validation-tag');
    const taskDesc = document.getElementById('drawer-task-desc');
    const dataDesc = document.getElementById('drawer-data-desc');
    const execDesc = document.getElementById('drawer-exec-desc');
    const evDesc = document.getElementById('drawer-evidence-desc');

    const sqlContainer = document.getElementById('drawer-sql-container');
    const sqlCode = document.getElementById('drawer-sql-code');
    const pyContainer = document.getElementById('drawer-python-container');
    const pyCode = document.getElementById('drawer-python-code');
    const telContainer = document.getElementById('drawer-telemetry-container');
    const telContent = document.getElementById('drawer-telemetry-content');

    if (intentTag) intentTag.innerText = details.intent || 'Analytics Task';
    if (privTag) privTag.innerText = details.privacy_mode || appState.privacyMode;
    if (valTag) valTag.innerText = details.evidence_status || (details.result_validated ? 'VALID' : 'UNVERIFIED');
    if (taskDesc) taskDesc.innerText = `Intent classified as "${details.intent || 'query'}".`;
    if (dataDesc) dataDesc.innerText = `Privacy mode: ${details.privacy_mode || appState.privacyMode}. Schema mapped safely.`;

    if (details.sql_query) {
      if (sqlContainer) sqlContainer.style.display = 'block';
      if (sqlCode) sqlCode.innerText = details.sql_query;
      if (execDesc) execDesc.innerText = `Read-only SQLite execution (${details.row_count ?? 0} rows matched).`;
    } else {
      if (sqlContainer) sqlContainer.style.display = 'none';
    }

    if (details.python_code) {
      if (pyContainer) pyContainer.style.display = 'block';
      if (pyCode) pyCode.innerText = details.python_code;
      if (execDesc) execDesc.innerText = `Executed ${details.steps_executed || 1} sandboxed Python step(s).`;
    } else {
      if (pyContainer) pyContainer.style.display = 'none';
      if (!details.sql_query && execDesc) execDesc.innerText = 'Synthesized from computed EDA/ML pipeline outputs.';
    }

    const evCount = Array.isArray(details.evidence_items) ? details.evidence_items.length : 0;
    if (evDesc) {
      evDesc.innerText = evCount > 0
        ? `Extracted and validated ${evCount} traceable evidence item(s).`
        : 'Response grounded directly on computed execution outputs.';
    }

    const usage = details.resource_usage;
    if (usage && telContainer && telContent) {
      telContainer.style.display = 'block';
      telContent.innerHTML = `
        Model: <code>${escapeHtml(usage.model || 'Groq')}</code> ·
        LLM Calls: <strong>${usage.llm_calls ?? 0}</strong> ·
        Tokens: <strong>${usage.total_tokens ?? 0}</strong>
        (${usage.prompt_tokens ?? 0} in / ${usage.completion_tokens ?? 0} out) ·
        LLM Latency: <strong>${usage.total_llm_latency_ms ?? 0} ms</strong>
      `;
    } else if (telContainer) {
      telContainer.style.display = 'none';
    }

    if (drawer) drawer.classList.add('open');
    if (backdrop) backdrop.style.display = 'block';
  } catch (err) {
    console.error('Failed to open analysis details:', err);
  }
}

function closeAnalysisDrawer() {
  document.getElementById('analysis-drawer')?.classList.remove('open');
  const backdrop = document.getElementById('analysis-drawer-backdrop');
  if (backdrop) backdrop.style.display = 'none';
}

// ── Advanced Analytics Visualizations & Updates ───────────────────

function updateAdvancedDashboard(data) {
  if (!data) return;

  const eda = data.eda_results?.business_metrics || {};
  const prediction = data.prediction_results || {};

  // KPIs
  const revEl = document.getElementById('kpi-revenue');
  if (revEl) {
    revEl.innerText = eda.total_revenue !== undefined
      ? `₹${(eda.total_revenue / 1000000).toFixed(2)}M`
      : (data.schema_info?.num_rows !== undefined ? `${data.schema_info.num_rows.toLocaleString()} rows` : '—');
  }
  const aovEl = document.getElementById('kpi-aov');
  if (aovEl) {
    aovEl.innerText = eda.average_order_value !== undefined
      ? `₹${eda.average_order_value.toLocaleString('en-IN', { maximumFractionDigits: 0 })}`
      : '—';
  }
  const custEl = document.getElementById('kpi-customers');
  if (custEl) {
    custEl.innerText = eda.total_customers !== undefined
      ? `${eda.total_customers.toLocaleString()}`
      : (eda.total_orders !== undefined ? `${eda.total_orders.toLocaleString()}` : '—');
  }
  const churnEl = document.getElementById('kpi-churn');
  if (churnEl) {
    if (prediction.churn && !prediction.churn.error && prediction.churn.total_customers) {
      const churnRate = (prediction.churn.predicted_churned / prediction.churn.total_customers) * 100;
      churnEl.innerText = `${churnRate.toFixed(1)}%`;
    } else {
      churnEl.innerText = 'N/A';
    }
  }

  // Insights (supports string markdown or array)
  const insights = data.insight_results?.insights;
  const insContainer = document.getElementById('insights-container');
  if (insContainer) {
    if (Array.isArray(insights)) {
      insContainer.innerHTML = insights.map(i => `<div class="insight-item">${formatMarkdown(String(i))}</div>`).join('');
    } else if (typeof insights === 'string' && insights.trim()) {
      insContainer.innerHTML = `<div class="insight-item">${formatMarkdown(insights)}</div>`;
    } else {
      insContainer.innerHTML = '<div class="insight-item">No insights generated for this dataset.</div>';
    }
  }

  // Recommendations (supports string markdown or array)
  const recs = data.recommendation_results?.recommendations;
  const recContainer = document.getElementById('recommendations-container');
  if (recContainer) {
    if (Array.isArray(recs)) {
      recContainer.innerHTML = recs.map(r => `<div class="insight-item">${formatMarkdown(String(r))}</div>`).join('');
    } else if (typeof recs === 'string' && recs.trim()) {
      recContainer.innerHTML = `<div class="insight-item">${formatMarkdown(recs)}</div>`;
    } else {
      recContainer.innerHTML = '<div class="insight-item">No recommendations generated for this dataset.</div>';
    }
  }

  // Schema Table (fixed field names: dtype, null_count, unique_count, sample_values)
  const schemaTable = document.getElementById('dataset-schema-table');
  const cols = data.schema_info?.columns;
  if (schemaTable && Array.isArray(cols) && cols.length > 0) {
    let html = '<table class="data-table"><thead><tr><th>Column Name</th><th>Data Type</th><th>Nulls</th><th>Unique</th><th>Sample Values</th></tr></thead><tbody>';
    cols.forEach(c => {
      const sampleText = appState.privacyMode === 'STRICT'
        ? '[REDACTED_STRICT]'
        : (Array.isArray(c.sample_values) ? c.sample_values.join(', ') : '');
      html += `<tr>
        <td><strong>${escapeHtml(c.name || '')}</strong></td>
        <td><code>${escapeHtml(c.dtype || c.type || '')}</code></td>
        <td>${escapeHtml(String(c.null_count ?? 0))}</td>
        <td>${escapeHtml(String(c.unique_count ?? '—'))}</td>
        <td>${escapeHtml(sampleText)}</td>
      </tr>`;
    });
    html += '</tbody></table>';
    schemaTable.innerHTML = html;
  }

  // Dynamic Customer Explain Quick Buttons
  const quickCustRow = document.getElementById('quick-cust-buttons');
  if (quickCustRow) {
    const preds = prediction.churn?.predictions;
    if (Array.isArray(preds) && preds.length > 0) {
      quickCustRow.innerHTML = preds.slice(0, 4).map(p =>
        `<button class="chip" onclick="explainCustomer('${escapeHtml(p.customer_id)}')">${escapeHtml(p.customer_id)} (${(p.churn_probability * 100).toFixed(0)}%)</button>`
      ).join('');
    } else {
      quickCustRow.innerHTML = '<span style="font-size:12px; color:var(--text-muted);">Customer churn model is not available for this dataset schema.</span>';
    }
  }

  // Dynamic SQL Studio Presets from actual columns
  updateSqlPresetsFromSchema(cols || []);

  // Charts
  initOrUpdateForecastChart(data);
  initOrUpdateCategoryChart(data);
  if (appState.activeAdvTab === 'predictive') {
    initOrUpdateShapChart(data);
  }
}

function updateSqlPresetsFromSchema(cols) {
  const names = cols.map(c => c.name);
  const findCol = (cands) => names.find(n => cands.includes(n.toLowerCase().replace(/[_ ]/g, '')));
  const catCol = findCol(['productcategory', 'productline', 'category', 'region', 'country', 'status']);
  const revCol = findCol(['revenue', 'sales', 'totalamount', 'amount', 'price']);
  const custCol = findCol(['customerid', 'customername', 'clientid', 'userid']);

  const editor = document.getElementById('sql-editor');
  const chips = document.getElementById('sql-preset-chips');
  const presets = [{ label: 'Preview Rows', sql: 'SELECT * FROM transactions LIMIT 20;' }];
  if (catCol && revCol) {
    const q = `SELECT "${catCol}", COUNT(*) as orders, ROUND(SUM("${revCol}"), 2) as total FROM transactions GROUP BY "${catCol}" ORDER BY total DESC;`;
    presets.unshift({ label: `Total ${revCol} by ${catCol}`, sql: q });
    if (editor && editor.value.includes('SELECT * FROM transactions LIMIT 20')) editor.value = q;
  }
  if (custCol && revCol) {
    presets.push({
      label: `Top 10 ${custCol}`,
      sql: `SELECT "${custCol}", COUNT(*) as orders, ROUND(SUM("${revCol}"), 2) as total FROM transactions GROUP BY "${custCol}" ORDER BY total DESC LIMIT 10;`,
    });
  }
  if (chips) {
    chips.innerHTML = '<span style="font-size: 12px; color: var(--text-muted);">Presets:</span> ' +
      presets.map(p => `<button class="chip" onclick="setSqlPreset('${p.sql.replace(/'/g, "\\'")}')">${escapeHtml(p.label)}</button>`).join('');
  }
}

function initOrUpdateForecastChart(data) {
  const canvas = document.getElementById('revenueForecastChart');
  const emptyEl = document.getElementById('forecast-chart-empty');
  const badge = document.getElementById('forecast-trend-badge');
  if (!canvas) return;

  if (revenueChart) {
    revenueChart.destroy();
    revenueChart = null;
  }

  const forecastData = data.prediction_results?.forecast;
  if (!forecastData || forecastData.error || !Array.isArray(forecastData.forecast) || forecastData.forecast.length === 0) {
    canvas.style.display = 'none';
    if (emptyEl) {
      emptyEl.style.display = 'flex';
      emptyEl.innerText = forecastData?.error || 'Time-series forecast is not available for this dataset.';
    }
    if (badge) badge.innerText = 'Unavailable';
    return;
  }

  canvas.style.display = 'block';
  if (emptyEl) emptyEl.style.display = 'none';
  if (badge) {
    const trend = forecastData.summary?.trend || 'forecast';
    const order = forecastData.model_info?.order || 'ARIMA';
    badge.innerText = `${trend} · ${order}`;
  }

  const hist = Array.isArray(forecastData.historical) ? forecastData.historical : [];
  const fc = forecastData.forecast;

  const labels = hist.map(h => h.date).concat(fc.map(f => f.date));
  const histValues = hist.map(h => h.value).concat(new Array(fc.length).fill(null));
  const forecastValues = new Array(Math.max(0, hist.length - 1)).fill(null)
    .concat(hist.length > 0 ? [hist[hist.length - 1].value] : [])
    .concat(fc.map(f => f.value));

  const ctx = canvas.getContext('2d');
  revenueChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        {
          label: 'Historical Daily',
          data: histValues,
          borderColor: '#5577dc',
          backgroundColor: 'rgba(85, 119, 220, 0.08)',
          tension: 0.25,
          fill: true,
          pointRadius: 1.5,
        },
        {
          label: '90-Day Forecast',
          data: forecastValues,
          borderColor: '#38bdf8',
          borderDash: [4, 4],
          backgroundColor: 'rgba(56, 189, 248, 0.06)',
          tension: 0.25,
          fill: true,
          pointRadius: 1.5,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#9aa2b4', font: { family: 'Inter', size: 11 } } } },
      scales: {
        x: { grid: { color: 'rgba(255, 255, 255, 0.03)' }, ticks: { color: '#676e80', maxTicksLimit: 8, font: { size: 10 } } },
        y: { grid: { color: 'rgba(255, 255, 255, 0.03)' }, ticks: { color: '#676e80', font: { size: 10 } } },
      },
    },
  });
}

function initOrUpdateCategoryChart(data) {
  const canvas = document.getElementById('categoryRevenueChart');
  const emptyEl = document.getElementById('category-chart-empty');
  const titleEl = document.getElementById('category-chart-title');
  if (!canvas) return;

  if (categoryChart) {
    categoryChart.destroy();
    categoryChart = null;
  }

  let dist = data.eda_results?.business_metrics?.revenue_by_category || {};
  let chartTitle = 'Revenue Distribution by Category';

  if (Object.keys(dist).length === 0) {
    const colSums = data.eda_results?.column_summaries || {};
    const firstCat = Object.entries(colSums).find(([, v]) => v.type === 'categorical' && v.top_values);
    if (firstCat) {
      dist = firstCat[1].top_values;
      chartTitle = `Top Values: ${firstCat[0]}`;
    }
  }

  if (titleEl) titleEl.innerText = chartTitle;
  const labels = Object.keys(dist);
  const values = Object.values(dist);

  if (labels.length === 0) {
    canvas.style.display = 'none';
    if (emptyEl) {
      emptyEl.style.display = 'flex';
      emptyEl.innerText = 'No categorical breakdown available for this dataset.';
    }
    return;
  }

  canvas.style.display = 'block';
  if (emptyEl) emptyEl.style.display = 'none';

  const ctx = canvas.getContext('2d');
  categoryChart = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: labels.slice(0, 8),
      datasets: [{
        data: values.slice(0, 8),
        backgroundColor: ['#5577dc', '#38bdf8', '#34d399', '#fbbf24', '#f87171', '#a78bfa', '#fb923c', '#94a3b8'],
        borderColor: '#151820',
        borderWidth: 2,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: 'right', labels: { color: '#9aa2b4', font: { family: 'Inter', size: 11 } } } },
    },
  });
}

function initOrUpdateShapChart(data) {
  const canvas = document.getElementById('shapGlobalChart');
  const emptyEl = document.getElementById('shap-chart-empty');
  if (!canvas) return;

  if (shapChart) {
    shapChart.destroy();
    shapChart = null;
  }

  const shapObj = data.xai_results?.shap || {};
  const shapData = shapObj.global_importance || [];

  if (shapObj.error || shapData.length === 0) {
    canvas.style.display = 'none';
    if (emptyEl) {
      emptyEl.style.display = 'flex';
      emptyEl.innerText = shapObj.error || 'SHAP feature importance is not available for this dataset.';
    }
    return;
  }

  canvas.style.display = 'block';
  if (emptyEl) emptyEl.style.display = 'none';

  const ctx = canvas.getContext('2d');
  shapChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: shapData.map(s => s.feature),
      datasets: [{
        label: 'Mean |SHAP Contribution|',
        data: shapData.map(s => s.importance),
        backgroundColor: 'rgba(85, 119, 220, 0.85)',
        borderRadius: 3,
      }],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { grid: { color: 'rgba(255, 255, 255, 0.03)' }, ticks: { color: '#676e80', font: { size: 10 } } },
        y: { grid: { display: false }, ticks: { color: '#9aa2b4', font: { size: 11 } } },
      },
    },
  });
}

// ── Customer SHAP Explanation ─────────────────────────────────────

function explainCustomerInput() {
  const val = document.getElementById('customer-explain-input')?.value.trim();
  if (val) explainCustomer(val);
}

async function explainCustomer(customerId) {
  const cardBadge = document.getElementById('explain-cust-badge');
  const cardContent = document.getElementById('customer-explain-content');

  if (cardBadge) cardBadge.innerText = customerId;
  if (cardContent) cardContent.innerHTML = `<em>Calculating factor contributions for ${escapeHtml(customerId)}...</em>`;

  try {
    const res = await fetch(`${API_BASE}/explain`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ customer_id: customerId, conversation_id: appState.conversationId }),
    });

    if (res.ok) {
      const data = await res.json();
      const churnProb = (data.churn_probability * 100).toFixed(1);
      const factors = data.top_factors || [];

      if (cardContent) {
        cardContent.innerHTML = `
          <div style="margin-bottom: 8px;">
            <strong>Churn Probability:</strong> <span style="color: var(--status-danger); font-weight: 600;">${churnProb}%</span>
          </div>
          <div style="font-size: 12px; margin-bottom: 6px; color: var(--text-muted);">Key Risk Attribution Factors:</div>
          <ul style="padding-left: 18px; font-size: 12px; color: var(--text-secondary);">
            ${factors.map(f => `
              <li><strong>${escapeHtml(f.feature)}</strong> (val=${escapeHtml(String(f.feature_value))}): <span style="color: ${f.direction === 'increases churn' ? 'var(--status-danger)' : 'var(--status-success)'}">${f.contribution > 0 ? '+' : ''}${f.contribution.toFixed(4)} (${escapeHtml(f.direction)})</span></li>
            `).join('')}
          </ul>
        `;
      }
      return;
    } else {
      const err = await res.json();
      if (cardContent) {
        cardContent.innerHTML = `<div style="color: var(--text-muted); font-size: 12px;">${escapeHtml(err.detail || 'Customer explanation unavailable.')}</div>`;
      }
      return;
    }
  } catch (err) {
    console.warn('Customer explain API failed:', err);
  }

  if (cardContent) {
    cardContent.innerHTML = `<div style="color: var(--text-muted); font-size: 12px;">Could not fetch SHAP explanation for ${escapeHtml(customerId)}.</div>`;
  }
}

// ── SQL Studio & Privacy Controls ─────────────────────────────────

function setSqlPreset(query) {
  const editor = document.getElementById('sql-editor');
  if (editor) editor.value = query;
}

async function executeCustomSql() {
  const sql = document.getElementById('sql-editor')?.value.trim();
  const wrapper = document.getElementById('sql-result-wrapper');
  if (!sql || !wrapper) return;

  wrapper.innerHTML = `<div style="color: var(--text-muted); padding: 12px; font-size: 12px;">Executing read-only SQL on SQLite database...</div>`;

  try {
    const res = await fetch(`${API_BASE}/query`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sql, conversation_id: appState.conversationId }),
    });

    if (res.ok) {
      const data = await res.json();
      const rows = data.data || data.rows;
      if (data.columns && Array.isArray(rows)) {
        let html = '<table class="data-table"><thead><tr>';
        data.columns.forEach(c => html += `<th>${escapeHtml(c)}</th>`);
        html += '</tr></thead><tbody>';
        rows.forEach(r => {
          html += '<tr>';
          data.columns.forEach(c => html += `<td>${escapeHtml(String(r[c] ?? ''))}</td>`);
          html += '</tr>';
        });
        html += '</tbody></table>';
        wrapper.innerHTML = html;
        return;
      } else if (data.error || data.success === false) {
        wrapper.innerHTML = `<div style="color: var(--status-danger); font-size: 12px; padding: 12px;">Query Error: ${escapeHtml(data.error || 'Query failed')}</div>`;
        return;
      }
    }
  } catch (err) {
    console.error('SQL query error:', err);
  }

  wrapper.innerHTML = `<div style="color: var(--status-danger); font-size: 12px; padding: 12px;">Query execution failed. Make sure a dataset is loaded.</div>`;
}

async function changePrivacyMode(mode) {
  updatePrivacyUi(mode);
  try {
    const res = await fetch(`${API_BASE}/privacy`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode, conversation_id: appState.conversationId }),
    });
    if (res.ok && appState.loaded) {
      await fetchPipelineResults();
    }
  } catch (err) {
    console.error('Privacy mode update failed:', err);
  }
}

// ── Markdown Parser for Analytical Text ───────────────────────────

function escapeHtml(str) {
  if (typeof str !== 'string') return String(str ?? '');
  return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function formatMarkdown(text) {
  if (!text) return '';

  let html = escapeHtml(String(text));

  html = html.replace(/```([a-zA-Z]*)\n([\s\S]*?)```/g, (match, lang, code) => {
    return `<pre><code>${code.trim()}</code></pre>`;
  });
  html = html.replace(/`([^`]+)`/g, '<code>$1</code>');

  html = html.replace(/^### (.*$)/gim, '<h3 style="font-size: 14px; font-weight: 600; margin: 12px 0 6px;">$1</h3>');
  html = html.replace(/^## (.*$)/gim, '<h2 style="font-size: 15px; font-weight: 600; margin: 14px 0 8px;">$1</h2>');
  html = html.replace(/^# (.*$)/gim, '<h1 style="font-size: 16px; font-weight: 700; margin: 16px 0 8px;">$1</h1>');

  html = html.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
  html = html.replace(/\*(.*?)\*/g, '<em>$1</em>');

  // Simple pipe tables
  html = html.replace(/((?:^\|.*\|$\n?)+)/gm, (block) => {
    const lines = block.trim().split('\n').filter(l => l.trim());
    if (lines.length < 2 || !lines[1].includes('---')) return block;
    const parseRow = (r) => r.trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim());
    const headers = parseRow(lines[0]);
    const bodyRows = lines.slice(2).map(parseRow);
    let tbl = '<div class="chat-table-wrapper"><table class="data-table"><thead><tr>' +
      headers.map(h => `<th>${h}</th>`).join('') + '</tr></thead><tbody>';
    bodyRows.forEach(r => {
      tbl += '<tr>' + headers.map((_, i) => `<td>${r[i] ?? ''}</td>`).join('') + '</tr>';
    });
    tbl += '</tbody></table></div>';
    return tbl;
  });

  html = html.replace(/^\s*[\*\-]\s+(.*$)/gim, '<li>$1</li>');
  html = html.replace(/^\s*\d+\.\s+(.*$)/gim, '<li>$1</li>');
  html = html.replace(/(<li>.*<\/li>)/gim, '<ul>$1</ul>');
  html = html.replace(/<\/ul>\s*<ul>/gim, '');

  html = html.split('\n\n').map(p => {
    const trimmed = p.trim();
    if (!trimmed) return '';
    if (trimmed.startsWith('<h') || trimmed.startsWith('<pre') || trimmed.startsWith('<ul') || trimmed.startsWith('<div') || trimmed.startsWith('<table')) {
      return trimmed;
    }
    return `<p>${trimmed.replace(/\n/g, '<br>')}</p>`;
  }).join('');

  return html;
}
