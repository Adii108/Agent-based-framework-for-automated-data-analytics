"""Generate the complete End-Semester Major Project Technical Report PDF for AutoAnalytics.

Covers Problem Statement, Literature Review & Gap Analysis, Objectives & Requirements,
5-Layer System Architecture, 10-Stage Adaptive Workflow DAG, 7-Table SQLite ER Schema,
Tripartite Failure Handling, Module Methodology, Comparative Study against InfiAgent-DABench
(reusing verified metrics computed dynamically from eval_outputs & SQLite), Testing & Verification,
Limitations & Future Roadmap, and References.

Output:
  - docs/AutoAnalytics_End_Sem_Technical_Report.pdf
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.build_comparative_report import (
    CHROME_EXE,
    ROOT_DIR,
    fmt_p_katex,
    load_all_metrics,
    svg_difficulty_and_concepts,
    svg_overall_bars,
    svg_pareto_and_failures,
)

OUT_PDF = os.path.join(ROOT_DIR, "docs", "AutoAnalytics_End_Sem_Technical_Report.pdf")


def svg_platform_architecture() -> str:
    return """
<svg viewBox="0 0 860 390" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: 'Segoe UI', Arial, sans-serif;">
  <defs>
    <marker id="arrB" markerWidth="7" markerHeight="5" refX="6" refY="2.5" orient="auto">
      <polygon points="0 0, 7 2.5, 0 5" fill="#0f766e"/>
    </marker>
    <marker id="arrS" markerWidth="7" markerHeight="5" refX="6" refY="2.5" orient="auto">
      <polygon points="0 0, 7 2.5, 0 5" fill="#475569"/>
    </marker>
  </defs>

  <!-- Layer 1: Presentation UI -->
  <rect x="10" y="8" width="840" height="66" rx="7" fill="#f0fdfa" stroke="#5eead4" stroke-width="1.3"/>
  <text x="22" y="25" font-size="9.5" font-weight="800" fill="#115e59">LAYER 1: THREE-PANEL DATA SCIENCE STUDIO UI (frontend/index.html · app.js · Chart.js 4.4.4)</text>
  <rect x="24" y="32" width="248" height="34" rx="5" fill="#ffffff" stroke="#99f6e4"/>
  <text x="148" y="47" text-anchor="middle" font-size="9" font-weight="700" fill="#0f172a">Left: Adaptive Roadmap &amp; HITL</text>
  <text x="148" y="59" text-anchor="middle" font-size="8" fill="#475569">Dynamic steps · STALE badges · Confirm gates</text>
  <rect x="286" y="32" width="286" height="34" rx="5" fill="#ffffff" stroke="#99f6e4"/>
  <text x="429" y="47" text-anchor="middle" font-size="9" font-weight="700" fill="#0f172a">Center: 10-Section Stage Canvas (A–J)</text>
  <text x="429" y="59" text-anchor="middle" font-size="8" fill="#475569">What/Why · Config · Run · Compare · Charts</text>
  <rect x="586" y="32" width="250" height="34" rx="5" fill="#ffffff" stroke="#99f6e4"/>
  <text x="711" y="47" text-anchor="middle" font-size="9" font-weight="700" fill="#0f172a">Right: Grounded AI Analyst</text>
  <text x="711" y="59" text-anchor="middle" font-size="8" fill="#475569">Evidence tags · Proposed backend actions</text>

  <line x1="430" y1="74" x2="430" y2="90" stroke="#0f766e" stroke-width="1.6" marker-end="url(#arrB)"/>

  <!-- Layer 2: API & Async Jobs -->
  <rect x="10" y="92" width="840" height="58" rx="7" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="22" y="109" font-size="9.5" font-weight="800" fill="#0f172a">LAYER 2: FASTAPI APPLICATION &amp; REST ORCHESTRATION (backend/main.py · backend/platform_api.py)</text>
  <rect x="24" y="116" width="195" height="27" rx="4" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="121" y="133" text-anchor="middle" font-size="8.4" font-weight="600" fill="#334155">/api/workspaces · Privacy Toggle</text>
  <rect x="228" y="116" width="195" height="27" rx="4" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="325" y="133" text-anchor="middle" font-size="8.4" font-weight="600" fill="#334155">/stages/{id}/run · inspect · compare</text>
  <rect x="432" y="116" width="205" height="27" rx="4" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="534" y="133" text-anchor="middle" font-size="8.4" font-weight="600" fill="#334155">/experiments/run · BackgroundTasks</text>
  <rect x="646" y="116" width="190" height="27" rx="4" fill="#ffffff" stroke="#cbd5e1"/>
  <text x="741" y="133" text-anchor="middle" font-size="8.4" font-weight="600" fill="#334155">/explainability · /benchmark (CLI)</text>

  <line x1="430" y1="150" x2="430" y2="166" stroke="#0f766e" stroke-width="1.6" marker-end="url(#arrB)"/>

  <!-- Layer 3: Orchestration & Analytical Engines -->
  <rect x="10" y="168" width="840" height="72" rx="7" fill="#eff6ff" stroke="#bfdbfe" stroke-width="1.2"/>
  <text x="22" y="185" font-size="9.5" font-weight="800" fill="#1e3a8a">LAYER 3: LANGGRAPH WORKFLOW ORCHESTRATOR &amp; MODULAR ENGINES (backend/workflow/ · backend/engines/)</text>
  <rect x="24" y="193" width="152" height="39" rx="5" fill="#ffffff" stroke="#93c5fd"/>
  <text x="100" y="209" text-anchor="middle" font-size="8.6" font-weight="700" fill="#1e40af">WorkflowOrchestrator</text>
  <text x="100" y="222" text-anchor="middle" font-size="7.7" fill="#475569">DAG · HITL · Stale Inval.</text>
  <rect x="184" y="193" width="156" height="39" rx="5" fill="#ffffff" stroke="#93c5fd"/>
  <text x="262" y="209" text-anchor="middle" font-size="8.6" font-weight="700" fill="#1e40af">Profile &amp; Prep Engines</text>
  <text x="262" y="222" text-anchor="middle" font-size="7.7" fill="#475569">v1_raw · Impute · Features</text>
  <rect x="348" y="193" width="164" height="39" rx="5" fill="#ffffff" stroke="#93c5fd"/>
  <text x="430" y="209" text-anchor="middle" font-size="8.6" font-weight="700" fill="#1e40af">Leak-Free ML Engine</text>
  <text x="430" y="222" text-anchor="middle" font-size="7.7" fill="#475569">ColumnTransformer · K-CV</text>
  <rect x="520" y="193" width="158" height="39" rx="5" fill="#ffffff" stroke="#93c5fd"/>
  <text x="599" y="209" text-anchor="middle" font-size="8.6" font-weight="700" fill="#1e40af">SHAP &amp; Evaluation</text>
  <text x="599" y="222" text-anchor="middle" font-size="7.7" fill="#475569">Tree/Linear/Kernel · Cohorts</text>
  <rect x="686" y="193" width="150" height="39" rx="5" fill="#ffffff" stroke="#93c5fd"/>
  <text x="761" y="209" text-anchor="middle" font-size="8.6" font-weight="700" fill="#1e40af">Evidence &amp; Benchmark</text>
  <text x="761" y="222" text-anchor="middle" font-size="7.7" fill="#475569">Validator · DAEval Harness</text>

  <line x1="250" y1="240" x2="250" y2="256" stroke="#475569" stroke-width="1.4" marker-end="url(#arrS)"/>
  <line x1="610" y1="240" x2="610" y2="256" stroke="#475569" stroke-width="1.4" marker-end="url(#arrS)"/>

  <!-- Layer 4: Privacy, Security & LLM -->
  <rect x="10" y="258" width="840" height="58" rx="7" fill="#fffbeb" stroke="#fcd34d" stroke-width="1.2"/>
  <text x="22" y="275" font-size="9.5" font-weight="800" fill="#92400e">LAYER 4: PRIVACY BOUNDARY, AST SANDBOX SECURITY &amp; MULTI-MODEL LLM ROUTER</text>
  <rect x="24" y="282" width="256" height="27" rx="4" fill="#ffffff" stroke="#fbbf24"/>
  <text x="152" y="299" text-anchor="middle" font-size="8.3" font-weight="600" fill="#78350f">Privacy Gate (STRICT/STANDARD/FULL) + PII Mask</text>
  <rect x="292" y="282" width="276" height="27" rx="4" fill="#ffffff" stroke="#fbbf24"/>
  <text x="430" y="299" text-anchor="middle" font-size="8.3" font-weight="600" fill="#78350f">CodeSecurityValidator AST + 20s Subprocess Sandbox</text>
  <rect x="580" y="282" width="256" height="27" rx="4" fill="#ffffff" stroke="#fbbf24"/>
  <text x="708" y="299" text-anchor="middle" font-size="8.3" font-weight="600" fill="#78350f">Groq 8k-TPM Pool (qwen3.8-27b · gpt-oss-120b)</text>

  <line x1="430" y1="316" x2="430" y2="332" stroke="#475569" stroke-width="1.4" marker-end="url(#arrS)"/>

  <!-- Layer 5: Persistence -->
  <rect x="10" y="334" width="840" height="48" rx="7" fill="#f1f5f9" stroke="#94a3b8" stroke-width="1.2"/>
  <text x="22" y="351" font-size="9.5" font-weight="800" fill="#1e293b">LAYER 5: PERSISTENCE &amp; VERSIONED ARTIFACTS (PlatformStore SQLite WAL + Pickle Snapshots)</text>
  <text x="430" y="370" text-anchor="middle" font-size="8.5" fill="#334155">7 Relational Tables (workspaces · dataset_versions · stage_executions · experiments · chat_messages · jobs · benchmark_runs) + data/datasets/*.pkl + data/experiments/*.pkl</text>
</svg>
"""


def svg_adaptive_workflow_dag() -> str:
    return """
<svg viewBox="0 0 860 245" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: 'Segoe UI', Arial, sans-serif;">
  <defs>
    <marker id="arrD" markerWidth="7" markerHeight="5" refX="6" refY="2.5" orient="auto">
      <polygon points="0 0, 7 2.5, 0 5" fill="#0f766e"/>
    </marker>
    <marker id="arrOrange" markerWidth="7" markerHeight="5" refX="6" refY="2.5" orient="auto">
      <polygon points="0 0, 7 2.5, 0 5" fill="#d97706"/>
    </marker>
    <marker id="arrRedDash" markerWidth="7" markerHeight="5" refX="6" refY="2.5" orient="auto">
      <polygon points="0 0, 7 2.5, 0 5" fill="#dc2626"/>
    </marker>
  </defs>

  <rect x="6" y="6" width="848" height="232" rx="8" fill="#fafaf9" stroke="#cbd5e1"/>

  <!-- Upload -->
  <rect x="20" y="88" width="94" height="44" rx="6" fill="#0f766e" stroke="#115e59"/>
  <text x="67" y="107" text-anchor="middle" font-size="8.8" font-weight="700" fill="#ffffff">1. Dataset</text>
  <text x="67" y="120" text-anchor="middle" font-size="8" fill="#ccfbf1">Upload (v1_raw)</text>

  <line x1="114" y1="102" x2="142" y2="66" stroke="#0f766e" stroke-width="1.4" marker-end="url(#arrD)"/>
  <line x1="114" y1="118" x2="142" y2="152" stroke="#0f766e" stroke-width="1.4" marker-end="url(#arrD)"/>

  <!-- Identification + Profiling -->
  <rect x="145" y="42" width="114" height="44" rx="6" fill="#ffffff" stroke="#0d9488"/>
  <text x="202" y="61" text-anchor="middle" font-size="8.5" font-weight="700" fill="#134e4a">2a. Identification</text>
  <text x="202" y="74" text-anchor="middle" font-size="7.6" fill="#475569">Domain &amp; Privacy Gate</text>

  <rect x="145" y="132" width="114" height="44" rx="6" fill="#ffffff" stroke="#0d9488"/>
  <text x="202" y="151" text-anchor="middle" font-size="8.5" font-weight="700" fill="#134e4a">2b. Data Profiling</text>
  <text x="202" y="164" text-anchor="middle" font-size="7.6" fill="#475569">IQR, Nulls, Corr</text>

  <line x1="259" y1="64" x2="286" y2="100" stroke="#0f766e" stroke-width="1.4" marker-end="url(#arrD)"/>
  <line x1="259" y1="154" x2="286" y2="118" stroke="#0f766e" stroke-width="1.4" marker-end="url(#arrD)"/>

  <!-- Problem Formulation [HITL] -->
  <rect x="289" y="84" width="116" height="50" rx="6" fill="#fef3c7" stroke="#d97706" stroke-width="1.5"/>
  <text x="347" y="102" text-anchor="middle" font-size="8.5" font-weight="700" fill="#92400e">3. Formulation</text>
  <text x="347" y="114" text-anchor="middle" font-size="7.7" font-weight="700" fill="#b45309">[HITL GATE]</text>
  <text x="347" y="126" text-anchor="middle" font-size="7.3" fill="#78350f">Adapts task DAG</text>

  <!-- Branch 1: Descriptive shortcut -->
  <path d="M 347 84 L 347 28 L 765 28 L 765 84" fill="none" stroke="#d97706" stroke-width="1.3" stroke-dasharray="4,3" marker-end="url(#arrOrange)"/>
  <text x="556" y="23" text-anchor="middle" font-size="8" font-weight="700" fill="#b45309">Descriptive Track (Preprocess &rarr; EDA &rarr; Report directly; skips ML stages)</text>

  <!-- Branch 2: Main Analytical & ML Chain -->
  <line x1="405" y1="109" x2="424" y2="109" stroke="#0f766e" stroke-width="1.4" marker-end="url(#arrD)"/>

  <rect x="427" y="86" width="84" height="46" rx="5" fill="#ffffff" stroke="#0d9488"/>
  <text x="469" y="103" text-anchor="middle" font-size="8.1" font-weight="700" fill="#134e4a">4. Prep / EDA</text>
  <text x="469" y="115" text-anchor="middle" font-size="7.4" fill="#475569">v2_prep [HITL]</text>
  <text x="469" y="125" text-anchor="middle" font-size="7.4" fill="#475569">+ Feature Eng.</text>

  <line x1="511" y1="109" x2="528" y2="109" stroke="#0f766e" stroke-width="1.4" marker-end="url(#arrD)"/>

  <rect x="531" y="86" width="88" height="46" rx="5" fill="#fef3c7" stroke="#d97706" stroke-width="1.4"/>
  <text x="575" y="103" text-anchor="middle" font-size="8.1" font-weight="700" fill="#92400e">5. Algo Select</text>
  <text x="575" y="115" text-anchor="middle" font-size="7.4" font-weight="700" fill="#b45309">[HITL] + Train</text>
  <text x="575" y="125" text-anchor="middle" font-size="7.4" fill="#78350f">Train-only CV</text>

  <line x1="619" y1="109" x2="636" y2="109" stroke="#0f766e" stroke-width="1.4" marker-end="url(#arrD)"/>

  <rect x="639" y="86" width="84" height="46" rx="5" fill="#ffffff" stroke="#0d9488"/>
  <text x="681" y="103" text-anchor="middle" font-size="8.1" font-weight="700" fill="#134e4a">6. Eval &amp; XAI</text>
  <text x="681" y="115" text-anchor="middle" font-size="7.4" fill="#475569">Gap Flags</text>
  <text x="681" y="125" text-anchor="middle" font-size="7.4" fill="#475569">SHAP Cohorts</text>

  <line x1="723" y1="109" x2="738" y2="109" stroke="#0f766e" stroke-width="1.4" marker-end="url(#arrD)"/>

  <rect x="741" y="86" width="96" height="46" rx="5" fill="#0f766e" stroke="#115e59"/>
  <text x="789" y="105" text-anchor="middle" font-size="8.4" font-weight="700" fill="#ffffff">7. Final Report</text>
  <text x="789" y="118" text-anchor="middle" font-size="7.4" fill="#ccfbf1">Evidence Audited</text>

  <!-- Downstream Stale Propagation Loop -->
  <path d="M 469 132 L 469 196 L 789 196 L 789 136" fill="none" stroke="#dc2626" stroke-width="1.3" stroke-dasharray="4,3" marker-end="url(#arrRedDash)"/>
  <rect x="520" y="185" width="226" height="20" rx="4" fill="#fef2f2" stroke="#fca5a5"/>
  <text x="633" y="198" text-anchor="middle" font-size="7.9" font-weight="700" fill="#991b1b">Upstream Edit / Version Switch Marks Downstream STALE</text>
</svg>
"""


def svg_database_er() -> str:
    return """
<svg viewBox="0 0 860 218" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: 'Segoe UI', Arial, sans-serif;">
  <rect x="6" y="6" width="848" height="206" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>

  <!-- Central workspaces -->
  <rect x="26" y="54" width="170" height="106" rx="6" fill="#ffffff" stroke="#0f766e" stroke-width="1.6"/>
  <rect x="26" y="54" width="170" height="22" rx="5" fill="#0f766e"/>
  <text x="111" y="69" text-anchor="middle" font-size="9" font-weight="700" fill="#ffffff">workspaces (PK: id)</text>
  <text x="34" y="89" font-size="7.8" fill="#334155">&bull; name, privacy_mode</text>
  <text x="34" y="102" font-size="7.8" fill="#334155">&bull; active_dataset_id</text>
  <text x="34" y="115" font-size="7.8" fill="#334155">&bull; active_version_id</text>
  <text x="34" y="128" font-size="7.8" fill="#334155">&bull; task_type, target_column</text>
  <text x="34" y="141" font-size="7.8" fill="#334155">&bull; workflow_json, pending_hitl</text>

  <!-- Lines from workspaces to child tables -->
  <line x1="196" y1="74" x2="248" y2="42" stroke="#475569" stroke-width="1.2"/>
  <line x1="196" y1="95" x2="248" y2="108" stroke="#475569" stroke-width="1.2"/>
  <line x1="196" y1="118" x2="248" y2="170" stroke="#475569" stroke-width="1.2"/>

  <!-- dataset_versions -->
  <rect x="248" y="16" width="192" height="58" rx="5" fill="#ffffff" stroke="#94a3b8"/>
  <text x="344" y="31" text-anchor="middle" font-size="8.4" font-weight="700" fill="#0f172a">dataset_versions (FK: workspace_id)</text>
  <text x="256" y="45" font-size="7.5" fill="#475569">id, parent_version_id, version_tag (v1_raw)</text>
  <text x="256" y="57" font-size="7.5" fill="#475569">file_path, row_count, config_json, profile_json</text>

  <!-- stage_executions -->
  <rect x="248" y="82" width="192" height="58" rx="5" fill="#ffffff" stroke="#94a3b8"/>
  <text x="344" y="97" text-anchor="middle" font-size="8.4" font-weight="700" fill="#0f172a">stage_executions (FK: workspace_id)</text>
  <text x="256" y="111" font-size="7.5" fill="#475569">stage_id, status, stale, stale_reason</text>
  <text x="256" y="123" font-size="7.5" fill="#475569">config_json, outputs_json, comparison_json</text>

  <!-- experiments -->
  <rect x="248" y="148" width="192" height="54" rx="5" fill="#ffffff" stroke="#94a3b8"/>
  <text x="344" y="163" text-anchor="middle" font-size="8.4" font-weight="700" fill="#0f172a">experiments (FK: workspace_id, ver)</text>
  <text x="256" y="177" font-size="7.5" fill="#475569">algorithm, seed, cv_folds, hyperparams_json</text>
  <text x="256" y="189" font-size="7.5" fill="#475569">train/val/cv_metrics_json, artifact_path</text>

  <!-- Right column tables -->
  <rect x="478" y="16" width="178" height="58" rx="5" fill="#ffffff" stroke="#94a3b8"/>
  <text x="567" y="31" text-anchor="middle" font-size="8.4" font-weight="700" fill="#0f172a">chat_messages (FK: ws_id)</text>
  <text x="486" y="45" font-size="7.5" fill="#475569">role, content, stage_context</text>
  <text x="486" y="57" font-size="7.5" fill="#475569">metadata_json (evidence &amp; actions)</text>

  <rect x="478" y="82" width="178" height="58" rx="5" fill="#ffffff" stroke="#94a3b8"/>
  <text x="567" y="97" text-anchor="middle" font-size="8.4" font-weight="700" fill="#0f172a">jobs (Async Queue)</text>
  <text x="486" y="111" font-size="7.5" fill="#475569">workspace_id, job_type, status</text>
  <text x="486" y="123" font-size="7.5" fill="#475569">progress (0..1), result_json, error</text>

  <rect x="478" y="148" width="356" height="54" rx="5" fill="#fefce8" stroke="#ca8a04"/>
  <text x="656" y="163" text-anchor="middle" font-size="8.4" font-weight="700" fill="#854d0e">benchmark_runs (Isolated Research Evaluation Ledger)</text>
  <text x="486" y="177" font-size="7.5" fill="#713f12">run_name, baseline_name, model_name, privacy_mode, total_questions</text>
  <text x="486" y="189" font-size="7.5" fill="#713f12">metrics_json (ABQ/PSAQ/UASQ/System), results_json (per-question traces)</text>

  <!-- Right box summary -->
  <rect x="670" y="16" width="164" height="124" rx="6" fill="#f0fdfa" stroke="#5eead4"/>
  <text x="752" y="34" text-anchor="middle" font-size="8.6" font-weight="700" fill="#115e59">Concurrency &amp; Safety</text>
  <text x="680" y="52" font-size="7.6" fill="#134e4a">&bull; PRAGMA journal_mode=WAL</text>
  <text x="680" y="67" font-size="7.6" fill="#134e4a">&bull; PRAGMA foreign_keys=ON</text>
  <text x="680" y="82" font-size="7.6" fill="#134e4a">&bull; threading.RLock() guard</text>
  <text x="680" y="97" font-size="7.6" fill="#134e4a">&bull; ON DELETE CASCADE</text>
  <text x="680" y="112" font-size="7.6" fill="#134e4a">&bull; 30s Busy Timeout</text>
  <text x="680" y="127" font-size="7.6" fill="#134e4a">&bull; Immutable Pickle Lineage</text>
</svg>
"""


def svg_tripartite_repair() -> str:
    return """
<svg viewBox="0 0 860 175" width="100%" xmlns="http://www.w3.org/2000/svg" style="font-family: 'Segoe UI', Arial, sans-serif;">
  <defs>
    <marker id="aT" markerWidth="7" markerHeight="5" refX="6" refY="2.5" orient="auto">
      <polygon points="0 0, 7 2.5, 0 5" fill="#0f766e"/>
    </marker>
    <marker id="aR" markerWidth="7" markerHeight="5" refX="6" refY="2.5" orient="auto">
      <polygon points="0 0, 7 2.5, 0 5" fill="#b91c1c"/>
    </marker>
    <marker id="aO" markerWidth="7" markerHeight="5" refX="6" refY="2.5" orient="auto">
      <polygon points="0 0, 7 2.5, 0 5" fill="#d97706"/>
    </marker>
  </defs>
  <rect x="6" y="6" width="848" height="162" rx="7" fill="#fafaf9" stroke="#cbd5e1"/>

  <rect x="20" y="34" width="134" height="54" rx="5" fill="#ffffff" stroke="#0f766e" stroke-width="1.3"/>
  <text x="87" y="54" text-anchor="middle" font-size="8.6" font-weight="700" fill="#134e4a">Code Generator</text>
  <text x="87" y="68" text-anchor="middle" font-size="7.5" fill="#475569">SystemMessage + Schema</text>
  <text x="87" y="80" text-anchor="middle" font-size="7.5" fill="#0f766e">(Zero raw rows)</text>

  <line x1="154" y1="61" x2="176" y2="61" stroke="#0f766e" stroke-width="1.4" marker-end="url(#aT)"/>

  <rect x="179" y="34" width="150" height="54" rx="5" fill="#ffffff" stroke="#0f766e" stroke-width="1.3"/>
  <text x="254" y="54" text-anchor="middle" font-size="8.6" font-weight="700" fill="#134e4a">AST &amp; 20s Sandbox</text>
  <text x="254" y="68" text-anchor="middle" font-size="7.5" fill="#475569">CodeSecurityValidator</text>
  <text x="254" y="80" text-anchor="middle" font-size="7.5" fill="#475569">Isolated Subprocess</text>

  <line x1="329" y1="61" x2="352" y2="61" stroke="#0f766e" stroke-width="1.4" marker-end="url(#aT)"/>

  <rect x="355" y="34" width="152" height="54" rx="5" fill="#fffbeb" stroke="#d97706" stroke-width="1.3"/>
  <text x="431" y="53" text-anchor="middle" font-size="8.6" font-weight="700" fill="#92400e">Execution Inspector</text>
  <text x="431" y="67" text-anchor="middle" font-size="7.4" fill="#78350f">Classifies outcome into</text>
  <text x="431" y="79" text-anchor="middle" font-size="7.4" fill="#b45309">CODE / ANALYSIS / SUCCESS</text>

  <line x1="507" y1="61" x2="532" y2="61" stroke="#0f766e" stroke-width="1.4" marker-end="url(#aT)"/>

  <rect x="535" y="34" width="150" height="54" rx="5" fill="#ffffff" stroke="#0f766e" stroke-width="1.3"/>
  <text x="610" y="53" text-anchor="middle" font-size="8.6" font-weight="700" fill="#134e4a">Evidence Validator</text>
  <text x="610" y="67" text-anchor="middle" font-size="7.4" fill="#475569">verify_narrative_numbers()</text>
  <text x="610" y="79" text-anchor="middle" font-size="7.4" fill="#475569">Numeric Tol = 2% Pool Check</text>

  <line x1="685" y1="61" x2="708" y2="61" stroke="#0f766e" stroke-width="1.4" marker-end="url(#aT)"/>

  <rect x="711" y="34" width="128" height="54" rx="5" fill="#0f766e" stroke="#115e59"/>
  <text x="775" y="53" text-anchor="middle" font-size="8.6" font-weight="700" fill="#ffffff">Verified Output</text>
  <text x="775" y="67" text-anchor="middle" font-size="7.5" fill="#ccfbf1">Grounded Report /</text>
  <text x="775" y="79" text-anchor="middle" font-size="7.5" fill="#ccfbf1">@key[value] Synth</text>

  <!-- Loop 1: Code Repair -->
  <path d="M 412 88 L 412 124 L 87 124 L 87 92" fill="none" stroke="#b91c1c" stroke-width="1.3" stroke-dasharray="4,3" marker-end="url(#aR)"/>
  <text x="250" y="119" text-anchor="middle" font-size="7.7" font-weight="700" fill="#991b1b">CODE_ERROR &rarr; Targeted Traceback Code Repair (56.5% recovery on DAEval)</text>

  <!-- Loop 2: Adaptive Replan / Insufficient Evidence -->
  <path d="M 610 88 L 610 150 L 87 150 L 87 92" fill="none" stroke="#d97706" stroke-width="1.3" stroke-dasharray="4,3" marker-end="url(#aO)"/>
  <text x="360" y="145" text-anchor="middle" font-size="7.7" font-weight="700" fill="#b45309">ANALYSIS_ERROR / INSUFFICIENT_EVIDENCE &rarr; Adaptive Replanner (Revises method/hypothesis)</text>
</svg>
"""


def build_html(d: dict[str, Any]) -> str:
    a_simp = d["arms"]["simple_llm"]
    a_infi = d["arms"]["infiagent_official"]
    a_auto = d["arms"]["autoanalytics"]
    t_ai = d["tests"]["auto_vs_infi"]
    t_as = d["tests"]["auto_vs_simple"]
    sg = d["subgroup"]
    diff_ai_pp = a_auto["abq_pct"] - a_infi["abq_pct"]
    lat_speedup = a_infi["lat_mean"] / a_auto["lat_mean"]
    tok_ratio = a_infi["tok_per_pass"] / a_auto["tok_per_pass"]

    k_tol = r"$10^{-6}$"
    k_ot2 = r"$O(T^2)$"
    k_abq_eq = (
        r"$$\mathrm{ABQ} = \frac{1}{N}\sum_{i=1}^{N}\mathbb{I}\!\left(\prod_{j=1}^{m_i} c_{i,j} = 1\right), \qquad "
        r"\mathrm{PSAQ} = \frac{1}{N}\sum_{i=1}^{N}\frac{1}{m_i}\sum_{j=1}^{m_i} c_{i,j}, \qquad "
        r"\mathrm{UASQ} = \frac{\sum_{i=1}^{N}\sum_{j=1}^{m_i} c_{i,j}}{\sum_{i=1}^{N} m_i}$$"
    )
    k_shap = r"$$\phi_0 + \sum_{k=1}^{M} \phi_k(x) = f(x)$$"

    n15_rows = []
    name_map = {
        "study_simple_llm_n15": "Simple LLM (Schema-Only)",
        "study_react_tool_n15": "ReAct Tool-Calling (STRICT)",
        "study_autoanalytics_strict_n15": "AutoAnalytics Modular Agent",
        "study_autoanalytics_standard_n15": "AutoAnalytics Privacy Ablation",
        "study_infiagent_official_n15": "InfiAgent Official (DA-Agent)",
    }
    for r in d["n15_runs"]:
        off = r["off"]
        sysm = r["sys"]
        hl = ' class="hl-row"' if r["run_name"] == "study_autoanalytics_strict_n15" else ""
        n15_rows.append(
            f"<tr{hl}>"
            f"<td><strong>{name_map.get(r['run_name'], r['run_name'])}</strong></td>"
            f"<td><span class='badge badge-{r['privacy'].lower()}'>{r['privacy']}</span></td>"
            f"<td class='num'><strong>{off['ABQ']*100:.2f}%</strong></td>"
            f"<td class='num'>{off['PASQ']*100:.2f}%</td>"
            f"<td class='num'>{off['UASQ']*100:.2f}%</td>"
            f"<td class='num'>{off['ge_2_concepts_abq']*100:.2f}%</td>"
            f"<td class='num'>{sysm['execution_success_rate']*100:.1f}%</td>"
            f"<td class='num'>{sysm['avg_latency_sec']:.2f}s</td>"
            f"</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>AutoAnalytics — End-Semester Technical Project Report</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/contrib/auto-render.min.js"
  onload="renderMathInElement(document.body, {{delimiters:[{{left:'$$',right:'$$',display:true}},{{left:'$',right:'$',display:false}}]}});"></script>
<style>
  @page {{
    size: A4;
    margin: 15mm 14mm 16mm 14mm;
    @bottom-left {{ content: "AutoAnalytics — End-Semester Technical Project Report (UPES Dehradun)"; font-size: 7.5pt; color: #64748b; }}
    @bottom-right {{ content: "Page " counter(page) " of " counter(pages); font-size: 7.5pt; color: #64748b; }}
  }}
  @page :first {{
    @bottom-left {{ content: none; }}
    @bottom-right {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, Arial, sans-serif;
    font-size: 9.3pt;
    line-height: 1.48;
    color: #1e293b;
    margin: 0;
    padding: 0;
  }}

  /* Cover Page */
  .cover-page {{
    page-break-after: always;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 252mm;
    border-top: 6px solid #0f766e;
    border-bottom: 4px solid #0f172a;
    padding: 18px 4px 14px 4px;
  }}
  .cover-badge {{
    display: inline-block;
    background: #f0fdfa;
    border: 1px solid #5eead4;
    color: #115e59;
    font-size: 8pt;
    font-weight: 800;
    letter-spacing: 0.08em;
    padding: 4px 10px;
    border-radius: 4px;
    text-transform: uppercase;
  }}
  .cover-hero {{ margin-top: 26px; }}
  .cover-title {{
    font-size: 24pt;
    line-height: 1.18;
    font-weight: 800;
    color: #0f172a;
    margin: 12px 0 10px 0;
  }}
  .cover-sub {{
    font-size: 11.4pt;
    color: #475569;
    line-height: 1.42;
    margin: 0 0 18px 0;
  }}
  .cover-abstract {{
    background: #f8fafc;
    border-left: 4px solid #0f766e;
    padding: 12px 15px;
    border-radius: 0 6px 6px 0;
    font-size: 9.1pt;
    line-height: 1.48;
    margin: 14px 0;
  }}
  .cover-kpis {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin: 14px 0;
  }}
  .kpi-box {{
    background: #f0fdfa;
    border: 1px solid #99f6e4;
    border-radius: 6px;
    padding: 9px 10px;
  }}
  .kpi-v {{ font-size: 13.5pt; font-weight: 800; color: #0f766e; }}
  .kpi-l {{ font-size: 7.5pt; font-weight: 700; color: #134e4a; text-transform: uppercase; margin-top: 2px; }}
  .kpi-s {{ font-size: 7.3pt; color: #475569; margin-top: 2px; }}
  .cover-meta {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 11px 13px;
    font-size: 8.5pt;
  }}
  .meta-lbl {{ font-size: 7.2pt; font-weight: 800; color: #0f766e; text-transform: uppercase; letter-spacing: 0.05em; }}
  .meta-val {{ font-weight: 700; color: #0f172a; margin-top: 2px; }}

  /* Headings & Prose */
  h1.ch-title {{
    font-size: 14pt;
    font-weight: 800;
    color: #0f172a;
    border-bottom: 2px solid #0f766e;
    padding-bottom: 4px;
    margin: 16px 0 8px 0;
    page-break-after: avoid;
  }}
  h2 {{
    font-size: 11pt;
    font-weight: 700;
    color: #115e59;
    margin: 11px 0 5px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 9.7pt;
    font-weight: 700;
    color: #334155;
    margin: 8px 0 4px 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 7px 0; text-align: justify; }}
  ul, ol {{ margin: 4px 0 8px 0; padding-left: 19px; }}
  li {{ margin-bottom: 3.5px; text-align: justify; }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.1pt;
    background: #f1f5f9;
    padding: 1px 3.5px;
    border-radius: 3px;
    color: #0f172a;
  }}

  /* TOC */
  .toc-box {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 10px 14px;
    margin-bottom: 14px;
    break-inside: avoid;
  }}
  .toc-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 5px 18px;
    font-size: 8.5pt;
  }}
  .toc-item {{ border-bottom: 1px dotted #cbd5e1; padding: 2px 0; }}
  .toc-item strong {{ color: #0f766e; }}

  /* Problem Box / Callouts */
  .prob-box {{
    background: #f0fdfa;
    border: 1.2px solid #5eead4;
    border-left: 4.5px solid #0f766e;
    border-radius: 0 6px 6px 0;
    padding: 9px 12px;
    margin: 7px 0 9px 0;
    break-inside: avoid;
  }}
  .callout-amber {{
    background: #fffbeb;
    border-left: 4px solid #d97706;
    padding: 8px 12px;
    margin: 7px 0 9px 0;
    border-radius: 0 5px 5px 0;
    font-size: 8.7pt;
    break-inside: avoid;
  }}
  .eq-block {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 5px;
    padding: 6px 12px;
    margin: 6px 0 8px 0;
    break-inside: avoid;
  }}

  /* Tables & Figures */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 5px 0 10px 0;
    font-size: 8.1pt;
  }}
  thead {{ display: table-header-group; }}
  th {{
    background: #0f172a;
    color: #ffffff;
    font-weight: 700;
    text-align: left;
    padding: 5.5px 7px;
    border: 1px solid #0f172a;
  }}
  td {{
    padding: 5px 7px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }}
  tbody tr:nth-child(even) {{ background: #f8fafc; }}
  tr.hl-row {{ background: #f0fdfa !important; }}
  tr.hl-row td {{ border-color: #99f6e4; }}
  th.num, td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .pos {{ color: #0f766e; font-weight: 700; }}
  .neg {{ color: #b91c1c; font-weight: 700; }}
  .tbl-cap {{
    font-size: 8.3pt;
    font-weight: 700;
    color: #334155;
    margin: 8px 0 3px 0;
    page-break-after: avoid;
  }}
  .fig-box {{
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 8px;
    background: #ffffff;
    margin: 7px 0 10px 0;
    break-inside: avoid;
  }}
  .fig-cap {{
    font-size: 8pt;
    color: #475569;
    margin-top: 5px;
    line-height: 1.38;
  }}
  .badge {{
    display: inline-block;
    padding: 1px 5px;
    border-radius: 3px;
    font-size: 7.2pt;
    font-weight: 700;
  }}
  .badge-strict {{ background: #ccfbf1; color: #115e59; }}
  .badge-standard {{ background: #e0f2fe; color: #075985; }}
  .badge-full {{ background: #fee2e2; color: #991b1b; }}
  .badge-pass {{ background: #dcfce7; color: #166534; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 6px 0; break-inside: avoid; }}
  .card {{ border: 1px solid #cbd5e1; border-radius: 5px; padding: 8px 10px; background: #f8fafc; font-size: 8.4pt; }}
  .card strong {{ color: #0f766e; }}
  .sub-meta {{ font-size: 7.4pt; color: #64748b; }}
</style>
</head>
<body>

<!-- ==================== COVER PAGE ==================== -->
<div class="cover-page">
  <div>
    <div class="cover-badge">End-Semester Technical Project Report &bull; School of Computer Science</div>
    <div class="cover-hero">
      <div style="font-size:10pt;font-weight:700;color:#0f766e;letter-spacing:0.06em;text-transform:uppercase;">B.Tech / Major Research Project Monograph</div>
      <h1 class="cover-title">AutoAnalytics: Evidence-Grounded, Privacy-Aware, Adaptive Autonomous Data Analytics Platform</h1>
      <p class="cover-sub">
        A Modular Multi-Stage Analytical Studio &amp; Tripartite Execution Architecture Unifying AST-Sandboxed Python Analytics, Leakage-Free AutoML, SHAP Explainability, and Closed-Form Benchmarking Against InfiAgent-DABench
      </p>
    </div>

    <div class="cover-abstract">
      <strong style="color:#0f766e;text-transform:uppercase;font-size:8.3pt;">Executive Abstract &mdash;</strong>
      Conventional LLM-based data analysis frameworks exhibit three systemic defects: exposing raw tabular records to third-party inference providers, conflating syntax/protocol crashes with statistical validity, and emitting unverified narrative metrics disconnected from executed code. <strong>AutoAnalytics</strong> resolves these defects through a five-layer platform combining a three-panel Data Science Studio (adaptive workflow roadmap, transparent A&ndash;J stage workspaces, grounded AI analyst), a thread-safe WAL SQLite persistence engine (<code>PlatformStore</code>), an immutable data lineage pipeline (<code>v1_raw</code> &rarr; cleaned &rarr; engineered snapshots), leakage-free Scikit-Learn/XGBoost/Statsmodels experimentation, global/local SHAP explainability, and a decoupled AST-sandboxed execution core with targeted traceback repair and numeric claim verification (<code>verify_narrative_numbers</code>). Evaluated verbatim on a stratified sample of <strong>N = 50</strong> official InfiAgent-DABench (DAEval) problems (83 closed-form sub-questions), AutoAnalytics under <strong>STRICT zero-row privacy</strong> achieves <strong>{a_auto['abq_pct']:.2f}% ABQ</strong> ({a_auto['abq_k']}/50) and <strong>{a_auto['uasq_pct']:.2f}% UASQ</strong> ({a_auto['uasq_k']}/83), significantly surpassing the official InfiAgent <code>DA-Agent</code> pipeline (<strong>{a_infi['abq_pct']:.2f}% ABQ</strong>; 0 upstream LLM aborts after plain-text guard recovery; exact McNemar {fmt_p_katex(t_ai['p_exact'])}) and schema-only LLM prompting (<strong>{a_simp['abq_pct']:.2f}% ABQ</strong>; {fmt_p_katex(t_as['p_exact'])}), while running {lat_speedup:.1f}&times; faster on average and enforcing 100% STRICT privacy compliance. Across all 21 active platform integration and unit tests, the full studio, ML, SHAP, API, and benchmark modules verify with <strong>21/21 passing</strong>.
    </div>

    <div class="cover-kpis">
      <div class="kpi-box">
        <div class="kpi-v">10 Adaptive Stages</div>
        <div class="kpi-l">DAG + HITL Checkpoints</div>
        <div class="kpi-s">Auto-marks downstream STALE</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-v">{a_auto['abq_pct']:.2f}% vs {a_infi['abq_pct']:.2f}%</div>
        <div class="kpi-l">DAEval Official ABQ</div>
        <div class="kpi-s">+{diff_ai_pp:.1f} pp ({fmt_p_katex(t_ai['p_exact'])})</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-v">100% STRICT</div>
        <div class="kpi-l">Zero-Row LLM Privacy</div>
        <div class="kpi-s">AST-guarded 20s sandbox</div>
      </div>
      <div class="kpi-box">
        <div class="kpi-v">21 / 21 Pass</div>
        <div class="kpi-l">Active Platform Suite</div>
        <div class="kpi-s">Docker &amp; FastAPI ready</div>
      </div>
    </div>
  </div>

  <div class="cover-meta">
    <div>
      <div class="meta-lbl">Author &amp; Lead Architect</div>
      <div class="meta-val">Aditya Amit Umre</div>
      <div class="sub-meta">Lead AI Research Engineer</div>
    </div>
    <div>
      <div class="meta-lbl">Academic Institution</div>
      <div class="meta-val">UPES Dehradun</div>
      <div class="sub-meta">School of Computer Science</div>
    </div>
    <div>
      <div class="meta-lbl">Submission Date &amp; Version</div>
      <div class="meta-val">December 6, 2026 &bull; v2.0</div>
      <div class="sub-meta">DOC-ID: AA-ENDSEM-2026</div>
    </div>
    <div>
      <div class="meta-lbl">Core Backend Stack</div>
      <div class="meta-val">FastAPI · LangGraph · SQLite</div>
      <div class="sub-meta">Python 3.11 · WAL Mode · Async Jobs</div>
    </div>
    <div>
      <div class="meta-lbl">ML / Statistical / XAI Core</div>
      <div class="meta-val">Scikit-Learn · XGBoost · SHAP</div>
      <div class="sub-meta">Statsmodels · SciPy · Pandas</div>
    </div>
    <div>
      <div class="meta-lbl">LLM &amp; Studio Frontend</div>
      <div class="meta-val">Groq Pool · Chart.js 4.4</div>
      <div class="sub-meta">Vanilla HTML5/CSS3/ES6+ Studio</div>
    </div>
  </div>
</div>

<!-- ==================== TOC & CHAPTER 1 ==================== -->
<div class="toc-box">
  <div style="font-size:9.5pt;font-weight:800;color:#0f172a;margin-bottom:6px;text-transform:uppercase;letter-spacing:0.04em;">Contents &amp; Technical Roadmap</div>
  <div class="toc-grid">
    <div class="toc-item"><strong>Ch. 1</strong> Introduction &amp; Formal Problem Statement</div>
    <div class="toc-item"><strong>Ch. 5</strong> Methodology &amp; Core Module Implementation</div>
    <div class="toc-item"><strong>Ch. 2</strong> Literature Review &amp; Comparative Gap Matrix</div>
    <div class="toc-item"><strong>Ch. 6</strong> Experimental Evaluation vs. InfiAgent-DABench</div>
    <div class="toc-item"><strong>Ch. 3</strong> Project Objectives &amp; System Requirements</div>
    <div class="toc-item"><strong>Ch. 7</strong> System Verification, Pytest Audit &amp; Deployment</div>
    <div class="toc-item"><strong>Ch. 4</strong> System Architecture, DAG &amp; SQLite ER Design</div>
    <div class="toc-item"><strong>Ch. 8</strong> Conclusion, Limitations, Future Scope &amp; Refs</div>
  </div>
</div>

<h1 class="ch-title">Chapter 1: Introduction &amp; Problem Statement</h1>
<h2>1.1 Project Background &amp; Motivation</h2>
<p>
Modern decision-making across finance, healthcare, operations, and telemetry depends on transforming raw CSV/Excel spreadsheets into reliable descriptive diagnostics, predictive models, and auditable stakeholder reports. Historically, practitioners relied either on brittle manual Python notebooks or rigid single-domain Business Intelligence (BI) dashboards. With the advent of Large Language Models (LLMs), autonomous data-analysis agents promised natural-language self-service analytics; however, first-generation LLM prototypes suffer from severe engineering, statistical, and privacy flaws when applied outside toy scripts.
</p>

<h2>1.2 Critical Gaps in Existing LLM-for-Analytics Workflows</h2>
<ul>
  <li><strong>Data Leakage via Raw Row Prompts:</strong> Many agent frameworks (including monolithic ReAct file-inspection agents) pass raw file paths, unfiltered sample rows, or verbose pandas error frames containing sensitive identifiers directly to external inference APIs.</li>
  <li><strong>Domain Lock-In vs. Unstructured Chat:</strong> Earlier prototypes often hardcoded e-commerce assumptions (fixed 60-day churn definitions or revenue tables) or forced unstructured single-turn chatbots lacking version control, human checkpoints, and comparative experiments.</li>
  <li><strong>Data Leakage &amp; Methodological Flaws in Automated ML:</strong> Scaling or imputing on the full dataset prior to cross-validation splits leaks test statistics into training pipelines, inflating apparent validation accuracy.</li>
  <li><strong>Tripartite Error Conflation &amp; Hallucinated Claims:</strong> Monolithic agent loops conflate <em>Code Failures</em> (syntax/import bugs), <em>Analysis Failures</em> (wrong statistical tests), and <em>Evidence Failures</em> (LLMs fabricating plausible numbers that never appeared in executed outputs), and routinely collapse on strict hosted tool-calling APIs (e.g., HTTP 400 <code>tool_use_failed</code>).</li>
</ul>

<h2>1.3 Formal Problem Statement</h2>
<div class="prob-box">
  <strong>Problem Statement:</strong> Design and implement an interactive, domain-agnostic, autonomous data analytics and machine learning platform (<em>AutoAnalytics</em>) that: (1) enforces verifiable privacy tiers (including zero-raw-row <code>STRICT</code> execution), (2) orchestrates an adaptive, human-in-the-loop (HITL) directed analytical workflow with immutable dataset versioning and downstream stale invalidation, (3) executes LLM-synthesized Python exclusively inside an AST-validated subprocess sandbox with tripartite error disambiguation and claim-to-evidence numerical auditing, (4) automates leak-free comparative ML training and SHAP explainability across supervised, unsupervised, and time-series tasks, and (5) scientifically outperforms monolithic ReAct baselines on standardized closed-form benchmarks (InfiAgent-DABench / DAEval).
</div>

<h2>1.4 Scope &amp; Supported Analytical Modalities</h2>
<p>
AutoAnalytics is intentionally domain-agnostic: any arbitrary tabular CSV, Excel (<code>.xlsx</code>), or JSON dataset can be ingested into isolated workspaces. Depending on confirmed human formulation, the workflow dynamically adapts across five distinct analytical paradigms: <strong>Descriptive &amp; Diagnostic Analytics</strong>, <strong>Supervised Classification</strong>, <strong>Supervised Regression</strong>, <strong>Unsupervised Clustering</strong>, and <strong>Time-Series Forecasting</strong>, complemented by an isolated offline evaluation suite reproducing InfiAgent-DABench.
</p>

<!-- ==================== CHAPTER 2 ==================== -->
<h1 class="ch-title">Chapter 2: Literature Review &amp; Comparative Gap Analysis</h1>
<p>
AutoAnalytics synthesizes advances across six foundational threads of AI-assisted data science, addressing specific failure modes identified in prior systems:
</p>
<ol>
  <li><strong>Interleaved Reasoning-and-Acting Loops (ReAct Paradigm):</strong> The classical <code>Thought &rarr; Action &rarr; Observation</code> paradigm enables external tool execution. However, appending multi-turn dataframe observations and tracebacks verbatim into prompt history causes {k_ot2} token growth, triggers 429 TPM throttling under hosted rate limits, and fails when model weights tuned for strict function schemas emit conflicting tool syntax.</li>
  <li><strong>Program-Aided &amp; Execution-First Code Synthesis:</strong> Offloading numerical computation and aggregation from autoregressive token generation to a deterministic Python interpreter sharply cuts arithmetic hallucination. AutoAnalytics extends this paradigm with static AST pre-validation, isolated subprocess execution, and post-hoc stdout verification.</li>
  <li><strong>InfiAgent-DABench / DAEval (<code>InfiAgent/InfiAgent</code> Official Benchmark):</strong> Provides 257 CSV analytical problems labeled across 7 domain concepts and standardized closed-form evaluation (<code>eval_closed_form.py</code> using <code>ABQ</code>, <code>PSAQ</code>, <code>UASQ</code> at {k_tol} tolerance and a secondary <code>reformat.py</code> extraction pass). Crucially, DAEval's default <code>ZeroShotReactPrompt</code> agent operates with full raw-data visibility and no decoupled failure-recovery stages.</li>
  <li><strong>Stateful Cyclic Multi-Agent Graphs (<code>langgraph</code>):</strong> Replaces rigid DAG chains with typed, inspectable state machines. AutoAnalytics constructs three distinct LangGraph workflows: a linear pipeline, a conversational intent router, and an adaptive research + HITL stage orchestrator backed by SQLite WAL persistence.</li>
  <li><strong>Leakage-Free Pipelines &amp; Unified SHAP Explainability (<code>scikit-learn</code>, <code>shap</code>):</strong> Prevents train-test contamination via Scikit-Learn <code>ColumnTransformer</code> encapsulation fit strictly on training folds, paired with exact <code>TreeExplainer</code>, <code>LinearExplainer</code>, and fallback <code>KernelExplainer</code> Shapley attributions alongside explicit correlation-vs-causation guardrails.</li>
  <li><strong>Privacy-Aware Schema Mediation:</strong> Rather than shipping raw tabular rows to external LLM endpoints, schema profiling computes column types, cardinality, quartiles, and null rates locally, enforcing tiered redaction policies before prompt assembly.</li>
</ol>

<div class="tbl-cap">Table 2.1: Literature &amp; Architecture Gap Matrix Across Autonomous Analytics Systems</div>
<table>
  <thead>
    <tr>
      <th style="width:18%">Capability</th>
      <th style="width:16%">Naive LLM Chat</th>
      <th style="width:20%">InfiAgent (DA-Agent)</th>
      <th style="width:18%">Traditional AutoML</th>
      <th style="width:28%">AutoAnalytics (Proposed System)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Raw Data Privacy</strong></td>
      <td class="neg">Raw CSV pasted</td>
      <td class="neg">FULL path/row access</td>
      <td>Local only (no AI)</td>
      <td class="pos">Tiered STRICT (0 rows) / STANDARD / FULL</td>
    </tr>
    <tr>
      <td><strong>Code Safety Sandbox</strong></td>
      <td>None / manual</td>
      <td>Direct Python sandbox</td>
      <td>Fixed templates</td>
      <td class="pos">AST Whitelist + 20s Subprocess Timeout</td>
    </tr>
    <tr>
      <td><strong>Error Recovery</strong></td>
      <td>Manual copy-paste</td>
      <td>Full traceback in history</td>
      <td>Pipeline abort</td>
      <td class="pos">Tripartite Repair vs. Adaptive Replanning</td>
    </tr>
    <tr>
      <td><strong>Evidence Auditing</strong></td>
      <td>Unverified text</td>
      <td><code>reformat.py</code> extraction</td>
      <td>Metrics only</td>
      <td class="pos"><code>verify_narrative_numbers()</code> &amp; Tags</td>
    </tr>
    <tr>
      <td><strong>Workflow Lineage</strong></td>
      <td>Stateless chat</td>
      <td>Single-question trace</td>
      <td>Run logs only</td>
      <td class="pos">Immutable Versions + Downstream STALE</td>
    </tr>
    <tr>
      <td><strong>Explainability (XAI)</strong></td>
      <td>None</td>
      <td>Manual ad-hoc code</td>
      <td>Basic feature bar</td>
      <td class="pos">Global + Local SHAP + Worst-Error Cohorts</td>
    </tr>
  </tbody>
</table>

<!-- ==================== CHAPTER 3 ==================== -->
<h1 class="ch-title">Chapter 3: Objectives &amp; System Requirements</h1>
<h2>3.1 Formal Project Objectives</h2>
<div class="two-col">
  <div class="card">
    <strong>OBJ-1 (Zero-Row Privacy Governance):</strong> Enforce a verifiable <code>STRICT</code> mode transmitting solely metadata, dtypes, and aggregate statistics to LLMs while keeping all CSV records inside local compute.
  </div>
  <div class="card">
    <strong>OBJ-2 (Adaptive HITL Orchestration):</strong> Dynamically tailor analytical workflows to the confirmed domain objective (descriptive vs. predictive/clustering/forecasting) with immutable versioning and <code>STALE</code> invalidation.
  </div>
  <div class="card">
    <strong>OBJ-3 (Sandboxed Tripartite Reliability):</strong> Execute synthesized Python exclusively via AST validation and timeout-bounded subprocesses, isolating <code>CODE_ERROR</code> repair from <code>ANALYSIS_ERROR</code> replanning.
  </div>
  <div class="card">
    <strong>OBJ-4 (Leakage-Free AutoML &amp; SHAP):</strong> Train and cross-validate multiple model families on identical anti-leakage splits with persistent artifacts and global/local SHAP error-cohort inspection.
  </div>
  <div class="card">
    <strong>OBJ-5 (Evidence-Verified Synthesis):</strong> Audit every generated analytical narrative numerically against computed execution pools to eliminate ungrounded LLM hallucinations.
  </div>
  <div class="card">
    <strong>OBJ-6 (Rigorous Empirical Benchmarking):</strong> Validate the platform head-to-head against InfiAgent's exact official <code>DA-Agent</code> harness on DAEval using non-parametric paired statistical tests.
  </div>
</div>

<h2>3.2 Functional &amp; Non-Functional Requirements</h2>
<ul>
  <li><strong>Functional Requirements (FR-1 to FR-8):</strong> (FR-1) Multi-format CSV/XLSX/JSON ingestion creating untouched <code>v1_raw</code> lineage; (FR-2) Deterministic profiling (quartiles, IQR outliers, Pearson correlations, ID/high-cardinality detection); (FR-3) Transparent 10-section stage contract (Sections <code>A&ndash;J</code> covering rationale, options, recommended config, execution, side-by-side comparison, and interpretation); (FR-4) Side-by-side strategy comparison for preprocessing, EDA, and feature engineering; (FR-5) Synchronous &amp; asynchronous multi-model experimentation; (FR-6) Automated SHAP attribution &amp; residual cohorts; (FR-7) Context-aware workspace AI analyst with explicit epistemic tags and human-confirmed action dispatch; (FR-8) Offline DAEval benchmark sync, runner, and CSV/JSON export.</li>
  <li><strong>Non-Functional Requirements (NFR-1 to NFR-5):</strong> (NFR-1) AST prohibition of dangerous modules/calls (<code>os</code>, <code>sys</code>, <code>open</code>, <code>eval</code>, etc.) inside <code>CodeSecurityValidator</code>; (NFR-2) Thread-safe concurrent SQLite access via <code>PRAGMA journal_mode=WAL</code> and <code>threading.RLock()</code>; (NFR-3) Resilient multi-model LLM routing across Groq 8,000 TPM limits (<code>qwen/qwen3.8-27b</code>, <code>openai/gpt-oss-120b</code>, <code>openai/gpt-oss-20b</code>); (NFR-4) Reproducible container deployment via Python 3.11-slim Docker; (NFR-5) Strict separation keeping research benchmarks off the interactive Studio UI.</li>
</ul>

<!-- ==================== CHAPTER 4 ==================== -->
<h1 class="ch-title">Chapter 4: System Architecture &amp; Engineering Design</h1>
<p>
AutoAnalytics is engineered as a cleanly layered five-tier architecture separating presentation, HTTP/background job control, LangGraph adaptive orchestration, security/privacy/LLM infrastructure, and WAL SQLite artifact persistence (Figure 4.1).
</p>

<div class="fig-box">
  {svg_platform_architecture()}
  <div class="fig-cap"><strong>Figure 4.1: Five-Layer System Architecture of AutoAnalytics.</strong> Shows clean separation between the vanilla Three-Panel Studio UI, FastAPI/BackgroundTasks layer, LangGraph orchestrator + modular analytical engines, AST sandbox + tiered privacy gate, and WAL SQLite + immutable pickle artifact stores.</div>
</div>

<h2>4.1 Adaptive 10-Stage Workflow DAG &amp; Stale Propagation</h2>
<p>
Defined declaratively in <code>backend/workflow/stages.py</code> (<code>STAGE_BLUEPRINTS</code>) and executed by <code>WorkflowOrchestrator</code> in <code>backend/workflow/orchestrator.py</code>, the workflow transitions sequentially through dependencies (Figure 4.2). Mandatory human-in-the-loop (HITL) checkpoints pause before irreversible commitment at <code>problem_formulation</code>, <code>preprocessing</code>, and <code>algorithm_selection</code>. Crucially, activating a new dataset version or modifying an upstream stage triggers <code>store.mark_stages_stale(...)</code>, traversing downstream topological edges to flag affected stages <code>STALE</code> until re-executed.
</p>

<div class="fig-box">
  {svg_adaptive_workflow_dag()}
  <div class="fig-cap"><strong>Figure 4.2: Adaptive 10-Stage Workflow DAG &amp; Dependency Invalidation Graph.</strong> Descriptive analytics routes directly from EDA to Final Report; predictive/clustering/forecasting tasks traverse Feature Engineering, Algorithm Selection [HITL], Leak-Free Training, Evaluation Leaderboards, and SHAP Explainability.</div>
</div>

<h2>4.2 Relational SQLite Schema &amp; Artifact Lineage</h2>
<p>
All studio state, dataset versions, experiments, async job progress, chat history, and offline benchmark runs persist inside seven normalized tables managed by <code>PlatformStore</code> (<code>backend/storage/database.py</code>) under <code>PRAGMA foreign_keys = ON</code> and Write-Ahead Logging (WAL) with recursive threading locks (Figure 4.3).
</p>

<div class="fig-box">
  {svg_database_er()}
  <div class="fig-cap"><strong>Figure 4.3: SQLite Relational Entity-Relationship Diagram (<code>PlatformStore</code>).</strong> Workspace-scoped foreign keys enforce cascading cleanup while preserving parent-child dataset lineage (<code>v1_raw &rarr; v2_prep &rarr; v3_feat</code>) and pickled experiment artifacts.</div>
</div>

<h2>4.3 Tripartite Failure Disambiguation State Machine</h2>
<p>
Instead of blindly retrying failed prompts, AutoAnalytics's execution core disambiguates <code>CODE_ERROR</code>, <code>ANALYSIS_ERROR</code>, and <code>INSUFFICIENT_EVIDENCE</code> (Figure 4.4), routing code bugs to local traceback patching and conceptual flaws to the adaptive replanner while validating narrative outputs against verified stdout pools.
</p>

<div class="fig-box">
  {svg_tripartite_repair()}
  <div class="fig-cap"><strong>Figure 4.4: Tripartite Error Disambiguation &amp; Numerical Evidence Auditing Loop.</strong> Eliminates monolithic ReAct crashes and blocks unverified numeric hallucinations before synthesis.</div>
</div>

<!-- ==================== CHAPTER 5 ==================== -->
<h1 class="ch-title">Chapter 5: Methodology &amp; Core Module Implementation</h1>
<h2>5.1 Tiered Privacy Governance &amp; PII Masking</h2>
<p>
Implemented in <code>backend/tools/privacy.py</code> (<code>PRIVACY_POLICY_DEFINITIONS</code>), <code>sanitize_data_profile()</code> filters every <code>DataProfile</code> object prior to prompt construction, while <code>mask_pii_in_text()</code> applies regex redaction for email addresses, phone numbers, and credit card patterns (<code>[REDACTED_EMAIL]</code>, <code>[REDACTED_PHONE]</code>, <code>[REDACTED_CARD]</code>). Table 5.1 contrasts the three operational policies.
</p>

<div class="tbl-cap">Table 5.1: Privacy Policy Enforcement Specification (<code>backend/tools/privacy.py</code>)</div>
<table>
  <thead>
    <tr>
      <th>Policy Mode</th>
      <th>Raw Row Samples</th>
      <th>Raw Error Tracebacks</th>
      <th>ID Anonymization</th>
      <th>LLM Prompt Context Permitted</th>
    </tr>
  </thead>
  <tbody>
    <tr class="hl-row">
      <td><span class="badge badge-strict">STRICT (Default)</span></td>
      <td class="pos">Blocked (<code>[REDACTED]</code>)</td>
      <td class="pos">Sanitized</td>
      <td class="pos">Enabled</td>
      <td>Column names, dtypes, semantic roles, null rates, min/max/quartiles, aggregate metrics only.</td>
    </tr>
    <tr>
      <td><span class="badge badge-standard">STANDARD</span></td>
      <td>Sanitized Summaries</td>
      <td>Allowed</td>
      <td>Enabled</td>
      <td>Statistical summaries, quartile distributions, and sanitized top-k categorical labels.</td>
    </tr>
    <tr>
      <td><span class="badge badge-full">FULL (Opt-In)</span></td>
      <td>Sample Rows Allowed</td>
      <td>Allowed</td>
      <td>Disabled</td>
      <td>Representative non-PII sample records and full debugging traces (benchmark baseline parity).</td>
    </tr>
  </tbody>
</table>

<h2>5.2 Static AST Security &amp; Sandboxed Subprocess Execution</h2>
<p>
Every LLM-synthesized Python snippet passes through <code>CodeSecurityValidator</code> (<code>backend/tools/sandbox.py</code>) before execution. Parsing the code with Python's <code>ast</code> module, the validator enforces an explicit safety policy rejecting banned system modules (e.g., <code>os</code>, <code>sys</code>, <code>subprocess</code>) and dangerous builtins (<code>open</code>, <code>eval</code>, <code>exec</code>, dynamic <code>__import__</code>). Validated scripts run inside a fresh isolated subprocess enforcing a strict 20-second timeout, returning structured stdout/JSON captures and full exception tracebacks cleanly without endangering the FastAPI host process.
</p>

<h2>5.3 Non-Destructive Ingestion, Profiling, Preprocessing &amp; Feature Engineering</h2>
<ul>
  <li><strong>Immutable Lineage (<code>dataset_manager.py</code>):</strong> Uploaded CSV/XLSX/JSON files are stored untouched as <code>v1_raw</code>. Downstream stages read the active dataset snapshot and persist derived versions (<code>v2_prep_*</code>, <code>v3_feat_*</code>) in <code>data/datasets/</code> without mutating raw history.</li>
  <li><strong>Deterministic Profiling (<code>profiler.py</code>):</strong> Extracts missingness rates, duplicates, high-cardinality warnings, 1.5&times;IQR outlier bounds, and Pearson correlation pairs locally in milliseconds.</li>
  <li><strong>Comparative Preprocessing &amp; Features (<code>preprocessing_engine.py</code>, <code>feature_engine.py</code>):</strong> Supports <code>median</code>/<code>mean</code>/<code>mode</code>/<code>knn_impute</code>/<code>drop_rows</code> imputation, <code>iqr_clip</code>/<code>zscore_filter</code> outlier handling, <code>standard</code>/<code>robust</code>/<code>minmax</code> scaling, calendar component extraction, <code>log1p</code> skew reduction, polynomial interactions, Mutual Information <code>SelectKBest</code>, and PCA dimensionality reduction&mdash;with side-by-side configuration comparisons in UI Section <code>I</code>.</li>
</ul>

<h2>5.4 Controlled Leakage-Free ML Training, Evaluation &amp; SHAP Explainability</h2>
<p>
Inside <code>backend/engines/training_engine.py</code>, <code>_prepare_feature_matrix()</code> strips identifier/datetime leakage columns and wraps numeric (<code>SimpleImputer(median) + StandardScaler</code>) and categorical (<code>SimpleImputer + OneHotEncoder</code>) transformations inside a Scikit-Learn <code>ColumnTransformer</code> + <code>Pipeline</code> fit <strong>exclusively inside training splits and CV folds</strong>. Supervised evaluation employs stratified/standard K-fold CV plus fixed-seed holdout evaluation, flagging train-vs-validation generalization gaps automatically inside <code>evaluation_engine.py</code>.
</p>

<div class="tbl-cap">Table 5.2: Supported Machine Learning &amp; Forecasting Catalog (<code>training_engine.py</code>)</div>
<table>
  <thead>
    <tr>
      <th>Task Paradigm</th>
      <th>Implemented Algorithms</th>
      <th>Evaluation &amp; Split Protocol</th>
      <th>SHAP Explainer Routing</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Classification</strong></td>
      <td><code>LogisticRegression</code>, <code>DecisionTreeClassifier</code>, <code>RandomForestClassifier</code>, <code>XGBClassifier</code></td>
      <td>Stratified Train/Val Split + K-Fold CV (Acc, Prec, Rec, F1, ROC-AUC, PR-AUC)</td>
      <td><code>TreeExplainer</code> (Tree/Forest/XGB) or <code>LinearExplainer</code> (Logistic)</td>
    </tr>
    <tr>
      <td><strong>Regression</strong></td>
      <td><code>LinearRegression</code>, <code>Ridge</code>, <code>DecisionTreeRegressor</code>, <code>RandomForestRegressor</code>, <code>XGBRegressor</code></td>
      <td>Holdout Split + K-Fold CV (MAE, RMSE, R&sup2;, Train-Val Gap Flag)</td>
      <td><code>TreeExplainer</code> / <code>LinearExplainer</code> / <code>KernelExplainer</code> fallback</td>
    </tr>
    <tr>
      <td><strong>Clustering</strong></td>
      <td><code>KMeans</code>, <code>DBSCAN</code>, <code>AgglomerativeClustering</code></td>
      <td>Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Score</td>
      <td>Centroid feature profile &amp; cluster separation diagnostics</td>
    </tr>
    <tr>
      <td><strong>Forecasting</strong></td>
      <td><code>ARIMA</code> (<code>statsmodels</code>), <code>ExponentialSmoothing</code></td>
      <td>Temporal Holdout Split (MAE, RMSE, Directional Accuracy, Residuals)</td>
      <td>Top-5 worst residual temporal error inspection cohort</td>
    </tr>
  </tbody>
</table>

<p>
In <code>backend/engines/explainability_engine.py</code>, Shapley additive attributions decompose model predictions cleanly into baseline expectation plus additive feature contributions ({k_shap}), inspecting both global feature importance and individual instance explanations alongside an explicit non-causality disclaimer. Finally, <code>backend/agents/evidence_validator.py</code> executes <code>verify_narrative_numbers()</code> across synthesized markdown reports, matching every extracted numerical claim against computed metric pools within 2% tolerance and flagging any unsupported value.
</p>

<h2>5.5 Three-Panel Studio Frontend &amp; Core REST API Contract</h2>
<p>
The zero-build UI (<code>frontend/index.html</code>, <code>index.css</code>, <code>app.js</code>, <code>Chart.js 4.4.4</code>) enforces strict pedagogical transparency: every selected roadmap step renders sections <strong>A&ndash;J</strong> (purpose, rationale, options, recommended approach, tunable configuration, expected output, run trigger, charts, side-by-side comparison, grounded interpretation). The Right Panel AI Analyst injects sanitized workspace context and labels statements as <code>[Computed Result]</code>, <code>[AI Recommendation]</code>, <code>[Hypothesis]</code>, or <code>[Unverified Suggestion]</code>, proposing executable API actions for user approval. Table 5.3 catalogs the core backend endpoints (<code>backend/platform_api.py</code>).
</p>

<div class="tbl-cap">Table 5.3: Core AutoAnalytics REST API Surface (<code>backend/platform_api.py</code> &amp; <code>backend/main.py</code>)</div>
<table>
  <thead>
    <tr>
      <th>Endpoint Group</th>
      <th>Representative Routes</th>
      <th>Primary Responsibility</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Workspaces &amp; Privacy</strong></td>
      <td><code>POST /api/workspaces</code>, <code>POST /api/workspaces/{{wid}}/privacy</code></td>
      <td>Create isolated workspace; dynamically switch <code>STRICT</code> / <code>STANDARD</code> / <code>FULL</code> gate.</td>
    </tr>
    <tr>
      <td><strong>Datasets &amp; Lineage</strong></td>
      <td><code>POST .../datasets/upload</code>, <code>POST .../versions/{{vid}}/activate</code></td>
      <td>Ingest immutable <code>v1_raw</code>; switch versions &amp; mark downstream stages <code>STALE</code>.</td>
    </tr>
    <tr>
      <td><strong>Workflow &amp; HITL</strong></td>
      <td><code>GET .../workflow</code>, <code>POST .../stages/{{id}}/run|compare</code>, <code>.../hitl/approve</code></td>
      <td>Execute/compare stage strategies via LangGraph orchestrator; approve HITL checkpoints.</td>
    </tr>
    <tr>
      <td><strong>Experiments &amp; Jobs</strong></td>
      <td><code>POST .../experiments/run</code>, <code>GET /api/jobs/{{job_id}}</code></td>
      <td>Train multi-algorithm pipelines synchronously or via FastAPI <code>BackgroundTasks</code>.</td>
    </tr>
    <tr>
      <td><strong>Explainability &amp; AI Chat</strong></td>
      <td><code>POST .../explainability/local</code>, <code>POST .../assistant/chat|execute-action</code></td>
      <td>Compute local/global SHAP cohorts; answer workspace questions &amp; run confirmed actions.</td>
    </tr>
    <tr>
      <td><strong>Research Eval (Offline)</strong></td>
      <td><code>POST /api/benchmark/daeval/sync|run</code>, <code>GET .../export</code></td>
      <td>CLI-driven DAEval sync &amp; comparative evaluation (kept excluded from interactive Studio UI).</td>
    </tr>
  </tbody>
</table>

<!-- ==================== CHAPTER 6 ==================== -->
<h1 class="ch-title">Chapter 6: Experimental Evaluation &amp; Comparative Study</h1>
<h2>6.1 Experimental Protocol &amp; Official DAEval Grader</h2>
<p>
To rigorously validate Objective <code>OBJ-6</code>, we implemented InfiAgent's exact closed-form pipeline (<code>ZeroShotReactPrompt</code> + <code>python_code_sandbox</code> + <code>reformat.py</code>) and grader (<code>eval_closed_form.py</code>, regex <code>r"@(\w+)\[(.*?)\]"</code>, {k_tol} numeric tolerance) inside <code>backend/benchmark/</code>. Across <strong>N = 50 stratified questions</strong> (17 Easy, 17 Medium, 16 Hard; 28 single-concept, 22 two-concept; <strong>83 closed-form sub-questions</strong> across all 7 DAEval concepts; <code>seed = 42</code>; primary backbone <code>qwen/qwen3.8-27b</code> on Groq 8k-TPM pool; <strong>150 paired live trials</strong>), we evaluated AutoAnalytics (<code>STRICT</code> privacy) against InfiAgent Official (<code>FULL</code> privacy) and schema-only Simple LLM (<code>STRICT</code>). Official accuracy follows:
</p>
<div class="eq-block">{k_abq_eq}</div>

<h2>6.2 Primary Quantitative Results &amp; Statistical Significance</h2>
<div class="tbl-cap">Table 6.1: Primary Paired Comparative Results (N = 50 Questions, 83 Sub-Questions) &amp; Exact Hypothesis Tests</div>
<table>
  <thead>
    <tr>
      <th>Evaluation Arm (Privacy)</th>
      <th class="num">ABQ [95% Wilson CI]</th>
      <th class="num">PSAQ</th>
      <th class="num">UASQ (n=83)</th>
      <th class="num">Exec %</th>
      <th class="num">Grounded</th>
      <th class="num">Mean Lat (Med)</th>
      <th class="num">Tokens / Pass</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Simple LLM (<code>STRICT</code>)</td>
      <td class="num"><strong>{a_simp['abq_pct']:.2f}%</strong> ({a_simp['abq_k']}/50) [{a_simp['ci_lo']:.1f}%, {a_simp['ci_hi']:.1f}%]</td>
      <td class="num">{a_simp['psaq_pct']:.2f}%</td>
      <td class="num">{a_simp['uasq_pct']:.2f}% ({a_simp['uasq_k']}/83)</td>
      <td class="num">0.0%</td>
      <td class="num">0.0%</td>
      <td class="num">{a_simp['lat_mean']:.2f}s ({a_simp['lat_med']:.2f}s)</td>
      <td class="num">{a_simp['tok_per_pass']:,.0f}</td>
    </tr>
    <tr>
      <td>InfiAgent Official (<code>FULL</code>)</td>
      <td class="num"><strong>{a_infi['abq_pct']:.2f}%</strong> ({a_infi['abq_k']}/50) [{a_infi['ci_lo']:.1f}%, {a_infi['ci_hi']:.1f}%]</td>
      <td class="num">{a_infi['psaq_pct']:.2f}%</td>
      <td class="num">{a_infi['uasq_pct']:.2f}% ({a_infi['uasq_k']}/83)</td>
      <td class="num">{a_infi['sys']['execution_success_rate']*100:.1f}% ({a_infi['exec_suc']}/{a_infi['exec_att']})</td>
      <td class="num">{a_infi['sys']['evidence_grounding_rate']*100:.1f}%</td>
      <td class="num neg">{a_infi['lat_mean']:.2f}s ({a_infi['lat_med']:.2f}s)</td>
      <td class="num neg">{a_infi['tok_per_pass']:,.0f}</td>
    </tr>
    <tr class="hl-row">
      <td><strong>AutoAnalytics (<code>STRICT</code>)</strong></td>
      <td class="num pos"><strong>{a_auto['abq_pct']:.2f}%</strong> ({a_auto['abq_k']}/50) [{a_auto['ci_lo']:.1f}%, {a_auto['ci_hi']:.1f}%]</td>
      <td class="num pos"><strong>{a_auto['psaq_pct']:.2f}%</strong></td>
      <td class="num pos"><strong>{a_auto['uasq_pct']:.2f}% ({a_auto['uasq_k']}/83)</strong></td>
      <td class="num pos"><strong>80.0% (40/50)</strong></td>
      <td class="num pos"><strong>80.0%</strong></td>
      <td class="num pos"><strong>{a_auto['lat_mean']:.2f}s ({a_auto['lat_med']:.2f}s)</strong></td>
      <td class="num pos"><strong>{a_auto['tok_per_pass']:,.0f}</strong></td>
    </tr>
  </tbody>
</table>
<p>
Exact two-sided paired McNemar binomial tests confirm AutoAnalytics outperforms InfiAgent Official with <strong>{t_ai['a_only']} discordant wins vs. {t_ai['b_only']} losses</strong> (+{diff_ai_pp:.1f} pp ABQ, {fmt_p_katex(t_ai['p_exact'])}) and outperforms Simple LLM with <strong>{t_as['a_only']} discordant wins vs. {t_as['b_only']} loss</strong> (+28.0 pp, {fmt_p_katex(t_as['p_exact'])}). Crucially, plain-text <code>SystemMessage</code> guards + <code>tool_use_failed</code> Python recovery in <code>backend/llm.py</code> eliminated all upstream LLM aborts (0/50 errors, 48/50 sandboxed attempts), confirming AutoAnalytics's lead strictly on execution quality (<strong>{sg['autoanalytics']['n16_pct']:.2f}% [26/48] vs. {sg['infiagent_official']['n16_pct']:.2f}% [16/48]</strong> on sandbox-attempted tasks), latency ({lat_speedup:.1f}&times; faster), and token efficiency ({tok_ratio:.1f}&times; cheaper per verified pass).
</p>

<div class="fig-box">
  {svg_overall_bars(d['arms'])}
  <div class="fig-cap"><strong>Figure 6.1: Overall Accuracy, Complexity &amp; Privacy Comparison (N = 50).</strong> AutoAnalytics outperforms both non-executing LLM prompting (+28.0 pp) and InfiAgent ReAct (+18.0 pp) while maintaining 100% STRICT zero-row privacy.</div>
</div>

<h2>6.3 Difficulty, Concept Scaling, Privacy Ablation &amp; Pareto Efficiency</h2>
<div class="fig-box">
  {svg_difficulty_and_concepts(d['arms'], d['concepts_order'], d['concept_counts'])}
  <div class="fig-cap"><strong>Figure 6.2: Stratified Difficulty &amp; 7-Concept Breakdown.</strong> AutoAnalytics maintains 76.5% (Easy) and 58.8% (Medium) ABQ, outperforming baselines sharply on Correlation (50.0% vs. 0.0%) and Distribution (45.5% vs. 9.1%) while sharing the 0/3 Machine Learning gap diagnosed in Chapter 8.</div>
</div>

<div class="tbl-cap">Table 6.2: Controlled Privacy-Mode &amp; ReAct Protocol Ablation (N = 15 Stratified Questions, <code>openai/gpt-oss-120b</code>)</div>
<table>
  <thead>
    <tr>
      <th>Ablation Arm</th>
      <th>Privacy</th>
      <th class="num">ABQ</th>
      <th class="num">PASQ</th>
      <th class="num">UASQ</th>
      <th class="num">&ge;2 Conc.</th>
      <th class="num">Exec %</th>
      <th class="num">Avg Lat</th>
    </tr>
  </thead>
  <tbody>
    {''.join(n15_rows)}
  </tbody>
</table>
<p>
Table 6.2 directly resolves Objectives <code>OBJ-1</code> and <code>OBJ-6</code> with zero crashed runs (0/15 <code>llm_error</code> across all five arms): <strong>STRICT zero-row privacy (46.67% ABQ, 51.85% UASQ) outperforms InfiAgent FULL (33.33% ABQ, 29.63% UASQ), matched-privacy <code>react_tool STRICT</code> (13.33% ABQ), and STANDARD 5-row exposure (40.00% ABQ)</strong> while eliminating sample-row literal overfitting on multi-concept prompts. Figure 6.3 confirms AutoAnalytics strictly dominates InfiAgent on the accuracy-latency Pareto frontier ({lat_speedup:.1f}&times; faster mean latency, {tok_ratio:.1f}&times; fewer tokens per verified pass).
</p>

<div class="fig-box">
  {svg_pareto_and_failures(d['arms'])}
  <div class="fig-cap"><strong>Figure 6.3: Latency-Accuracy Pareto Frontier &amp; Failure Taxonomy (N = 50).</strong> With 0/50 <code>llm_error</code> aborts across all arms, AutoAnalytics cuts <code>value_mismatch</code> nearly in half (12 vs. 22) and cuts <code>extraction_error</code> 9&times; (1 vs. 9) relative to InfiAgent.</div>
</div>

<!-- ==================== CHAPTER 7 ==================== -->
<h1 class="ch-title">Chapter 7: System Verification, Automated Testing &amp; Deployment</h1>
<p>
To ensure continuous production correctness across persistence, preprocessing, AutoML training, SHAP explainability, API orchestration, agentic repair, and official benchmark parity, the codebase includes an automated <code>pytest</code> suite. Table 7.1 records live test verification executed on December 6, 2026 inside the project <code>.venv</code>.
</p>

<div class="tbl-cap">Table 7.1: Automated Verification &amp; Test Suite Execution Audit (<code>pytest</code>, December 6, 2026)</div>
<table>
  <thead>
    <tr>
      <th>Test Module Scope</th>
      <th>Verified Coverage Areas</th>
      <th class="num">Tests</th>
      <th class="num">Outcome</th>
    </tr>
  </thead>
  <tbody>
    <tr class="hl-row">
      <td><code>test_storage_and_workflow.py</code></td>
      <td>SQLite WAL <code>PlatformStore</code> CRUD, topological workflow adaptation, downstream <code>STALE</code> marking.</td>
      <td class="num">2</td>
      <td class="num"><span class="badge badge-pass">2 PASSED</span></td>
    </tr>
    <tr class="hl-row">
      <td><code>test_engines_part1.py</code></td>
      <td>Dataset versioning (<code>v1_raw</code>), profiling, preprocessing comparisons, EDA &amp; feature engineering.</td>
      <td class="num">2</td>
      <td class="num"><span class="badge badge-pass">2 PASSED</span></td>
    </tr>
    <tr class="hl-row">
      <td><code>test_ml_engines.py</code></td>
      <td>Classification/Regression/Clustering/Forecasting CV pipelines, leaderboards, SHAP, report compilation.</td>
      <td class="num">2</td>
      <td class="num"><span class="badge badge-pass">2 PASSED</span></td>
    </tr>
    <tr class="hl-row">
      <td><code>test_platform_api.py</code></td>
      <td>End-to-end FastAPI <code>TestClient</code> lifecycle: privacy toggles, upload, HITL approval, experiments, XAI, chat.</td>
      <td class="num">1</td>
      <td class="num"><span class="badge badge-pass">1 PASSED</span></td>
    </tr>
    <tr class="hl-row">
      <td><code>test_benchmark_dabench.py</code></td>
      <td>Official <code>eval_closed_form.py</code> metric parity (<code>ABQ/PASQ/UASQ</code>) + benchmark API/CSV export.</td>
      <td class="num">2</td>
      <td class="num"><span class="badge badge-pass">2 PASSED</span></td>
    </tr>
    <tr class="hl-row">
      <td><code>test_agentic_research.py</code></td>
      <td>Tripartite LangGraph research pipeline: privacy modes, AST sandbox blocks, inspector, replanner, validator, HITL.</td>
      <td class="num">12</td>
      <td class="num"><span class="badge badge-pass">12 PASSED</span></td>
    </tr>
    <tr>
      <td><strong>Active Platform Subtotal</strong></td>
      <td><em>Full README verification command executed cleanly in 36.61s</em></td>
      <td class="num"><strong>21</strong></td>
      <td class="num"><span class="badge badge-pass"><strong>21 / 21 PASSED</strong></span></td>
    </tr>
    <tr>
      <td>Legacy Pre-Rebuild Scripts (<code>test_part1..3.py</code>, <code>test_api_and_chat.py</code>)</td>
      <td>Historical e-commerce prototype scripts referencing unbundled <code>data/sample_ecommerce.csv</code>.</td>
      <td class="num">22</td>
      <td class="num">7 Passed, 1 Skipped, 14 Failed (missing legacy CSV)</td>
    </tr>
  </tbody>
</table>

<h2>7.1 Containerization &amp; Runtime Deployment</h2>
<p>
AutoAnalytics packages deterministically via <code>Dockerfile</code> (<code>python:3.11-slim</code>, pinned <code>requirements.txt</code>, bundled <code>backend/</code> + static <code>frontend/</code>, persistent <code>data/</code> mounts, HTTP <code>/health</code> probe on port <code>8000</code>) and <code>docker-compose.yml</code>, enabling zero-frontend-build deployment in air-gapped or cloud container runtimes.
</p>

<!-- ==================== CHAPTER 8 ==================== -->
<h1 class="ch-title">Chapter 8: Conclusion, Limitations, Future Scope &amp; References</h1>
<h2>8.1 Synthesis of Achievements</h2>
<p>
AutoAnalytics fulfills every stated project objective: it transforms fragile, privacy-leaky LLM scripts into a unified, stateful analytical studio and statistically validated autonomous research agent. Across 150 controlled DAEval trials with zero API-protocol aborts across all arms, AutoAnalytics proves that schema-only <code>STRICT</code> privacy does not sacrifice accuracy&mdash;achieving <strong>{a_auto['abq_pct']:.2f}% ABQ (+{diff_ai_pp:.1f} pp over InfiAgent Official at {a_infi['abq_pct']:.2f}%, {fmt_p_katex(t_ai['p_exact'])})</strong>, 100% zero-row LLM privacy compliance, 80.0% grounded sandbox execution, {lat_speedup:.1f}&times; faster mean latency, {tok_ratio:.1f}&times; fewer tokens per verified pass, and 21/21 passing active platform integration tests.
</p>

<h2>8.2 Diagnosed Limitations &amp; Future Engineering Scope</h2>
<ol>
  <li><strong>Sandbox Submodule Binding (<code>0/3</code> Machine Learning Benchmark Gap):</strong> Seven of AutoAnalytics's 10 runtime benchmark crashes stemmed from missing pre-bound submodules (<code>sklearn.model_selection</code>, <code>sklearn.linear_model</code>) or blocked dynamic imports inside <code>backend/tools/sandbox.py</code>. Exposing a safe pre-imported Scikit-Learn/SciPy submodule dictionary inside the restricted execution globals is the highest-impact next upgrade.</li>
  <li><strong>Multi-Table Relational Joins &amp; SQL Federation:</strong> Extending single-table workspace ingestion (<code>dataset_versions</code>) to multi-table DuckDB/SQLite schema graphs will support enterprise star-schema analytics directly inside Stages 2&ndash;7.</li>
  <li><strong>Automated Hyperparameter Optimization &amp; Formal Differential Privacy:</strong> Adding Bayesian/Optuna hyperparameter search inside <code>training_engine.py</code> and configurable Laplace/Gaussian sensitivity noise inside <code>privacy.py</code> will complement heuristic privacy gating with mathematical $(\epsilon, \delta)$-differential privacy guarantees.</li>
</ol>

<h2>8.3 References &amp; Verified Artifacts</h2>
<ol style="font-size:8.4pt;line-height:1.42;">
  <li>InfiAgent Official Repository (<code>InfiAgent/InfiAgent</code> &mdash; <code>examples/DA-Agent/eval_closed_form.py</code>, <code>reformat.py</code>, <code>README_eval.md</code>, <code>ZeroShotReactPrompt</code>, <code>async_react_agent.py</code>).</li>
  <li>AutoAnalytics Companion Benchmark Study: <code>docs/research/infiagent_comparative_study.pdf</code> &amp; raw evaluation artifacts (<code>eval_outputs/daeval_comparative_results.json</code>, <code>data/autoanalytics_platform.db</code>).</li>
  <li>AutoAnalytics Architecture &amp; Core Modules: <code>backend/main.py</code>, <code>backend/platform_api.py</code>, <code>backend/workflow/stages.py</code>, <code>backend/workflow/orchestrator.py</code>, <code>backend/storage/database.py</code>, <code>backend/tools/privacy.py</code>, <code>backend/tools/sandbox.py</code>.</li>
  <li>ML, Statistical &amp; Explainability Stack: <code>scikit-learn==1.5.2</code>, <code>xgboost==2.1.1</code>, <code>statsmodels==0.14.4</code>, <code>shap==0.46.0</code>, <code>scipy==1.14.1</code>, <code>pandas==2.2.3</code>.</li>
  <li>Web, Orchestration &amp; LLM Frameworks: <code>fastapi==0.115.0</code>, <code>uvicorn==0.30.0</code>, <code>langgraph==0.4.10</code>, <code>langchain-groq==0.3.8</code>, <code>Chart.js 4.4.4</code>.</li>
</ol>

</body>
</html>
"""


def main() -> None:
    metrics_data = load_all_metrics()
    html_str = build_html(metrics_data)

    scratch_dir = os.path.join(ROOT_DIR, ".tmp_pdf_build")
    os.makedirs(scratch_dir, exist_ok=True)
    html_path = os.path.join(scratch_dir, "end_sem_report.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_str)

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    file_url = "file:///" + html_path.replace("\\", "/")
    cmd = [
        CHROME_EXE,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        "--virtual-time-budget=9000",
        f"--print-to-pdf={OUT_PDF}",
        file_url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not os.path.exists(OUT_PDF):
        raise RuntimeError(f"Chrome PDF build failed ({proc.returncode}): {proc.stderr}")

    size = os.path.getsize(OUT_PDF)
    print(f"Successfully built {OUT_PDF} ({size:,} bytes)")
    try:
        os.remove(html_path)
        os.rmdir(scratch_dir)
    except OSError:
        pass


if __name__ == "__main__":
    main()
