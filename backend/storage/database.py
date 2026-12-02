"""SQLite persistence layer for workspaces, dataset versions, workflow stages,
experiments, chat messages, async jobs, and benchmark runs.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

DEFAULT_PLATFORM_DB_PATH = os.environ.get(
    "AUTOANALYTICS_PLATFORM_DB",
    os.path.join("data", "autoanalytics_platform.db"),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dumps(value: Any) -> str:
    return json.dumps(value if value is not None else {}, default=str)


def _loads(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


class PlatformStore:
    """Thread-safe SQLite store for the AutoAnalytics experimentation platform."""

    def __init__(self, db_path: str = DEFAULT_PLATFORM_DB_PATH):
        self.db_path = db_path
        db_dir = os.path.dirname(os.path.abspath(db_path))
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        self._lock = threading.RLock()
        self.init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS workspaces (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    privacy_mode TEXT NOT NULL DEFAULT 'STRICT',
                    active_dataset_id TEXT,
                    active_version_id TEXT,
                    task_type TEXT NOT NULL DEFAULT 'unassigned',
                    target_column TEXT,
                    objective TEXT NOT NULL DEFAULT '',
                    workflow_json TEXT NOT NULL DEFAULT '[]',
                    pending_hitl_json TEXT
                );

                CREATE TABLE IF NOT EXISTS dataset_versions (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    parent_version_id TEXT,
                    version_tag TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    original_filename TEXT NOT NULL DEFAULT '',
                    row_count INTEGER NOT NULL DEFAULT 0,
                    col_count INTEGER NOT NULL DEFAULT 0,
                    config_json TEXT NOT NULL DEFAULT '{}',
                    profile_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS stage_executions (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    stage_id TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    config_json TEXT NOT NULL DEFAULT '{}',
                    outputs_json TEXT NOT NULL DEFAULT '{}',
                    comparison_json TEXT NOT NULL DEFAULT '{}',
                    interpretation TEXT NOT NULL DEFAULT '',
                    duration_ms REAL NOT NULL DEFAULT 0.0,
                    stale INTEGER NOT NULL DEFAULT 0,
                    stale_reason TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    UNIQUE (workspace_id, stage_id),
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    dataset_version_id TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    target_column TEXT NOT NULL DEFAULT '',
                    algorithm TEXT NOT NULL,
                    preprocessing_config_json TEXT NOT NULL DEFAULT '{}',
                    feature_config_json TEXT NOT NULL DEFAULT '{}',
                    hyperparameters_json TEXT NOT NULL DEFAULT '{}',
                    random_seed INTEGER NOT NULL DEFAULT 42,
                    cv_folds INTEGER NOT NULL DEFAULT 5,
                    train_metrics_json TEXT NOT NULL DEFAULT '{}',
                    val_metrics_json TEXT NOT NULL DEFAULT '{}',
                    cv_metrics_json TEXT NOT NULL DEFAULT '{}',
                    artifact_path TEXT NOT NULL DEFAULT '',
                    duration_ms REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'completed',
                    error_message TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    stage_context TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT NOT NULL,
                    job_type TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    progress REAL NOT NULL DEFAULT 0.0,
                    result_json TEXT NOT NULL DEFAULT '{}',
                    error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS benchmark_runs (
                    id TEXT PRIMARY KEY,
                    run_name TEXT NOT NULL,
                    baseline_name TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    privacy_mode TEXT NOT NULL DEFAULT 'STRICT',
                    total_questions INTEGER NOT NULL DEFAULT 0,
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    results_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                """
            )

    # ── Workspaces ────────────────────────────────────────────────

    def create_workspace(
        self,
        name: str = "Untitled Experiment",
        privacy_mode: str = "STRICT",
        workflow: list[dict[str, Any]] | None = None,
        workspace_id: str | None = None,
    ) -> dict[str, Any]:
        wid = workspace_id or f"ws_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO workspaces (
                    id, name, created_at, updated_at, privacy_mode,
                    task_type, objective, workflow_json, pending_hitl_json
                ) VALUES (?, ?, ?, ?, ?, 'unassigned', '', ?, NULL)
                """,
                (wid, name, now, now, privacy_mode, _dumps(workflow or [])),
            )
        return self.get_workspace(wid)  # type: ignore[return-value]

    def _row_to_workspace(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "name": row["name"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "privacy_mode": row["privacy_mode"],
            "active_dataset_id": row["active_dataset_id"],
            "active_version_id": row["active_version_id"],
            "task_type": row["task_type"],
            "target_column": row["target_column"],
            "objective": row["objective"],
            "workflow": _loads(row["workflow_json"], []),
            "pending_hitl": _loads(row["pending_hitl_json"], None),
        }

    def get_workspace(self, workspace_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM workspaces WHERE id = ?", (workspace_id,)
            ).fetchone()
            return self._row_to_workspace(row) if row else None

    def list_workspaces(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM workspaces ORDER BY updated_at DESC"
            ).fetchall()
            return [self._row_to_workspace(r) for r in rows]

    def update_workspace(self, workspace_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "name",
            "privacy_mode",
            "active_dataset_id",
            "active_version_id",
            "task_type",
            "target_column",
            "objective",
            "workflow",
            "pending_hitl",
        }
        updates: dict[str, Any] = {}
        for k, v in fields.items():
            if k not in allowed:
                continue
            if k == "workflow":
                updates["workflow_json"] = _dumps(v)
            elif k == "pending_hitl":
                updates["pending_hitl_json"] = _dumps(v) if v is not None else None
            else:
                updates[k] = v

        if not updates:
            return self.get_workspace(workspace_id)

        updates["updated_at"] = _utc_now()
        cols = ", ".join(f"{k} = ?" for k in updates)
        params = list(updates.values()) + [workspace_id]
        with self._connect() as conn:
            conn.execute(f"UPDATE workspaces SET {cols} WHERE id = ?", params)
        return self.get_workspace(workspace_id)

    def delete_workspace(self, workspace_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM workspaces WHERE id = ?", (workspace_id,))
            return cur.rowcount > 0

    # ── Dataset Versions ──────────────────────────────────────────

    def save_dataset_version(
        self,
        workspace_id: str,
        version_tag: str,
        file_path: str,
        row_count: int,
        col_count: int,
        original_filename: str = "",
        parent_version_id: str | None = None,
        config: dict[str, Any] | None = None,
        profile: dict[str, Any] | None = None,
        version_id: str | None = None,
        activate: bool = True,
    ) -> dict[str, Any]:
        vid = version_id or f"ver_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO dataset_versions (
                    id, workspace_id, parent_version_id, version_tag, file_path,
                    original_filename, row_count, col_count, config_json, profile_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    vid,
                    workspace_id,
                    parent_version_id,
                    version_tag,
                    file_path,
                    original_filename,
                    int(row_count),
                    int(col_count),
                    _dumps(config or {}),
                    _dumps(profile or {}),
                    now,
                ),
            )
            if activate:
                conn.execute(
                    """
                    UPDATE workspaces
                    SET active_version_id = ?,
                        active_dataset_id = COALESCE(active_dataset_id, ?),
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (vid, vid, now, workspace_id),
                )
        return self.get_dataset_version(vid)  # type: ignore[return-value]

    def _row_to_version(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "workspace_id": row["workspace_id"],
            "parent_version_id": row["parent_version_id"],
            "version_tag": row["version_tag"],
            "file_path": row["file_path"],
            "original_filename": row["original_filename"],
            "row_count": row["row_count"],
            "col_count": row["col_count"],
            "config": _loads(row["config_json"], {}),
            "profile": _loads(row["profile_json"], {}),
            "created_at": row["created_at"],
        }

    def get_dataset_version(self, version_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM dataset_versions WHERE id = ?", (version_id,)
            ).fetchone()
            return self._row_to_version(row) if row else None

    def get_active_dataset_version(self, workspace_id: str) -> dict[str, Any] | None:
        ws = self.get_workspace(workspace_id)
        if not ws or not ws.get("active_version_id"):
            return None
        return self.get_dataset_version(ws["active_version_id"])

    def list_dataset_versions(self, workspace_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM dataset_versions WHERE workspace_id = ? ORDER BY created_at ASC",
                (workspace_id,),
            ).fetchall()
            return [self._row_to_version(r) for r in rows]

    def activate_dataset_version(
        self, workspace_id: str, version_id: str
    ) -> dict[str, Any] | None:
        ver = self.get_dataset_version(version_id)
        if not ver or ver["workspace_id"] != workspace_id:
            return None
        self.update_workspace(workspace_id, active_version_id=version_id)
        return ver

    # ── Stage Executions ──────────────────────────────────────────

    def upsert_stage_execution(
        self,
        workspace_id: str,
        stage_id: str,
        status: str,
        config: dict[str, Any] | None = None,
        outputs: dict[str, Any] | None = None,
        comparison: dict[str, Any] | None = None,
        interpretation: str = "",
        duration_ms: float = 0.0,
        stale: bool = False,
        stale_reason: str = "",
    ) -> dict[str, Any]:
        now = _utc_now()
        exec_id = f"stg_{uuid.uuid4().hex[:10]}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO stage_executions (
                    id, workspace_id, stage_id, status, config_json, outputs_json,
                    comparison_json, interpretation, duration_ms, stale, stale_reason, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(workspace_id, stage_id) DO UPDATE SET
                    status = excluded.status,
                    config_json = excluded.config_json,
                    outputs_json = excluded.outputs_json,
                    comparison_json = excluded.comparison_json,
                    interpretation = excluded.interpretation,
                    duration_ms = excluded.duration_ms,
                    stale = excluded.stale,
                    stale_reason = excluded.stale_reason,
                    updated_at = excluded.updated_at
                """,
                (
                    exec_id,
                    workspace_id,
                    stage_id,
                    status,
                    _dumps(config or {}),
                    _dumps(outputs or {}),
                    _dumps(comparison or {}),
                    interpretation,
                    float(duration_ms),
                    1 if stale else 0,
                    stale_reason,
                    now,
                ),
            )
        return self.get_stage_execution(workspace_id, stage_id)  # type: ignore[return-value]

    def _row_to_stage(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "workspace_id": row["workspace_id"],
            "stage_id": row["stage_id"],
            "status": row["status"],
            "config": _loads(row["config_json"], {}),
            "outputs": _loads(row["outputs_json"], {}),
            "comparison": _loads(row["comparison_json"], {}),
            "interpretation": row["interpretation"],
            "duration_ms": row["duration_ms"],
            "stale": bool(row["stale"]),
            "stale_reason": row["stale_reason"],
            "updated_at": row["updated_at"],
        }

    def get_stage_execution(
        self, workspace_id: str, stage_id: str
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM stage_executions WHERE workspace_id = ? AND stage_id = ?",
                (workspace_id, stage_id),
            ).fetchone()
            return self._row_to_stage(row) if row else None

    def list_stage_executions(self, workspace_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM stage_executions WHERE workspace_id = ? ORDER BY updated_at ASC",
                (workspace_id,),
            ).fetchall()
            return [self._row_to_stage(r) for r in rows]

    def clear_stage_executions(self, workspace_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM stage_executions WHERE workspace_id = ?",
                (workspace_id,),
            )

    def mark_stages_stale(
        self,
        workspace_id: str,
        stage_ids: list[str],
        reason: str,
    ) -> None:
        if not stage_ids:
            return
        now = _utc_now()
        placeholders = ", ".join("?" for _ in stage_ids)
        with self._connect() as conn:
            conn.execute(
                f"""
                UPDATE stage_executions
                SET stale = 1, stale_reason = ?, updated_at = ?
                WHERE workspace_id = ? AND stage_id IN ({placeholders})
                """,
                [reason, now, workspace_id, *stage_ids],
            )

    # ── Experiments ───────────────────────────────────────────────

    def save_experiment(self, record: dict[str, Any]) -> dict[str, Any]:
        exp_id = record.get("id") or f"exp_{uuid.uuid4().hex[:10]}"
        now = record.get("created_at") or _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiments (
                    id, workspace_id, dataset_version_id, task_type, target_column,
                    algorithm, preprocessing_config_json, feature_config_json,
                    hyperparameters_json, random_seed, cv_folds, train_metrics_json,
                    val_metrics_json, cv_metrics_json, artifact_path, duration_ms,
                    status, error_message, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp_id,
                    record["workspace_id"],
                    record.get("dataset_version_id", ""),
                    record["task_type"],
                    record.get("target_column", ""),
                    record["algorithm"],
                    _dumps(record.get("preprocessing_config", {})),
                    _dumps(record.get("feature_config", {})),
                    _dumps(record.get("hyperparameters", {})),
                    int(record.get("random_seed", 42)),
                    int(record.get("cv_folds", 5)),
                    _dumps(record.get("train_metrics", {})),
                    _dumps(record.get("val_metrics", {})),
                    _dumps(record.get("cv_metrics", {})),
                    record.get("artifact_path", ""),
                    float(record.get("duration_ms", 0.0)),
                    record.get("status", "completed"),
                    record.get("error_message", ""),
                    now,
                ),
            )
        return self.get_experiment(exp_id)  # type: ignore[return-value]

    def _row_to_experiment(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "workspace_id": row["workspace_id"],
            "dataset_version_id": row["dataset_version_id"],
            "task_type": row["task_type"],
            "target_column": row["target_column"],
            "algorithm": row["algorithm"],
            "preprocessing_config": _loads(row["preprocessing_config_json"], {}),
            "feature_config": _loads(row["feature_config_json"], {}),
            "hyperparameters": _loads(row["hyperparameters_json"], {}),
            "random_seed": row["random_seed"],
            "cv_folds": row["cv_folds"],
            "train_metrics": _loads(row["train_metrics_json"], {}),
            "val_metrics": _loads(row["val_metrics_json"], {}),
            "cv_metrics": _loads(row["cv_metrics_json"], {}),
            "artifact_path": row["artifact_path"],
            "duration_ms": row["duration_ms"],
            "status": row["status"],
            "error_message": row["error_message"],
            "created_at": row["created_at"],
        }

    def get_experiment(self, experiment_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM experiments WHERE id = ?", (experiment_id,)
            ).fetchone()
            return self._row_to_experiment(row) if row else None

    def list_experiments(self, workspace_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experiments WHERE workspace_id = ? ORDER BY created_at DESC",
                (workspace_id,),
            ).fetchall()
            return [self._row_to_experiment(r) for r in rows]

    # ── Chat Messages ─────────────────────────────────────────────

    def add_chat_message(
        self,
        workspace_id: str,
        role: str,
        content: str,
        stage_context: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        msg_id = f"msg_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_messages (
                    id, workspace_id, role, content, stage_context, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (msg_id, workspace_id, role, content, stage_context, _dumps(metadata or {}), now),
            )
        return {
            "id": msg_id,
            "workspace_id": workspace_id,
            "role": role,
            "content": content,
            "stage_context": stage_context,
            "metadata": metadata or {},
            "created_at": now,
        }

    def list_chat_messages(
        self, workspace_id: str, limit: int = 100
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chat_messages
                WHERE workspace_id = ?
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (workspace_id, limit),
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "workspace_id": r["workspace_id"],
                    "role": r["role"],
                    "content": r["content"],
                    "stage_context": r["stage_context"],
                    "metadata": _loads(r["metadata_json"], {}),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]

    # ── Jobs ──────────────────────────────────────────────────────

    def create_job(
        self, workspace_id: str, job_type: str, job_id: str | None = None
    ) -> dict[str, Any]:
        jid = job_id or f"job_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    id, workspace_id, job_type, status, progress, result_json, error, created_at, updated_at
                ) VALUES (?, ?, ?, 'queued', 0.0, '{}', '', ?, ?)
                """,
                (jid, workspace_id, job_type, now, now),
            )
        return self.get_job(jid)  # type: ignore[return-value]

    def update_job(
        self,
        job_id: str,
        status: str | None = None,
        progress: float | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> dict[str, Any] | None:
        updates: dict[str, Any] = {"updated_at": _utc_now()}
        if status is not None:
            updates["status"] = status
        if progress is not None:
            updates["progress"] = float(progress)
        if result is not None:
            updates["result_json"] = _dumps(result)
        if error is not None:
            updates["error"] = error
        cols = ", ".join(f"{k} = ?" for k in updates)
        params = list(updates.values()) + [job_id]
        with self._connect() as conn:
            conn.execute(f"UPDATE jobs SET {cols} WHERE id = ?", params)
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                return None
            return {
                "id": row["id"],
                "workspace_id": row["workspace_id"],
                "job_type": row["job_type"],
                "status": row["status"],
                "progress": row["progress"],
                "result": _loads(row["result_json"], {}),
                "error": row["error"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }

    # ── Benchmark Runs ────────────────────────────────────────────

    def save_benchmark_run(
        self,
        run_name: str,
        baseline_name: str,
        model_name: str,
        privacy_mode: str,
        total_questions: int,
        metrics: dict[str, Any],
        results: list[dict[str, Any]],
        run_id: str | None = None,
    ) -> dict[str, Any]:
        rid = run_id or f"bench_{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO benchmark_runs (
                    id, run_name, baseline_name, model_name, privacy_mode,
                    total_questions, metrics_json, results_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    run_name,
                    baseline_name,
                    model_name,
                    privacy_mode,
                    int(total_questions),
                    _dumps(metrics),
                    _dumps(results),
                    now,
                ),
            )
        return self.get_benchmark_run(rid)  # type: ignore[return-value]

    def _row_to_benchmark(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "run_name": row["run_name"],
            "baseline_name": row["baseline_name"],
            "model_name": row["model_name"],
            "privacy_mode": row["privacy_mode"],
            "total_questions": row["total_questions"],
            "metrics": _loads(row["metrics_json"], {}),
            "results": _loads(row["results_json"], []),
            "created_at": row["created_at"],
        }

    def get_benchmark_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM benchmark_runs WHERE id = ?", (run_id,)
            ).fetchone()
            return self._row_to_benchmark(row) if row else None

    def list_benchmark_runs(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM benchmark_runs ORDER BY created_at DESC"
            ).fetchall()
            return [
                {
                    "id": r["id"],
                    "run_name": r["run_name"],
                    "baseline_name": r["baseline_name"],
                    "model_name": r["model_name"],
                    "privacy_mode": r["privacy_mode"],
                    "total_questions": r["total_questions"],
                    "metrics": _loads(r["metrics_json"], {}),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]


_default_store: PlatformStore | None = None


def get_store(db_path: str | None = None) -> PlatformStore:
    """Return a singleton PlatformStore for the default DB path or a fresh store for custom path."""
    global _default_store
    if db_path:
        return PlatformStore(db_path)
    if _default_store is None:
        _default_store = PlatformStore(DEFAULT_PLATFORM_DB_PATH)
    return _default_store
