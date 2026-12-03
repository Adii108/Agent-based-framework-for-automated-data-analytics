"""Loader and local cache manager for official InfiAgent-DABench (DAEval) files."""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

DAEVAL_CACHE_DIR = os.environ.get(
    "AUTOANALYTICS_DAEVAL_DIR",
    os.path.join("data", "daeval"),
)

RAW_BASE_URL = "https://raw.githubusercontent.com/InfiAgent/InfiAgent/main/examples/DA-Agent/data"
QUESTIONS_FILENAME = "da-dev-questions.jsonl"
LABELS_FILENAME = "da-dev-labels.jsonl"


def _tables_dir() -> str:
    path = os.path.join(DAEVAL_CACHE_DIR, "tables")
    os.makedirs(path, exist_ok=True)
    return path


def _download_file(url: str, dest_path: str, timeout_sec: float = 30.0) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    with httpx.Client(timeout=timeout_sec, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        with open(dest_path, "wb") as f:
            f.write(resp.content)


def ensure_daeval_metadata(force: bool = False) -> dict[str, str]:
    """Ensure da-dev-questions.jsonl and da-dev-labels.jsonl exist in local cache."""
    os.makedirs(DAEVAL_CACHE_DIR, exist_ok=True)
    q_path = os.path.join(DAEVAL_CACHE_DIR, QUESTIONS_FILENAME)
    l_path = os.path.join(DAEVAL_CACHE_DIR, LABELS_FILENAME)

    if force or not os.path.exists(q_path):
        _download_file(f"{RAW_BASE_URL}/{QUESTIONS_FILENAME}", q_path)
    if force or not os.path.exists(l_path):
        _download_file(f"{RAW_BASE_URL}/{LABELS_FILENAME}", l_path)
    return {"questions_path": q_path, "labels_path": l_path}


def ensure_table_csv(file_name: str, force: bool = False) -> str:
    """Ensure a specific DAEval CSV table exists locally inside data/daeval/tables/."""
    safe_name = os.path.basename(file_name)
    dest = os.path.join(_tables_dir(), safe_name)
    if force or not os.path.exists(dest):
        _download_file(f"{RAW_BASE_URL}/da-dev-tables/{safe_name}", dest)
    return dest


def load_daeval_items(
    limit: int | None = None,
    level: str | None = None,
    concept: str | None = None,
) -> list[dict[str, Any]]:
    """Load merged DAEval questions and ground-truth labels from local cache."""
    q_path = os.path.join(DAEVAL_CACHE_DIR, QUESTIONS_FILENAME)
    l_path = os.path.join(DAEVAL_CACHE_DIR, LABELS_FILENAME)
    if not (os.path.exists(q_path) and os.path.exists(l_path)):
        return []

    labels_by_id: dict[int, list[list[Any]]] = {}
    with open(l_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            labels_by_id[int(obj["id"])] = obj.get("common_answers", [])

    items: list[dict[str, Any]] = []
    tables_dir = _tables_dir()
    with open(q_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            q = json.loads(line)
            qid = int(q["id"])
            if level and str(q.get("level", "")).lower() != level.lower():
                continue
            if concept and concept not in (q.get("concepts") or []):
                continue
            fname = q.get("file_name", "")
            csv_path = os.path.join(tables_dir, os.path.basename(fname))
            items.append(
                {
                    "id": qid,
                    "question": q.get("question", ""),
                    "concepts": q.get("concepts", []),
                    "constraints": q.get("constraints", ""),
                    "format": q.get("format", ""),
                    "file_name": fname,
                    "level": q.get("level", ""),
                    "common_answers": labels_by_id.get(qid, []),
                    "table_cached": os.path.exists(csv_path),
                    "table_path": csv_path,
                }
            )
            if limit and len(items) >= limit:
                break
    return items


def sync_daeval_dataset(
    max_tables: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Download official DAEval JSONL metadata and associated CSV tables."""
    paths = ensure_daeval_metadata(force=force)
    items = load_daeval_items()
    unique_files = list(dict.fromkeys(i["file_name"] for i in items if i.get("file_name")))
    if max_tables is not None:
        unique_files = unique_files[:max_tables]

    downloaded = 0
    errors: list[str] = []
    for fname in unique_files:
        try:
            ensure_table_csv(fname, force=force)
            downloaded += 1
        except Exception as exc:
            errors.append(f"{fname}: {exc}")

    return {
        "cache_dir": DAEVAL_CACHE_DIR,
        "questions_path": paths["questions_path"],
        "labels_path": paths["labels_path"],
        "total_questions": len(items),
        "tables_synced": downloaded,
        "errors": errors,
    }


def select_stratified_daeval_items(
    total: int = 18,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select a stratified sample balanced across difficulty levels (easy, medium, hard)."""
    import random

    items = load_daeval_items()
    if not items:
        return []
    rng = random.Random(seed)
    by_level: dict[str, list[dict[str, Any]]] = {"easy": [], "medium": [], "hard": []}
    for it in items:
        lvl = str(it.get("level", "")).lower()
        by_level.setdefault(lvl, []).append(it)

    for grp in by_level.values():
        rng.shuffle(grp)

    selected: list[dict[str, Any]] = []
    levels_order = ["easy", "medium", "hard"]
    idx = 0
    while len(selected) < min(total, len(items)):
        progressed = False
        for lvl in levels_order:
            grp = by_level.get(lvl, [])
            if idx < len(grp) and len(selected) < total:
                selected.append(grp[idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return selected
