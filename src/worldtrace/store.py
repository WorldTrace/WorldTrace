"""Local-first SQLite WAL run store for WorldTrace experiments, metrics, and traces."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return obj.to_dict()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


def _dumps(obj: Any) -> str:
    return json.dumps(obj, default=_json_default, sort_keys=True)


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class RunStore:
    """SQLite WAL-backed store with four normalized tables: runs, metrics, artifacts, traces."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    model_name TEXT,
                    created_at TEXT NOT NULL,
                    config_json TEXT,
                    notes TEXT,
                    tags_json TEXT
                );

                CREATE TABLE IF NOT EXISTS metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    module TEXT NOT NULL,
                    metric_name TEXT NOT NULL,
                    value REAL,
                    step INTEGER,
                    condition TEXT,
                    ci_low REAL,
                    ci_high REAL,
                    metadata_json TEXT,
                    recorded_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_metrics_run_mod_name
                    ON metrics(run_id, module, metric_name);

                CREATE TABLE IF NOT EXISTS artifacts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    path TEXT NOT NULL,
                    sha256 TEXT,
                    metadata_json TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS traces (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                    trace_id TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    trace_json TEXT NOT NULL,
                    summary_json TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )

    def __enter__(self) -> RunStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._conn is not None:
            try:
                if self.db_path != ":memory:":
                    self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except sqlite3.Error:
                pass
            self._conn.close()
            self._conn = None  # type: ignore[assignment]

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else ""

    def start_run(
        self,
        name: str,
        *,
        model_name: str | None = None,
        config: dict[str, Any] | None = None,
        notes: str | None = None,
        tags: list[str] | None = None,
        run_id: str | None = None,
    ) -> str:
        """Create and persist a new diagnostic run, returning its `run_id`."""
        rid = run_id or uuid.uuid4().hex[:12]
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO runs (run_id, name, model_name, created_at, config_json, notes, tags_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    name,
                    model_name,
                    _utc_now_iso(),
                    _dumps(config) if config is not None else None,
                    notes,
                    _dumps(tags) if tags is not None else None,
                ),
            )
        return rid

    def log_metric(
        self,
        run_id: str,
        module: str,
        metric_name: str,
        value: float | int,
        *,
        step: int | None = None,
        condition: str | None = None,
        ci_low: float | None = None,
        ci_high: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Log a single scalar metric (optionally with step, condition, and CI bounds)."""
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO metrics
                    (run_id, module, metric_name, value, step, condition, ci_low, ci_high, metadata_json, recorded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    module,
                    metric_name,
                    float(value),
                    None if step is None else int(step),
                    condition,
                    None if ci_low is None else float(ci_low),
                    None if ci_high is None else float(ci_high),
                    _dumps(metadata) if metadata is not None else None,
                    _utc_now_iso(),
                ),
            )
        assert cur.lastrowid is not None
        return int(cur.lastrowid)

    def log_metrics_dict(
        self,
        run_id: str,
        module: str,
        metrics_dict: dict[str, Any],
        *,
        step: int | None = None,
        condition: str | None = None,
    ) -> list[int]:
        """Log a dictionary of numeric metrics (or `BootstrapCI`-like objects)."""
        row_ids: list[int] = []
        for name, val in metrics_dict.items():
            if val is None or isinstance(val, bool):
                continue
            if hasattr(val, "estimate") and hasattr(val, "ci_low") and hasattr(val, "ci_high"):
                row_ids.append(
                    self.log_metric(
                        run_id,
                        module,
                        name,
                        float(val.estimate),
                        step=step,
                        condition=condition,
                        ci_low=float(val.ci_low),
                        ci_high=float(val.ci_high),
                    )
                )
            elif isinstance(val, (int, float, np.integer, np.floating)):
                if np.isfinite(float(val)):
                    row_ids.append(
                        self.log_metric(
                            run_id,
                            module,
                            name,
                            float(val),
                            step=step,
                            condition=condition,
                        )
                    )
        return row_ids

    def register_artifact(
        self,
        run_id: str,
        name: str,
        path: str | Path,
        *,
        kind: str = "figure",
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Register an output artifact (figure, JSON trace, checkpoint) and hash it if present."""
        p = Path(path)
        digest = _sha256_file(p)
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO artifacts (run_id, name, kind, path, sha256, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    name,
                    kind,
                    str(p),
                    digest,
                    _dumps(metadata) if metadata is not None else None,
                    _utc_now_iso(),
                ),
            )
        assert cur.lastrowid is not None
        return int(cur.lastrowid)

    def save_trace(
        self,
        run_id: str,
        trace_obj: dict[str, Any] | Any,
        *,
        trace_id: str | None = None,
    ) -> str:
        """Persist an AgentTrace-style attribution dictionary into the `traces` table."""
        trace_dict = trace_obj.to_dict() if hasattr(trace_obj, "to_dict") else dict(trace_obj)
        tid = trace_id or uuid.uuid4().hex[:12]
        schema_version = str(trace_dict.get("schema_version", "worldtrace.trace.v0.1"))
        summary = trace_dict.get("summary_metrics", {})
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO traces (run_id, trace_id, schema_version, trace_json, summary_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    tid,
                    schema_version,
                    _dumps(trace_dict),
                    _dumps(summary),
                    _utc_now_iso(),
                ),
            )
        return tid

    def list_runs(self) -> list[dict[str, Any]]:
        """List all recorded runs ordered by creation time."""
        rows = self._conn.execute(
            "SELECT * FROM runs ORDER BY created_at ASC, run_id ASC"
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "run_id": r["run_id"],
                    "name": r["name"],
                    "model_name": r["model_name"],
                    "created_at": r["created_at"],
                    "config": json.loads(r["config_json"]) if r["config_json"] else None,
                    "notes": r["notes"],
                    "tags": json.loads(r["tags_json"]) if r["tags_json"] else None,
                }
            )
        return out

    def query_metrics(
        self,
        run_id: str | None = None,
        module: str | None = None,
        metric_name: str | None = None,
        *,
        condition: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query logged metrics with optional filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if module is not None:
            clauses.append("module = ?")
            params.append(module)
        if metric_name is not None:
            clauses.append("metric_name = ?")
            params.append(metric_name)
        if condition is not None:
            clauses.append("condition = ?")
            params.append(condition)

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM metrics {where} ORDER BY id ASC",
            params,
        ).fetchall()
        return [
            {
                "id": r["id"],
                "run_id": r["run_id"],
                "module": r["module"],
                "metric_name": r["metric_name"],
                "value": r["value"],
                "step": r["step"],
                "condition": r["condition"],
                "ci_low": r["ci_low"],
                "ci_high": r["ci_high"],
                "metadata": json.loads(r["metadata_json"]) if r["metadata_json"] else None,
                "recorded_at": r["recorded_at"],
            }
            for r in rows
        ]

    def get_artifacts(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM artifacts WHERE run_id = ? ORDER BY id ASC",
            (run_id,),
        ).fetchall()
        return [
            {
                "id": r["id"],
                "run_id": r["run_id"],
                "name": r["name"],
                "kind": r["kind"],
                "path": r["path"],
                "sha256": r["sha256"],
                "metadata": json.loads(r["metadata_json"]) if r["metadata_json"] else None,
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def get_traces(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM traces WHERE run_id = ? ORDER BY id ASC",
            (run_id,),
        ).fetchall()
        return [
            {
                "id": r["id"],
                "run_id": r["run_id"],
                "trace_id": r["trace_id"],
                "schema_version": r["schema_version"],
                "trace": json.loads(r["trace_json"]),
                "summary": json.loads(r["summary_json"]) if r["summary_json"] else None,
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def compare_runs(
        self,
        run_a: str,
        run_b: str,
        *,
        module: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Compare matching metrics across two runs (`diff = val_a - val_b`)."""
        metrics_a = self.query_metrics(run_id=run_a, module=module)
        metrics_b = self.query_metrics(run_id=run_b, module=module)

        def _key(m: dict[str, Any]) -> str:
            parts = [m["module"], m["metric_name"]]
            if m["condition"] is not None:
                parts.append(f"cond={m['condition']}")
            if m["step"] is not None:
                parts.append(f"step={m['step']}")
            return "/".join(parts)

        map_a = {_key(m): m for m in metrics_a}
        map_b = {_key(m): m for m in metrics_b}

        comparison: dict[str, dict[str, Any]] = {}
        for k in sorted(set(map_a) | set(map_b)):
            ma = map_a.get(k)
            mb = map_b.get(k)
            va = None if ma is None else ma["value"]
            vb = None if mb is None else mb["value"]
            diff = None if (va is None or vb is None) else float(va - vb)
            rel_diff = (
                None
                if (diff is None or vb is None or abs(vb) <= 1e-12)
                else float(diff / abs(vb))
            )
            comparison[k] = {
                "run_a": va,
                "run_b": vb,
                "diff": diff,
                "rel_diff": rel_diff,
            }
        return comparison

    def export_run_json(self, run_id: str, out_path: str | Path) -> Path:
        """Export a run along with all its metrics, artifacts, and traces to JSON."""
        row = self._conn.execute(
            "SELECT * FROM runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Run {run_id!r} not found in RunStore.")

        payload = {
            "run": {
                "run_id": row["run_id"],
                "name": row["name"],
                "model_name": row["model_name"],
                "created_at": row["created_at"],
                "config": json.loads(row["config_json"]) if row["config_json"] else None,
                "notes": row["notes"],
                "tags": json.loads(row["tags_json"]) if row["tags_json"] else None,
            },
            "metrics": self.query_metrics(run_id=run_id),
            "artifacts": self.get_artifacts(run_id),
            "traces": self.get_traces(run_id),
        }
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
        return out
