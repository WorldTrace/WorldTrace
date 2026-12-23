"""Zero-dependency CLI (`worldtrace`) for inspecting SQLite WAL runs and causal traces.

Supports `--json` output on every subcommand for clean automation and AI coding agent workflows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .store import RunStore


def _cmd_inspect_db(args: argparse.Namespace) -> int:
    db_path = Path(args.db_path)
    if not db_path.is_file():
        print(f"Error: SQLite database not found at {db_path}", file=sys.stderr)
        return 1

    with RunStore(db_path) as store:
        runs = store.list_runs()
        metrics = store.query_metrics(run_id=args.run_id, module=args.module)
        payload: dict[str, Any] = {
            "db_path": str(db_path),
            "journal_mode": store.journal_mode(),
            "runs": runs,
            "metric_count": len(metrics),
            "metrics": metrics if (args.run_id is not None or args.module is not None or args.all_metrics) else [],
        }

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"WorldTrace RunStore: {db_path} (journal_mode={payload['journal_mode']})")
    print(f"Runs ({len(runs)}):")
    for r in runs:
        print(f"  - {r['run_id']}  name={r['name']}  model={r['model_name']}  created={r['created_at']}")
    print(f"Matching metrics: {len(metrics)}")
    for m in payload["metrics"][:30]:
        ci_str = (
            f" [{m['ci_low']:.4f}, {m['ci_high']:.4f}]"
            if (m["ci_low"] is not None and m["ci_high"] is not None)
            else ""
        )
        print(f"  {m['run_id']} | {m['module']}/{m['metric_name']} = {m['value']:.4f}{ci_str}")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    db_path = Path(args.db_path)
    if not db_path.is_file():
        print(f"Error: SQLite database not found at {db_path}", file=sys.stderr)
        return 1

    with RunStore(db_path) as store:
        comp = store.compare_runs(args.run_a, args.run_b, module=args.module)

    payload = {
        "db_path": str(db_path),
        "run_a": args.run_a,
        "run_b": args.run_b,
        "module": args.module,
        "comparison": comp,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"Comparing {args.run_a} vs {args.run_b} ({len(comp)} metrics):")
    print(f"{'Metric':36s} | {'Run A':>10s} | {'Run B':>10s} | {'Diff (A-B)':>11s}")
    print("-" * 76)
    for key, row in comp.items():
        va = "None" if row["run_a"] is None else f"{row['run_a']:.4f}"
        vb = "None" if row["run_b"] is None else f"{row['run_b']:.4f}"
        vd = "None" if row["diff"] is None else f"{row['diff']:+.4f}"
        print(f"{key:36s} | {va:>10s} | {vb:>10s} | {vd:>11s}")
    return 0


def _cmd_inspect_trace(args: argparse.Namespace) -> int:
    trace_path = Path(args.trace_path)
    if not trace_path.is_file():
        print(f"Error: Trace JSON not found at {trace_path}", file=sys.stderr)
        return 1

    data = json.loads(trace_path.read_text(encoding="utf-8"))
    candidates = data.get("root_cause_candidates", [])[: max(1, int(args.top_k))]
    payload = {
        "trace_path": str(trace_path),
        "schema_version": data.get("schema_version"),
        "run_id": data.get("run_id"),
        "trigger": data.get("trigger"),
        "summary_metrics": data.get("summary_metrics"),
        "top_candidates": candidates,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    trig = data.get("trigger", {})
    print(f"Trace: {trace_path} (schema={data.get('schema_version')}, run_id={data.get('run_id')})")
    print(
        f"Trigger: {trig.get('node_id')} (step={trig.get('step')}, "
        f"anomaly={trig.get('anomaly')}, mode={trig.get('mode')})"
    )
    print(f"Top {len(candidates)} Root-Cause Candidates:")
    for i, c in enumerate(candidates, start=1):
        path_preview = " -> ".join(c.get("causal_path", [])[:4])
        print(
            f"  #{i} {c['node_id']:12s} score={c['score']:.3f}  "
            f"jump={c['pre_divergence_jump']:.3f}  dist={c['distance']}  path={path_preview}..."
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="worldtrace",
        description="Inspect WorldTrace SQLite WAL experiment stores and causal failure traces.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_db = sub.add_parser("inspect-db", help="List runs and query metrics from a RunStore SQLite DB.")
    p_db.add_argument("db_path", help="Path to SQLite RunStore (.db).")
    p_db.add_argument("--run-id", default=None, help="Filter metrics to a specific run_id.")
    p_db.add_argument("--module", default=None, help="Filter metrics to a module (geom/action/horizon/probe).")
    p_db.add_argument("--all-metrics", action="store_true", help="Include full metric rows in output.")
    p_db.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_db.set_defaults(func=_cmd_inspect_db)

    p_cmp = sub.add_parser("compare", help="Compare two runs in a RunStore SQLite DB.")
    p_cmp.add_argument("db_path", help="Path to SQLite RunStore (.db).")
    p_cmp.add_argument("run_a", help="First run_id.")
    p_cmp.add_argument("run_b", help="Second run_id.")
    p_cmp.add_argument("--module", default=None, help="Optional module filter.")
    p_cmp.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_cmp.set_defaults(func=_cmd_compare)

    p_tr = sub.add_parser("inspect-trace", help="Inspect an AgentTrace-style failure attribution JSON.")
    p_tr.add_argument("trace_path", help="Path to failure_trace.json.")
    p_tr.add_argument("--top-k", type=int, default=5, help="Number of top root-cause candidates to show.")
    p_tr.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_tr.set_defaults(func=_cmd_inspect_trace)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
