"""Tests for the zero-dependency `worldtrace` JSON CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import worldtrace as wt
from worldtrace import cli


def test_cli_inspect_db_compare_and_inspect_trace_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "cli_demo.db"
    trace_path = tmp_path / "cli_trace.json"

    with wt.store.RunStore(db_path) as store:
        ra = store.start_run("jepa", model_name="JEPA")
        rb = store.start_run("base", model_name="Baseline")
        store.log_metric(ra, "geom", "ep_scaled", 0.12)
        store.log_metric(rb, "geom", "ep_scaled", 0.30)

    tr = wt.trace.build_rollout_trace(
        latent_anomalies=[0.0, 0.0, 0.2, 0.5, 1.2, 2.4, 3.8],
        action_anomalies=[0.0, 4.0, 0.0, 0.0, 0.0, 0.0],
        tau=3.0,
        run_id=rb,
    )
    wt.trace.export_trace_json(tr, trace_path)

    # inspect-db --json
    rc = cli.main(["inspect-db", str(db_path), "--all-metrics", "--json"])
    assert rc == 0
    out_db = json.loads(capsys.readouterr().out)
    assert len(out_db["runs"]) == 2
    assert out_db["metric_count"] == 2

    # compare --json
    rc = cli.main(["compare", str(db_path), ra, rb, "--module", "geom", "--json"])
    assert rc == 0
    out_cmp = json.loads(capsys.readouterr().out)
    assert pytest.approx(out_cmp["comparison"]["geom/ep_scaled"]["diff"], abs=1e-6) == -0.18

    # inspect-trace --json
    rc = cli.main(["inspect-trace", str(trace_path), "--top-k", "3", "--json"])
    assert rc == 0
    out_tr = json.loads(capsys.readouterr().out)
    assert out_tr["top_candidates"][0]["node_id"] == "action_1"

    # Non-JSON human-readable mode also exits 0
    assert cli.main(["inspect-db", str(db_path)]) == 0
    assert cli.main(["compare", str(db_path), ra, rb]) == 0
    assert cli.main(["inspect-trace", str(trace_path)]) == 0
    capsys.readouterr()

    # Missing file returns exit code 1 cleanly
    assert cli.main(["inspect-db", str(tmp_path / "missing.db")]) == 1
    assert cli.main(["inspect-trace", str(tmp_path / "missing.json")]) == 1
