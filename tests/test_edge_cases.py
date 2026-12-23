"""Boundary, NaN/Inf fuzzing, introspection, and multi-process SQLite WAL concurrency tests."""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

import numpy as np
import pytest
import torch

import worldtrace as wt


def _sqlite_worker(db_path_str: str, worker_id: int, n_metrics: int) -> None:
    """Spawn-safe top-level worker writing concurrently to a shared SQLite WAL RunStore."""
    with wt.store.RunStore(db_path_str) as store:
        rid = store.start_run(f"worker_{worker_id}", model_name=f"M{worker_id}")
        for step in range(n_metrics):
            store.log_metric(rid, "geom", "erank", float(worker_id + 0.01 * step), step=step)


def test_nan_and_inf_inputs_raise_clear_value_errors() -> None:
    z_nan = np.ones((20, 4))
    z_nan[3, 1] = np.nan
    z_inf = np.ones((20, 4))
    z_inf[5, 2] = np.inf

    for bad in (z_nan, z_inf):
        with pytest.raises(ValueError, match="NaN or Inf"):
            wt.geom.effective_rank(bad)
        with pytest.raises(ValueError, match="NaN or Inf"):
            wt.geom.sigreg_epps_pulley(bad, num_slices=16)
        with pytest.raises(ValueError, match="NaN or Inf"):
            wt.geom.trajectory_geometry(bad)
        with pytest.raises(ValueError, match="NaN or Inf"):
            wt.geom.alpha_req(bad)

    with pytest.raises(ValueError, match="NaN or Inf"):
        wt.action.subspace_alignment(np.eye(3), np.array([[np.nan], [0.0], [0.0]]), np.eye(3), np.ones(3))
    with pytest.raises(ValueError, match="NaN or Inf"):
        wt.horizon.compounding_error_ratio([0.1, np.nan, 0.3])
    with pytest.raises(ValueError, match="NaN or Inf"):
        wt.probe.fit_probe(wt.probe.LinearProbe(4, 2), z_nan, np.zeros((20, 2)), epochs=5)
    with pytest.raises(ValueError, match="NaN or Inf"):
        wt.probe.residual_decomposition(np.zeros((5, 2)), np.zeros((5, 2)), np.full((5, 2), np.inf))
    with pytest.raises(ValueError, match="NaN or Inf"):
        wt.trace.build_rollout_trace([0.0, np.nan, 1.0])


def test_t1_t2_batch1_and_zero_norm_boundaries() -> None:
    model = wt.CallableAdapter(
        encode_fn=lambda obs: obs,
        step_fn=lambda z, a: z,
        probe_fn=lambda z: z,
    )
    wrapped = wt.wrap_adapter(model)

    # T = 1 rollout succeeds and summarizes cleanly
    r1 = wrapped.rollout(torch.ones(1, 4), actions=None)
    assert r1.horizon == 1
    summ = r1.summary()
    assert summ["horizon"] == 1 and summ["latents_shape"] == [1, 4] and summ["n_encoded_steps"] == 1

    # T = 1 rejected cleanly by trajectory_geometry and outage_recovery_sweep
    with pytest.raises(ValueError, match="T >= 2"):
        wt.geom.trajectory_geometry(r1.latents)
    with pytest.raises(ValueError, match="T >= 2"):
        wt.horizon.outage_recovery_sweep(wrapped, torch.ones(1, 4), actions=None)

    # T = 2 trajectory_geometry returns empty curvature cleanly without crashing
    g2 = wt.geom.trajectory_geometry(torch.tensor([[0.0, 0.0], [1.0, 0.0]]))
    assert g2.curvature.size == 0
    assert np.isclose(g2.straightness, 1.0)
    assert g2.mean_curvature == 0.0

    # Zero reward gradient and all-zero latents stay finite and bounded
    sa = wt.action.subspace_alignment(np.eye(3), np.eye(3, 1), np.eye(1, 3), np.zeros(3))
    assert sa.rcf == 0.0 and sa.rof == 0.0 and 0.0 <= sa.ocf <= 1.0
    er0 = wt.geom.effective_rank(np.zeros((20, 4)))
    assert er0.erank == 0.0 and er0.erank_norm == 0.0


def test_adapter_describe_introspection_helper() -> None:
    ca = wt.CallableAdapter(
        encode_fn=lambda obs: obs,
        step_fn=lambda z, a: z,
        probe_fn=lambda z: z,
        plan_fn=lambda z, goal=None: z,
        is_differentiable=False,
    )
    info = wt.describe_adapter(ca)
    assert info["model_type"] == "CallableAdapter"
    assert info["is_differentiable"] is False
    assert info["has_probe"] is True
    assert info["has_plan"] is True
    assert info["has_encode_state"] is False
    assert info["step_takes_action"] is True


def test_sqlite_wal_multiprocess_concurrency(tmp_path: Path) -> None:
    db_path = tmp_path / "concurrent_wal.db"
    # Pre-initialize schema so WAL mode is enabled before spawning writers.
    with wt.store.RunStore(db_path) as store:
        assert store.journal_mode() == "wal"

    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(target=_sqlite_worker, args=(str(db_path), w, 15))
        for w in range(3)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0

    with wt.store.RunStore(db_path) as store:
        runs = store.list_runs()
        metrics = store.query_metrics(module="geom", metric_name="erank")
        assert len(runs) == 3
        assert len(metrics) == 45
