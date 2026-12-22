"""Tests for worldtrace.stats, worldtrace.store (SQLite WAL), and worldtrace.trace."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import worldtrace as wt


def test_hierarchical_bootstrap_determinism_and_cluster_width() -> None:
    rng = np.random.default_rng(123)
    # 12 episodes with strong within-episode correlation (random episode offsets).
    n_episodes = 12
    steps_per_ep = 25
    ep_means = rng.normal(0.0, 2.0, size=n_episodes)
    values = np.concatenate([m + rng.normal(0.0, 0.05, size=steps_per_ep) for m in ep_means])
    clusters = np.repeat(np.arange(n_episodes), steps_per_ep)

    ci_clustered_1 = wt.stats.hierarchical_bootstrap_ci(values, clusters=clusters, n_boot=1500, seed=7)
    ci_clustered_2 = wt.stats.hierarchical_bootstrap_ci(values, clusters=clusters, n_boot=1500, seed=7)
    ci_naive = wt.stats.hierarchical_bootstrap_ci(values, clusters=None, n_boot=1500, seed=7)

    assert ci_clustered_1 == ci_clustered_2
    assert ci_clustered_1.n_clusters == n_episodes
    assert ci_naive.n_clusters == n_episodes * steps_per_ep
    width_clustered = ci_clustered_1.ci_high - ci_clustered_1.ci_low
    width_naive = ci_naive.ci_high - ci_naive.ci_low
    # Cluster bootstrap preserves episode-level variance and is much wider than naive i.i.d.
    assert width_clustered > width_naive * 2.5


def test_paired_bootstrap_diff_and_tost_equivalence() -> None:
    rng = np.random.default_rng(7)
    n = 100
    clusters = np.repeat(np.arange(20), 5)
    base = rng.normal(5.0, 1.0, size=n)

    # Nearly equivalent pair: difference ~ 0.005 inside [-0.1, +0.1].
    a_eq = base + rng.normal(0.005, 0.02, size=n)
    res_eq = wt.stats.paired_bootstrap_diff(
        a_eq,
        base,
        clusters=clusters,
        n_boot=1000,
        alpha=0.10,
        equiv_margin=0.1,
        seed=0,
    )
    assert res_eq.equivalent is True
    assert res_eq.ci_low > -0.1 and res_eq.ci_high < 0.1

    # Non-equivalent pair: difference ~ 0.5 outside [-0.1, +0.1].
    a_diff = base + rng.normal(0.5, 0.05, size=n)
    res_neq = wt.stats.paired_bootstrap_diff(
        a_diff,
        base,
        clusters=clusters,
        n_boot=1000,
        alpha=0.10,
        equiv_margin=0.1,
        seed=0,
    )
    assert res_neq.equivalent is False
    assert res_neq.diff > 0.35


def test_run_store_sqlite_wal_persistence_query_compare_export(tmp_path: Path) -> None:
    db_path = tmp_path / "runs.db"
    dummy_fig = tmp_path / "plot.pdf"
    dummy_fig.write_bytes(b"%PDF-1.4 dummy content")

    with wt.store.RunStore(db_path) as store:
        assert store.journal_mode() == "wal"
        run_a = store.start_run("jepa_run", model_name="JEPA", config={"lr": 1e-3}, tags=["jepa"])
        run_b = store.start_run("base_run", model_name="Baseline", config={"lr": 1e-3}, tags=["baseline"])

        store.log_metric(run_a, "geom", "erank", 10.5, ci_low=10.1, ci_high=10.9)
        store.log_metric(run_b, "geom", "erank", 6.5, ci_low=6.0, ci_high=7.0)
        store.log_metrics_dict(run_a, "horizon", {"rollout_err": 0.12})
        store.log_metrics_dict(run_b, "horizon", {"rollout_err": 0.45})

        store.register_artifact(run_a, "erank_plot", dummy_fig, kind="figure")
        trace_obj = wt.trace.build_rollout_trace(
            latent_anomalies=[0.0, 0.1, 0.5, 2.0, 4.0],
            action_anomalies=[0.0, 3.0, 0.0, 0.0],
            run_id=run_b,
        )
        store.save_trace(run_b, trace_obj)

    # Reopen from disk to verify persistence.
    with wt.store.RunStore(db_path) as store:
        runs = store.list_runs()
        assert len(runs) == 2
        q = store.query_metrics(run_id=run_a, module="geom", metric_name="erank")
        assert len(q) == 1 and np.isclose(q[0]["value"], 10.5)
        assert np.isclose(q[0]["ci_low"], 10.1)

        comp = store.compare_runs(run_a, run_b)
        assert np.isclose(comp["geom/erank"]["diff"], 4.0)
        assert np.isclose(comp["horizon/rollout_err"]["diff"], -0.33)

        arts = store.get_artifacts(run_a)
        assert len(arts) == 1 and arts[0]["sha256"] is not None
        traces = store.get_traces(run_b)
        assert len(traces) == 1 and traces[0]["schema_version"] == wt.trace.SCHEMA_VERSION

        export_path = store.export_run_json(run_a, tmp_path / "run_a_export.json")
        exported = json.loads(export_path.read_text(encoding="utf-8"))
        assert exported["run"]["run_id"] == run_a
        assert len(exported["metrics"]) == 2
        assert len(exported["artifacts"]) == 1


def test_trace_causal_graph_edges_backward_bfs_and_json_schema(tmp_path: Path) -> None:
    T = 18
    # Inject a sharp exogenous action fault at step t=4; latent & probe errors compound slowly
    # until probe crosses tau=3.0 at t=14 (terminal symptom).
    act_anom = np.zeros(T - 1)
    act_anom[4] = 5.0
    obs_anom = np.zeros(T)
    lat_anom = np.zeros(T)
    for t in range(5, T):
        lat_anom[t] = 0.25 * (t - 4) ** 1.15
    probe_anom = lat_anom * 1.1

    res = wt.trace.build_rollout_trace(
        latent_anomalies=lat_anom,
        action_anomalies=act_anom,
        obs_anomalies=obs_anom,
        probe_anomalies=probe_anom,
        tau=3.0,
        max_depth=20,
        run_id="injected_fault_run",
    )

    node_kinds = {n.kind for n in res.nodes}
    edge_types = {e.edge_type for e in res.edges}
    assert node_kinds == {"obs", "latent", "action", "probe"}
    assert edge_types == {"sequential", "control", "data_dependency"}

    # Trigger is the late divergence symptom, NOT the early root cause.
    assert res.trigger["kind"] == "probe"
    assert res.trigger["step"] >= 12
    assert len(res.root_cause_candidates) > 0
    top = res.root_cause_candidates[0]
    assert top.node_id == "action_4"
    assert top.node_id != res.trigger["node_id"]
    assert top.causal_path[0] == "action_4"
    assert top.causal_path[-1] == res.trigger["node_id"]

    # Also test an injected observation corruption root cause with clean actions.
    obs_fault = np.zeros(T)
    obs_fault[3] = 4.5
    res_obs = wt.trace.build_rollout_trace(
        latent_anomalies=lat_anom,
        action_anomalies=np.zeros(T - 1),
        obs_anomalies=obs_fault,
        probe_anomalies=probe_anom,
        tau=3.0,
        max_depth=20,
        run_id="obs_fault_run",
    )
    assert res_obs.root_cause_candidates[0].node_id == "obs_3"

    # Validate exported JSON schema.
    json_path = wt.trace.export_trace_json(res, tmp_path / "trace.json")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    required_keys = {
        "schema_version",
        "run_id",
        "trigger",
        "nodes",
        "edges",
        "root_cause_candidates",
        "summary_metrics",
    }
    assert required_keys.issubset(data.keys())
    assert data["schema_version"] == wt.trace.SCHEMA_VERSION
    assert data["run_id"] == "injected_fault_run"
