"""AgentTrace-style causal rollout graph and backward-BFS root-cause attribution."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "worldtrace.trace.v0.1"
VALID_NODE_TYPES = ("obs", "latent", "action", "probe")
VALID_EDGE_TYPES = ("sequential", "control", "data_dependency")


@dataclass
class TraceNode:
    """Single node in a rollout causal graph."""

    id: str
    kind: str
    step: int
    anomaly: float
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TraceEdge:
    """Typed directed causal edge between two rollout nodes."""

    source: str
    target: str
    edge_type: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RootCauseCandidate:
    """Ranked upstream root-cause candidate discovered via backward BFS."""

    node_id: str
    kind: str
    step: int
    score: float
    anomaly: float
    pre_divergence_jump: float
    normalized_jump: float
    distance: int
    causal_path: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CausalTraceResult:
    """Complete AgentTrace-style attribution graph and root-cause report."""

    schema_version: str
    run_id: str
    trigger: dict[str, Any]
    nodes: list[TraceNode]
    edges: list[TraceEdge]
    root_cause_candidates: list[RootCauseCandidate]
    summary_metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "trigger": self.trigger,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "root_cause_candidates": [c.to_dict() for c in self.root_cause_candidates],
            "summary_metrics": self.summary_metrics,
        }


def _to_1d_float(series: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(series, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("Anomaly series must be non-empty.")
    if not np.isfinite(arr).all():
        raise ValueError("Anomaly series contains NaN or Inf values.")
    return arr


def build_rollout_trace(
    latent_anomalies: Sequence[float] | np.ndarray,
    *,
    action_anomalies: Sequence[float] | np.ndarray | None = None,
    obs_anomalies: Sequence[float] | np.ndarray | None = None,
    probe_anomalies: Sequence[float] | np.ndarray | None = None,
    encoded_mask: Sequence[bool] | np.ndarray | None = None,
    tau: float | None = None,
    z_threshold: float = 2.5,
    max_depth: int = 20,
    top_k: int = 10,
    run_id: str = "unnamed_run",
    trigger_node: str | None = None,
    trigger_kind: str = "auto",
    distance_decay: float = 0.03,
    summary_metrics: dict[str, Any] | None = None,
) -> CausalTraceResult:
    """Build a directed rollout causal graph and run backward BFS root-cause attribution.

    Node types: `obs`, `latent`, `action`, `probe`.
    Edge types:
    - `sequential`: `latent_t -> latent_{t+1}`
    - `control`: `action_t -> latent_{t+1}`
    - `data_dependency`: `obs_t -> latent_t` and `latent_t -> probe_t`
    """
    lat = _to_1d_float(latent_anomalies)
    T = int(lat.size)

    act = None if action_anomalies is None else _to_1d_float(action_anomalies)
    obs = None if obs_anomalies is None else _to_1d_float(obs_anomalies)
    prb = None if probe_anomalies is None else _to_1d_float(probe_anomalies)

    if act is not None and act.size < T - 1:
        raise ValueError(f"`action_anomalies` length ({act.size}) must be >= T - 1 ({T - 1}).")
    if obs is not None and obs.size != T:
        raise ValueError(f"`obs_anomalies` length ({obs.size}) must equal T ({T}).")
    if prb is not None and prb.size != T:
        raise ValueError(f"`probe_anomalies` length ({prb.size}) must equal T ({T}).")

    if encoded_mask is not None:
        enc_mask = np.asarray(encoded_mask, dtype=bool).reshape(-1)
        if enc_mask.size != T:
            raise ValueError(f"`encoded_mask` length ({enc_mask.size}) must equal T ({T}).")
    else:
        enc_mask = np.ones(T, dtype=bool)

    nodes: list[TraceNode] = []
    node_map: dict[str, TraceNode] = {}
    edges: list[TraceEdge] = []

    def _add_node(kind: str, step: int, anomaly: float) -> str:
        nid = f"{kind}_{step}"
        node = TraceNode(id=nid, kind=kind, step=step, anomaly=float(anomaly), metadata={})
        nodes.append(node)
        node_map[nid] = node
        return nid

    for t in range(T):
        _add_node("latent", t, lat[t])
        if obs is not None:
            _add_node("obs", t, obs[t])
            if bool(enc_mask[t]) or t == 0:
                edges.append(TraceEdge(source=f"obs_{t}", target=f"latent_{t}", edge_type="data_dependency"))
        if prb is not None:
            _add_node("probe", t, prb[t])
            edges.append(TraceEdge(source=f"latent_{t}", target=f"probe_{t}", edge_type="data_dependency"))
        if t < T - 1:
            edges.append(TraceEdge(source=f"latent_{t}", target=f"latent_{t + 1}", edge_type="sequential"))
            if act is not None:
                _add_node("action", t, act[t])
                edges.append(TraceEdge(source=f"action_{t}", target=f"latent_{t + 1}", edge_type="control"))

    # Determine divergence trigger node.
    if trigger_node is not None:
        if trigger_node not in node_map:
            raise KeyError(f"`trigger_node` {trigger_node!r} not present in causal graph.")
        trig_id = trigger_node
        trig_mode = "explicit"
        eff_tau = tau
    else:
        if trigger_kind == "auto":
            t_kind = "probe" if prb is not None else "latent"
        elif trigger_kind in ("probe", "latent"):
            t_kind = trigger_kind
            if t_kind == "probe" and prb is None:
                t_kind = "latent"
        else:
            raise ValueError(f"`trigger_kind` must be 'auto', 'probe', or 'latent', got {trigger_kind!r}.")

        series: np.ndarray = prb if (t_kind == "probe" and prb is not None) else lat
        if tau is not None:
            hits = np.flatnonzero(series >= float(tau))
            if hits.size > 0:
                trig_step = int(hits[0])
                trig_mode = "threshold"
            else:
                trig_step = int(np.argmax(series))
                trig_mode = "max_fallback"
            eff_tau = float(tau)
        else:
            med = float(np.median(series))
            mad = float(np.median(np.abs(series - med)))
            std = float(np.std(series))
            scale = max(1.4826 * mad, std, 1e-6)
            z_scores = (series - med) / scale
            hits = np.flatnonzero(z_scores >= float(z_threshold))
            if hits.size > 0:
                trig_step = int(hits[0])
                trig_mode = "auto_zscore"
            else:
                trig_step = int(np.argmax(series))
                trig_mode = "max_fallback"
            eff_tau = float(med + float(z_threshold) * scale)
        trig_id = f"{t_kind}_{trig_step}"

    trig_node = node_map[trig_id]

    # Build reverse adjacency map and parent map for backward BFS.
    parents_map: dict[str, list[str]] = {nid: [] for nid in node_map}
    for e in edges:
        parents_map[e.target].append(e.source)

    visited_dist: dict[str, int] = {trig_id: 0}
    path_to_trigger: dict[str, list[str]] = {trig_id: [trig_id]}
    queue: deque[str] = deque([trig_id])

    while queue:
        curr = queue.popleft()
        d = visited_dist[curr]
        if d >= max_depth:
            continue
        for parent in parents_map[curr]:
            if parent not in visited_dist:
                visited_dist[parent] = d + 1
                path_to_trigger[parent] = [parent] + path_to_trigger[curr]
                queue.append(parent)

    # Pre-compute per-node-type anomaly baselines & scales (up to trigger step).
    series_by_kind: dict[str, np.ndarray] = {"latent": lat}
    if act is not None:
        series_by_kind["action"] = act[: max(T - 1, 1)]
    if obs is not None:
        series_by_kind["obs"] = obs
    if prb is not None:
        series_by_kind["probe"] = prb

    scale_by_kind: dict[str, float] = {}
    baseline_by_kind: dict[str, float] = {}
    for kind, arr in series_by_kind.items():
        upto = arr[: min(arr.size, trig_node.step + 1)]
        std = float(np.std(upto))
        med = float(np.median(upto))
        scale_by_kind[kind] = std if std > 1e-8 else max(float(np.max(np.abs(upto))), 1.0)
        baseline_by_kind[kind] = min(med, float(np.percentile(upto, 25)))

    candidates: list[RootCauseCandidate] = []
    for nid, dist in visited_dist.items():
        if dist == 0:
            continue
        node = node_map[nid]
        arr = series_by_kind[node.kind]
        step = node.step
        val = node.anomaly
        base = baseline_by_kind[node.kind]
        scale = scale_by_kind[node.kind]

        if step > 0 and step < arr.size:
            temporal_jump = max(0.0, float(arr[step] - arr[step - 1]))
        else:
            temporal_jump = max(0.0, float(val - base))

        node_parents = parents_map[nid]
        if len(node_parents) == 0:
            causal_innovation = max(0.0, float(val - base))
            exogenous_bonus = 1.15
        else:
            max_parent_anom = max(node_map[p].anomaly for p in node_parents)
            causal_innovation = max(0.0, float(val - max_parent_anom))
            exogenous_bonus = 1.0

        pre_div_jump = 0.5 * temporal_jump + 0.5 * causal_innovation
        norm_jump = pre_div_jump / scale
        dist_factor = 1.0 / (1.0 + float(distance_decay) * float(dist))
        score = float(norm_jump * dist_factor * exogenous_bonus)

        candidates.append(
            RootCauseCandidate(
                node_id=nid,
                kind=node.kind,
                step=step,
                score=score,
                anomaly=val,
                pre_divergence_jump=float(pre_div_jump),
                normalized_jump=float(norm_jump),
                distance=int(dist),
                causal_path=path_to_trigger[nid],
            )
        )

    candidates.sort(key=lambda c: (c.score, c.pre_divergence_jump, -c.distance), reverse=True)
    ranked = candidates[: max(1, int(top_k))]

    trigger_info = {
        "node_id": trig_id,
        "kind": trig_node.kind,
        "step": trig_node.step,
        "anomaly": trig_node.anomaly,
        "threshold": eff_tau,
        "mode": trig_mode,
        "max_depth": int(max_depth),
    }

    summary = dict(summary_metrics) if summary_metrics is not None else {}
    summary.setdefault("horizon", T)
    summary.setdefault("n_nodes", len(nodes))
    summary.setdefault("n_edges", len(edges))
    summary.setdefault("n_ancestors_visited", len(visited_dist) - 1)
    summary.setdefault("top_root_cause", ranked[0].node_id if ranked else None)
    summary.setdefault("top_root_cause_score", ranked[0].score if ranked else 0.0)

    return CausalTraceResult(
        schema_version=SCHEMA_VERSION,
        run_id=str(run_id),
        trigger=trigger_info,
        nodes=nodes,
        edges=edges,
        root_cause_candidates=ranked,
        summary_metrics=summary,
    )


def export_trace_json(trace_result: CausalTraceResult | dict[str, Any], out_path: str | Path) -> Path:
    """Write a schema-versioned AgentTrace-style attribution JSON file."""
    payload = trace_result.to_dict() if hasattr(trace_result, "to_dict") else dict(trace_result)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
