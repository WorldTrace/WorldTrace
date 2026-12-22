"""Tests for worldtrace.plot publication-ready matplotlib helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

import worldtrace as wt


def test_style_context_pdf_fonttype_and_no_global_mutation() -> None:
    orig_fonttype = mpl.rcParams["pdf.fonttype"]
    orig_top_spine = mpl.rcParams["axes.spines.top"]

    with wt.plot.style_context():
        assert mpl.rcParams["pdf.fonttype"] == 42
        assert mpl.rcParams["ps.fonttype"] == 42
        assert mpl.rcParams["svg.fonttype"] == "none"
        assert mpl.rcParams["axes.spines.top"] is False
        assert mpl.rcParams["axes.spines.right"] is False

    assert mpl.rcParams["pdf.fonttype"] == orig_fonttype
    assert mpl.rcParams["axes.spines.top"] == orig_top_spine


def test_all_plot_functions_return_fig_ax_and_honor_external_ax(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    z_a = rng.standard_normal((150, 8))
    z_b = rng.standard_normal((150, 8)) * 1.5 + 0.5

    ar_a = wt.geom.alpha_req(z_a)
    ar_b = wt.geom.alpha_req(z_b)
    sr_a = wt.geom.sigreg_epps_pulley(z_a, num_slices=32, seed=0)
    sr_b = wt.geom.sigreg_epps_pulley(z_b, num_slices=32, seed=0)
    tg_a = wt.geom.trajectory_geometry(rng.standard_normal((20, 4)))
    ci_a = wt.stats.hierarchical_bootstrap_ci(rng.normal(0.5, 0.1, size=20), n_boot=200, seed=0)
    ci_b = wt.stats.hierarchical_bootstrap_ci(rng.normal(0.8, 0.1, size=20), n_boot=200, seed=0)

    sub_a = wt.action.SubspaceAlignmentResult(0.8, 0.7, 0.9, 3.0, 3.5, 3, 3, 5)
    sub_b = wt.action.SubspaceAlignmentResult(0.4, 0.5, 0.6, 2.0, 2.5, 2, 2, 5)
    hm = wt.action.DivergenceHeatmapResult(
        matrix=np.abs(rng.standard_normal((3, 6))),
        horizons=[1, 2, 3, 4, 5, 6],
        action_dims=[0, 1, 2],
        action_deltas=np.ones(3),
    )
    handoff = wt.horizon.HybridHandoffResult(
        handoff_steps=[6, 12, 24],
        mean_errors={6: 0.1, 12: 0.25, 24: 0.5},
        final_errors={6: 0.15, 12: 0.35, 24: 0.8},
        error_curves={6: np.zeros(25), 12: np.zeros(25), 24: np.zeros(25)},
        trajectories={},
    )
    outage = wt.horizon.OutageRecoveryResult(
        outage_lengths=[4, 8],
        recovery_window=6,
        outage_start=2,
        peak_outage_errors={4: 0.4, 8: 0.9},
        recovery_curves={4: np.linspace(0.3, 0.05, 6), 8: np.linspace(0.7, 0.1, 6)},
        full_error_curves={},
        snap_back_ratios={4: 0.125, 8: 0.11},
    )
    rep = wt.horizon.objective_mismatch_report([0.1, 0.2, 0.4], [0.5, 0.3, 0.1], n_boot=200, seed=0)
    decomp = wt.probe.residual_decomposition(
        rng.standard_normal((24, 2)),
        rng.standard_normal((24, 2)),
        rng.standard_normal((24, 2)),
        n_bins=4,
    )

    calls = [
        lambda ax=None: wt.plot.metric_bars(["JEPA", "Baseline"], [ci_a, ci_b], ax=ax),
        lambda ax=None: wt.plot.trajectory_geometry({"JEPA": tg_a}, ax=ax),
        lambda ax=None: wt.plot.eigen_spectrum({"JEPA": ar_a, "Baseline": ar_b}, ax=ax),
        lambda ax=None: wt.plot.sigreg_comparison({"JEPA": sr_a, "Baseline": sr_b}, ax=ax),
        lambda ax=None: wt.plot.action_divergence_heatmap(hm, ax=ax),
        lambda ax=None: wt.plot.subspace_alignment_bars({"JEPA": sub_a, "Baseline": sub_b}, ax=ax),
        lambda ax=None: wt.plot.hybrid_handoff_curve({"JEPA": handoff}, ax=ax),
        lambda ax=None: wt.plot.outage_recovery_curve(outage, ax=ax),
        lambda ax=None: wt.plot.ol_vs_cl_scatter([0.1, 0.2, 0.4], [0.5, 0.3, 0.1], model_names=["a", "b", "c"], report=rep, ax=ax),
        lambda ax=None: wt.plot.residual_saturation({"JEPA": decomp}, ax=ax),
    ]

    last_fig = None
    for fn in calls:
        fig, ax = fn(ax=None)
        assert isinstance(fig, mpl.figure.Figure)
        assert isinstance(ax, mpl.axes.Axes)
        last_fig = fig

        ext_fig, ext_ax = plt.subplots()
        ret_fig, ret_ax = fn(ax=ext_ax)
        assert ret_fig is ext_fig
        assert ret_ax is ext_ax
        plt.close(ext_fig)
        if fig is not last_fig:
            plt.close(fig)

    assert last_fig is not None
    paths = wt.plot.save_fig(last_fig, tmp_path / "test_export", formats=("pdf", "svg", "png"))
    plt.close("all")
    assert len(paths) == 3
    for p in paths:
        assert p.exists() and p.stat().st_size > 0
