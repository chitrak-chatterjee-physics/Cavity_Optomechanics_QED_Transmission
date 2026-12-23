"""Smoke tests for config loading, end-to-end pipeline, and plotting helper."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cavity_qed_nm import load_config, run_pipeline
from cavity_qed_nm.config import MPSConfig, TedopaConfig, TimeConfig, WignerGridConfig
from cavity_qed_nm.plotting import plot_benchmark_and_witnesses


def test_load_configs_and_run_pipeline(tmp_path: Path) -> None:
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg.system.n_modes == 2
    assert cfg.system.is_gaussian

    cfg_fast = replace(
        cfg,
        bath=replace(cfg.bath, n_quad_grid=200, n_normal_modes=30),
        time=TimeConfig(t_max=0.2, dt=0.1, tcl2_dt=0.02),
        tedopa=TedopaConfig(chain_length=3),
        mps=MPSConfig(d_system=6, d_bath=3, chi_max=10, eps_trunc=1e-8),
        wigner=WignerGridConfig(x_lim=4.0, p_lim=4.0, n_grid=15),
    )
    res = run_pipeline(cfg_fast, run_mps=True, compute_wigner_negativity=True)
    assert res.exact_gaussian is not None
    assert res.tcl2 is not None
    assert res.divisibility_exact is not None
    assert res.divisibility_tcl2 is not None
    assert res.wigner_negativity_mode0.shape == (3,)
    assert res.wigner_negativity_mode1 is not None

    out_png = tmp_path / "summary.png"
    fig = plot_benchmark_and_witnesses(res, save_path=out_png)
    plt.close(fig)
    assert out_png.exists() and out_png.stat().st_size > 0
