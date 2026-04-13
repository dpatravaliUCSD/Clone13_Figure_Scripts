from __future__ import annotations

from pathlib import Path

from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from smoothed_virus_proximity import (
    compute_smoothed_virus_proximity,
    get_lcmv_abundance,
    run_smoothed_avoidance_screen,
)


INPUT_H5AD_PATH = Path(
    "/mnt/sata1/Dhruv_Analysis_1/2025_10_31_Clone13/combined/final_adata.h5ad"
)
OUTPUT_CSV_PATH = Path(__file__).resolve().parent / "avoidance_outputs_codex.csv"
LCMV_GENES = ("LCMV_GP", "LCMV_NP")
GENE_EXPR_THRESHOLD = 1.0
N_RESAMPLES = 500
MIN_POSITIVE_CELLS = 10
AXIS_KEY = "crypt_villi_axis"
INFECTION_KEY = "infection"
N_AXIS_BINS = 5
SMOOTHING_K = 15
RNG_SEED = 42


def summarize(values, label: str) -> None:
    v = np.asarray(values, dtype=np.float64).ravel()
    finite = v[np.isfinite(v)]
    if finite.size == 0:
        print(f"{label}: no finite values")
        return

    q90 = float(np.quantile(finite, 0.90))
    q95 = float(np.quantile(finite, 0.95))
    q99 = float(np.quantile(finite, 0.99))

    print(f"\n[{label}]")
    print(f"  min={float(np.min(finite)):.6g}")
    print(f"  max={float(np.max(finite)):.6g}")
    print(f"  mean={float(np.mean(finite)):.6g}")
    print(f"  median={float(np.median(finite)):.6g}")
    print(f"  p90={q90:.6g}")
    print(f"  p95={q95:.6g}")
    print(f"  p99={q99:.6g}")


def clip_and_norm(
    values,
    *,
    vmin: float,
    vmax_percentile: float,
) -> tuple[np.ndarray, Normalize, float]:
    v = np.asarray(values, dtype=np.float64).ravel()
    finite = v[np.isfinite(v)]
    if finite.size == 0:
        vmax = vmin + 1e-9
    else:
        vmax = float(np.quantile(finite, vmax_percentile / 100.0))
        if not np.isfinite(vmax) or vmax <= vmin:
            vmax = vmin + 1e-9

    v_clip = np.clip(v, vmin, vmax)
    norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
    return v_clip, norm, vmax


def plot_spatial_panel(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    values_clip: np.ndarray,
    *,
    title: str,
    norm: Normalize,
    point_size: float,
    cmap: str,
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
):
    scatter = ax.scatter(
        x,
        y,
        c=values_clip,
        s=point_size,
        cmap=cmap,
        norm=norm,
        linewidths=0,
        alpha=1.0,
    )
    ax.set_title(title, fontsize=12)
    ax.set_xlim(*x_limits)
    ax.set_ylim(*y_limits)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    return scatter


def main() -> None:
    import matplotlib.pyplot as plt
    import scanpy as sc

    print(f"Loading AnnData from: {INPUT_H5AD_PATH}")
    adata = sc.read_h5ad(INPUT_H5AD_PATH)

    print("Normalizing and log-transforming expression")
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    point_size = 3
    cmap = "viridis"
    vmin = 0.0
    vmax_percentile = 95
    make_single_panel = True
    single_panel_point_size = 2
    make_k_variants = False
    ks_to_plot = (15, 30, 50)

    print("Running smoothed avoidance screen")
    smoothed_df = run_smoothed_avoidance_screen(
        adata,
        genes=None,
        lcmv_genes=LCMV_GENES,
        k=SMOOTHING_K,
        kernel="gaussian",
        gaussian_sigma=None,
        gene_expr_threshold=GENE_EXPR_THRESHOLD,
        crypt_villi_axis_key=AXIS_KEY,
        n_axis_bins=N_AXIS_BINS,
        infection_key=INFECTION_KEY,
        cell_type_key=None,
        n_resamples=N_RESAMPLES,
        min_positive_cells=MIN_POSITIVE_CELLS,
        seed=RNG_SEED,
        use_analytic_null=True,
        estimate_background_median=True,
    )

    print("Computing smoothed virus proximity for diagnostic plots")
    virus_proximity = compute_smoothed_virus_proximity(
        adata,
        lcmv_genes=LCMV_GENES,
        k=SMOOTHING_K,
        kernel="gaussian",
        gaussian_sigma=None,
    )

    smoothed_df.to_csv(OUTPUT_CSV_PATH, index=False)
    print(f"Wrote smoothed avoidance results to: {OUTPUT_CSV_PATH}")

    coords = np.asarray(adata.obsm["X_spatial"], dtype=np.float64)
    if coords.ndim != 2 or coords.shape[0] != adata.n_obs:
        raise ValueError(
            "adata.obsm['X_spatial'] must be (n_cells, 2/3) with n_cells == adata.n_obs"
        )
    if coords.shape[1] < 2:
        raise ValueError("X_spatial must have at least 2 coordinate dimensions")

    x = coords[:, 0]
    y = coords[:, 1]
    x_limits = (float(np.nanmin(x)), float(np.nanmax(x)))
    y_limits = (float(np.nanmin(y)), float(np.nanmax(y)))

    raw_lcmv_abundance = get_lcmv_abundance(adata, lcmv_genes=LCMV_GENES).astype(
        np.float64
    )
    virus_prox = np.asarray(virus_proximity, dtype=np.float64).ravel()
    if virus_prox.shape[0] != adata.n_obs:
        raise ValueError("virus_proximity must have length n_obs")

    summarize(raw_lcmv_abundance, "Raw LCMV abundance")
    summarize(virus_prox, "virus_proximity (smoothed hotspot score)")

    plt.figure(figsize=(6, 4), dpi=300)
    finite = virus_prox[np.isfinite(virus_prox)]
    if finite.size > 0:
        plt.hist(finite, bins=100, color="#2c7bb6", alpha=0.85)
    plt.title("virus_proximity histogram")
    plt.xlabel("virus_proximity")
    plt.ylabel("cell count")
    plt.tight_layout()
    plt.show()

    raw_clip, raw_norm, _ = clip_and_norm(
        raw_lcmv_abundance,
        vmin=vmin,
        vmax_percentile=vmax_percentile,
    )
    prox_clip, prox_norm, _ = clip_and_norm(
        virus_prox,
        vmin=vmin,
        vmax_percentile=vmax_percentile,
    )

    dpi = 300
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=dpi, constrained_layout=True)

    scatter_raw = plot_spatial_panel(
        axes[0],
        x,
        y,
        raw_clip,
        title="Raw LCMV abundance",
        norm=raw_norm,
        point_size=point_size,
        cmap=cmap,
        x_limits=x_limits,
        y_limits=y_limits,
    )
    cb1 = fig.colorbar(scatter_raw, ax=axes[0], fraction=0.046, pad=0.03)
    cb1.ax.tick_params(labelsize=8)
    cb1.set_label("")

    scatter_prox = plot_spatial_panel(
        axes[1],
        x,
        y,
        prox_clip,
        title="Smoothed LCMV hotspot score",
        norm=prox_norm,
        point_size=point_size,
        cmap=cmap,
        x_limits=x_limits,
        y_limits=y_limits,
    )
    cb2 = fig.colorbar(scatter_prox, ax=axes[1], fraction=0.046, pad=0.03)
    cb2.ax.tick_params(labelsize=8)
    cb2.set_label("")
    plt.show()

    if make_single_panel:
        fig2, ax2 = plt.subplots(1, 1, figsize=(6.2, 5.4), dpi=dpi, constrained_layout=True)
        scatter_single = ax2.scatter(
            x,
            y,
            c=prox_clip,
            s=single_panel_point_size,
            cmap=cmap,
            norm=prox_norm,
            linewidths=0,
            alpha=1.0,
        )
        ax2.set_title("Smoothed LCMV hotspot score", fontsize=12)
        ax2.set_xlim(*x_limits)
        ax2.set_ylim(*y_limits)
        ax2.set_aspect("equal")
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.set_xlabel("")
        ax2.set_ylabel("")
        cb = fig2.colorbar(scatter_single, ax=ax2, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=8)
        cb.set_label("")
        plt.show()

    if make_k_variants:
        fig3, axes3 = plt.subplots(
            1,
            len(ks_to_plot),
            figsize=(4.0 * len(ks_to_plot), 4.8),
            dpi=dpi,
            constrained_layout=True,
        )
        if len(ks_to_plot) == 1:
            axes3 = [axes3]

        for ax_k, k in zip(axes3, ks_to_plot):
            vp_k = compute_smoothed_virus_proximity(
                adata,
                coords=coords,
                lcmv_genes=LCMV_GENES,
                k=int(k),
                kernel="gaussian",
                gaussian_sigma=None,
            )
            vp_k = np.asarray(vp_k, dtype=np.float64).ravel()
            vp_clip, vp_norm, _ = clip_and_norm(
                vp_k,
                vmin=vmin,
                vmax_percentile=vmax_percentile,
            )

            scatter_k = plot_spatial_panel(
                ax_k,
                x,
                y,
                vp_clip,
                title=f"Smoothed score (k={k})",
                norm=vp_norm,
                point_size=point_size,
                cmap=cmap,
                x_limits=x_limits,
                y_limits=y_limits,
            )
            cb = fig3.colorbar(scatter_k, ax=ax_k, fraction=0.046, pad=0.03)
            cb.ax.tick_params(labelsize=8)
            cb.set_label("")

        plt.show()


if __name__ == "__main__":
    main()
