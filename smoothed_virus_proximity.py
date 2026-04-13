"""
Smoothed virus proximity: continuous, neighborhood-smoothed LCMV abundance
per cell (virus "field" or hotspot strength).

Unlike virus_avoidance (distance to single nearest LCMV+ cell), this uses
the level of viral signal smoothed over neighboring cells, so cells in or
near LCMV-abundant hotspots get a high value and isolated LCMV+ cells
contribute less. Use for analyses that should respond to viral density
and spatial clustering of infection.
"""

from __future__ import annotations

import numpy as np
import zlib
from os import PathLike
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.special import ndtr
from typing import Optional, Sequence, Tuple, Literal, Union

# Reuse AnnData expression extraction from virus_avoidance
from virus_avoidance import get_gene_vector


# -----------------------------------------------------------------------------
# LCMV abundance (continuous)
# -----------------------------------------------------------------------------


def get_lcmv_abundance(
    adata,
    lcmv_genes: Tuple[str, ...] = ("LCMV_GP", "LCMV_NP"),
) -> np.ndarray:
    """
    Continuous sum of viral gene expression per cell (same units as adata.X).

    No threshold: every cell gets a value. Use this for smoothing so that
    hotspots (many high-LCMV cells close together) yield high local signal.

    Parameters
    ----------
    adata : AnnData
        AnnData with .X and .var_names.
    lcmv_genes : tuple of str
        Viral gene symbols to sum.

    Returns
    -------
    np.ndarray
        Shape (n_cells,) float64; sum of expression of lcmv_genes per cell.

    Raises
    ------
    ValueError
        If none of lcmv_genes are in adata.var_names.
    """
    var_set = set(adata.var_names)
    genes_to_use = [g for g in lcmv_genes if g in var_set]
    if not genes_to_use:
        raise ValueError(
            f"None of the viral genes {lcmv_genes} found in adata.var_names."
        )
    out = np.zeros(adata.n_obs, dtype=np.float64)
    for g in genes_to_use:
        out += get_gene_vector(adata, g)
    return out


# -----------------------------------------------------------------------------
# Spatial smoothing
# -----------------------------------------------------------------------------


def smooth_spatial(
    values: np.ndarray,
    coords: np.ndarray,
    k: int = 15,
    kernel: Literal["uniform", "gaussian"] = "gaussian",
    gaussian_sigma: Optional[float] = None,
) -> np.ndarray:
    """
    Smooth per-cell values over spatial k-nearest neighbors.

    For each cell, compute a weighted average of `values` over itself and
    its k nearest neighbors (by Euclidean distance in coords). Uniform
    kernel = equal weights; Gaussian = weight by exp(-d^2 / (2 sigma^2)).
    High values in a neighborhood (e.g. LCMV abundance) thus spread into
    nearby cells, creating a local "field" or density.

    Parameters
    ----------
    values : np.ndarray
        Shape (n_cells,) per-cell value to smooth (e.g. LCMV abundance).
    coords : np.ndarray
        Shape (n_cells, 2) or (n_cells, 3) spatial coordinates.
    k : int
        Number of nearest neighbors (including self). Total points per query
        is min(k+1, n_cells) so that the cell itself is included.
    kernel : "uniform" | "gaussian"
        Uniform: all neighbors weighted equally. Gaussian: weight by distance.
    gaussian_sigma : float or None
        Scale for Gaussian kernel. If None, set to median pairwise distance
        among the k-NN (excluding self) so the kernel adapts to local density.

    Returns
    -------
    np.ndarray
        Shape (n_cells,) smoothed values (same units as input).
    """
    values = np.asarray(values, dtype=np.float64).ravel()
    coords = np.asarray(coords, dtype=np.float64)
    n = coords.shape[0]
    if n != values.shape[0]:
        raise ValueError("coords and values must have same length (n_cells).")
    k_use = min(k + 1, n)  # k+1 so we include self in the neighbor set

    tree = cKDTree(coords)
    dists, idx = tree.query(coords, k=k_use)

    # dists, idx: (n_cells, k_use)
    if kernel == "uniform":
        weights = np.ones_like(dists, dtype=np.float64)
    else:
        # Gaussian: weight = exp(-d^2 / (2 sigma^2))
        if gaussian_sigma is None:
            # Use median of (non-zero) distances as scale
            d_flat = dists.ravel()
            d_flat = d_flat[d_flat > 0]
            gaussian_sigma = np.median(d_flat) if len(d_flat) > 0 else 1.0
        weights = np.exp(-(dists ** 2) / (2.0 * gaussian_sigma ** 2))
        weights = np.maximum(weights, 1e-10)  # avoid 0 weights for stability

    # Weighted average per row: sum(values[idx] * weights) / sum(weights)
    weighted_sum = np.sum(values[idx] * weights, axis=1)
    weight_sum = np.sum(weights, axis=1)
    smoothed = np.where(weight_sum > 0, weighted_sum / weight_sum, values)
    return smoothed.astype(np.float64)


# -----------------------------------------------------------------------------
# Smoothed virus proximity
# -----------------------------------------------------------------------------


def compute_smoothed_virus_proximity(
    adata,
    coords: Optional[np.ndarray] = None,
    lcmv_genes: Tuple[str, ...] = ("LCMV_GP", "LCMV_NP"),
    k: int = 15,
    kernel: Literal["uniform", "gaussian"] = "gaussian",
    gaussian_sigma: Optional[float] = None,
) -> np.ndarray:
    """
    Per-cell smoothed LCMV abundance (virus "field" or hotspot strength).

    First sums viral gene expression per cell (continuous), then smooths
    over k nearest spatial neighbors. Cells in or near LCMV-abundant
    hotspots get high values; cells far from any viral signal get low values.
    Single isolated LCMV+ cells contribute only to their immediate neighborhood.

    Parameters
    ----------
    adata : AnnData
        AnnData with .obsm["X_spatial"], .X, .var_names.
    coords : np.ndarray or None
        Spatial coordinates. If None, use adata.obsm["X_spatial"].
    lcmv_genes : tuple of str
        Viral genes to sum for raw abundance.
    k : int
        Number of neighbors for smoothing (same as smooth_spatial).
    kernel : "uniform" | "gaussian"
        Smoothing kernel.
    gaussian_sigma : float or None
        Passed to smooth_spatial if kernel is Gaussian.

    Returns
    -------
    np.ndarray
        Shape (n_cells,) float64. High = in or near a viral hotspot;
        low = far from viral signal. Units are smoothed (sum of LCMV
        expression), same scale as adata.X.
    """
    if coords is None:
        coords = np.asarray(adata.obsm["X_spatial"], dtype=np.float64)
    if coords.shape[0] != adata.n_obs:
        raise ValueError(
            "coords length must match adata.n_obs; "
            f"got {coords.shape[0]} vs {adata.n_obs}."
        )
    abundance = get_lcmv_abundance(adata, lcmv_genes=lcmv_genes)
    return smooth_spatial(
        abundance,
        coords,
        k=k,
        kernel=kernel,
        gaussian_sigma=gaussian_sigma,
    )


# -----------------------------------------------------------------------------
# Fast whole-panel helpers
# -----------------------------------------------------------------------------


def _prepare_expression_source(adata):
    """
    Return an expression matrix optimized for repeated gene-column access.

    Dense matrices are returned as-is; sparse matrices are converted once to
    CSC so screen-style repeated column extraction is efficient.
    """
    x = adata.X
    if sparse.issparse(x):
        return x if sparse.isspmatrix_csc(x) else x.tocsc()
    return np.asarray(x)


def _get_gene_vector_from_source(expr_source, gene_idx: int) -> np.ndarray:
    """Extract one gene column from a pre-prepared expression source."""
    if sparse.issparse(expr_source):
        return np.asarray(expr_source[:, gene_idx].toarray().ravel())
    return np.asarray(expr_source[:, gene_idx]).ravel()


def _make_gene_rng(seed: Optional[int], gene: str) -> np.random.Generator:
    """
    Build a reproducible, order-independent RNG for one gene.

    This avoids dependence on the order genes are screened in, which the
    legacy shared-RNG loop does not guarantee.
    """
    if seed is None:
        return np.random.default_rng()
    gene_hash = int(zlib.crc32(gene.encode("utf-8")))
    return np.random.default_rng(np.random.SeedSequence([int(seed), gene_hash]))


def _analytic_matched_background_null(
    positive_mask: np.ndarray,
    virus_proximity: np.ndarray,
    strata: np.ndarray,
    stratum_sizes: np.ndarray,
    stratum_proximity_sum: np.ndarray,
    stratum_proximity_sumsq: np.ndarray,
) -> Tuple[int, float, float]:
    """
    Exact matched-background mean and finite-population null std.

    For each stratum, background cells are sampled uniformly without
    replacement from the gene-negative pool, with the same number of draws as
    gene-positive cells in that stratum (capped by pool size). The returned
    mean is the exact expectation of that matched background mean; the returned
    std is the exact standard deviation of the matched background mean under
    finite-population sampling.
    """
    n_strata = len(stratum_sizes)
    pos_strata = strata[positive_mask]
    pos_values = virus_proximity[positive_mask]

    counts_pos = np.bincount(pos_strata, minlength=n_strata)
    sum_pos = np.bincount(pos_strata, weights=pos_values, minlength=n_strata)
    sumsq_pos = np.bincount(
        pos_strata, weights=pos_values * pos_values, minlength=n_strata
    )

    pool_sizes = stratum_sizes - counts_pos
    draws = np.minimum(counts_pos, pool_sizes)
    total_draws = int(np.sum(draws))
    if total_draws == 0:
        return 0, np.nan, np.nan

    pool_sum = stratum_proximity_sum - sum_pos
    pool_sumsq = stratum_proximity_sumsq - sumsq_pos

    pool_mean = np.divide(
        pool_sum,
        pool_sizes,
        out=np.full(n_strata, np.nan, dtype=np.float64),
        where=pool_sizes > 0,
    )
    mean_bg = float(np.sum(draws * pool_mean) / total_draws)

    valid_var = (pool_sizes > 1) & (draws > 0)
    sample_var = np.zeros(n_strata, dtype=np.float64)
    numer = np.zeros(n_strata, dtype=np.float64)
    numer[valid_var] = (
        pool_sumsq[valid_var]
        - (pool_sum[valid_var] ** 2) / pool_sizes[valid_var]
    )
    sample_var[valid_var] = numer[valid_var] / (pool_sizes[valid_var] - 1)

    var_terms = np.zeros(n_strata, dtype=np.float64)
    var_terms[valid_var] = (
        draws[valid_var]
        * (pool_sizes[valid_var] - draws[valid_var])
        / (pool_sizes[valid_var] - 1)
        * sample_var[valid_var]
    )
    null_std = float(np.sqrt(np.sum(var_terms)) / total_draws)
    return total_draws, mean_bg, null_std


def gene_avoidance_score_smoothed_fast(
    adata,
    gene: str,
    virus_proximity: np.ndarray,
    strata: np.ndarray,
    *,
    gene_expr_threshold: float = 1.0,
    n_resamples: int = 500,
    min_positive_cells: int = 10,
    seed: Optional[int] = 42,
    expression_source=None,
    gene_to_col: Optional[dict] = None,
    stratum_sizes: Optional[np.ndarray] = None,
    stratum_proximity_sum: Optional[np.ndarray] = None,
    stratum_proximity_sumsq: Optional[np.ndarray] = None,
    estimate_background_median: bool = True,
) -> dict:
    """
    Faster smoothed avoidance score for large gene panels.

    This keeps the gene-positive summary exact, replaces the resampled null
    with the exact matched-background mean and finite-population variance, and
    optionally estimates the background median from a single order-independent
    matched sample. In practice this removes the 500x per-gene Monte Carlo
    bottleneck while staying close to the legacy scores.
    """
    from virus_avoidance import sample_matched_background

    virus_proximity = np.asarray(virus_proximity, dtype=np.float64).ravel()
    strata = np.asarray(strata)
    if expression_source is None:
        expression_source = _prepare_expression_source(adata)
    if gene_to_col is None:
        gene_to_col = {str(g): i for i, g in enumerate(adata.var_names)}
    if gene not in gene_to_col:
        return _empty_smoothed_result(gene, "gene_missing")

    if stratum_sizes is None:
        stratum_sizes = np.bincount(strata)
    if stratum_proximity_sum is None:
        stratum_proximity_sum = np.bincount(strata, weights=virus_proximity)
    if stratum_proximity_sumsq is None:
        stratum_proximity_sumsq = np.bincount(
            strata, weights=virus_proximity * virus_proximity
        )

    gene_idx = gene_to_col[gene]
    expr = _get_gene_vector_from_source(expression_source, gene_idx)
    positive_mask = expr >= gene_expr_threshold
    n_positive = int(np.sum(positive_mask))
    if n_positive < min_positive_cells:
        return _empty_smoothed_result(gene, "too_few_positive", n_positive=n_positive)

    prox_pos = virus_proximity[positive_mask]
    mean_pos = float(np.mean(prox_pos))
    median_pos = float(np.median(prox_pos))

    n_bg, mean_bg, null_std = _analytic_matched_background_null(
        positive_mask,
        virus_proximity,
        strata,
        stratum_sizes,
        stratum_proximity_sum,
        stratum_proximity_sumsq,
    )
    if n_bg == 0 or not np.isfinite(mean_bg):
        return _empty_smoothed_result(gene, "empty_background")

    if estimate_background_median:
        bg_rng = _make_gene_rng(seed, gene)
        bg_mask = sample_matched_background(
            positive_mask, strata, bg_rng, exclude_mask=None
        )
        if int(np.sum(bg_mask)) == 0:
            return _empty_smoothed_result(gene, "empty_background")
        median_bg = float(np.median(virus_proximity[bg_mask]))
    else:
        median_bg = np.nan

    avoidance_score = mean_bg - mean_pos
    avoidance_score_median = (
        median_bg - median_pos if np.isfinite(median_bg) else np.nan
    )

    if null_std > 0:
        zscore = float((mean_pos - mean_bg) / null_std)
        pvalue = float(ndtr(zscore))
    else:
        zscore = 0.0 if mean_pos == mean_bg else np.nan
        pvalue = 0.5 if mean_pos == mean_bg else np.nan

    pvalue_reported = (
        float(
            np.clip(
                pvalue,
                1.0 / (n_resamples + 1),
                1.0 - 1.0 / (n_resamples + 1),
            )
        )
        if np.isfinite(pvalue)
        else np.nan
    )

    return {
        "gene": gene,
        "n_positive": n_positive,
        "mean_proximity_positive": mean_pos,
        "mean_proximity_background": mean_bg,
        "median_proximity_positive": median_pos,
        "median_proximity_background": median_bg,
        "avoidance_score": avoidance_score,
        "avoidance_score_median": avoidance_score_median,
        "resampling_pvalue_one_sided": pvalue,
        "resampling_pvalue_reported": pvalue_reported,
        "resampling_zscore": zscore,
    }


def run_smoothed_avoidance_screen(
    adata,
    genes: Optional[Sequence[str]] = None,
    coords: Optional[np.ndarray] = None,
    lcmv_genes: Tuple[str, ...] = ("LCMV_GP", "LCMV_NP"),
    k: int = 15,
    kernel: Literal["uniform", "gaussian"] = "gaussian",
    gaussian_sigma: Optional[float] = None,
    gene_expr_threshold: float = 1.0,
    crypt_villi_axis_key: str = "crypt_villi_axis",
    n_axis_bins: int = 5,
    infection_key: Optional[str] = "infection",
    cell_type_key: Optional[str] = None,
    n_resamples: int = 500,
    min_positive_cells: int = 10,
    seed: Optional[int] = 42,
    use_analytic_null: bool = True,
    estimate_background_median: bool = True,
):
    """
    Run smoothed-virus avoidance across many genes.

    `use_analytic_null=True` is the fast path intended for full-panel screens:
    virus proximity, strata, expression access, and per-stratum proximity
    summaries are computed once, and the per-gene null is evaluated in closed
    form instead of via repeated matched-background resampling.

    Set `use_analytic_null=False` to recover the legacy Monte Carlo scorer.
    """
    import pandas as pd
    from virus_avoidance import make_matching_strata

    virus_proximity = compute_smoothed_virus_proximity(
        adata,
        coords=coords,
        lcmv_genes=lcmv_genes,
        k=k,
        kernel=kernel,
        gaussian_sigma=gaussian_sigma,
    )
    strata = make_matching_strata(
        adata,
        crypt_villi_axis_key=crypt_villi_axis_key,
        n_axis_bins=n_axis_bins,
        infection_key=infection_key,
        cell_type_key=cell_type_key,
    )
    strata = np.asarray(strata, dtype=np.int64)
    if strata.ndim != 1 or strata.shape[0] != adata.n_obs:
        raise ValueError("strata must be a 1D array with one entry per cell.")
    # Re-encode to a dense 0..n_strata-1 range so bincount-based summaries are safe.
    _, strata = np.unique(strata, return_inverse=True)

    if genes is None:
        genes = list(adata.var_names)
    genes = [g for g in genes if g not in lcmv_genes]
    if not genes:
        return pd.DataFrame()

    if not use_analytic_null:
        rng = np.random.default_rng(seed)
        rows = []
        for gene in genes:
            rows.append(
                gene_avoidance_score_smoothed(
                    adata,
                    gene,
                    virus_proximity,
                    strata,
                    rng,
                    gene_expr_threshold=gene_expr_threshold,
                    n_resamples=n_resamples,
                    min_positive_cells=min_positive_cells,
                )
            )
    else:
        expression_source = _prepare_expression_source(adata)
        gene_to_col = {str(g): i for i, g in enumerate(adata.var_names)}
        virus_proximity = np.asarray(virus_proximity, dtype=np.float64).ravel()
        stratum_sizes = np.bincount(strata)
        stratum_proximity_sum = np.bincount(strata, weights=virus_proximity)
        stratum_proximity_sumsq = np.bincount(
            strata, weights=virus_proximity * virus_proximity
        )

        rows = []
        for gene in genes:
            rows.append(
                gene_avoidance_score_smoothed_fast(
                    adata,
                    gene,
                    virus_proximity,
                    strata,
                    gene_expr_threshold=gene_expr_threshold,
                    n_resamples=n_resamples,
                    min_positive_cells=min_positive_cells,
                    seed=seed,
                    expression_source=expression_source,
                    gene_to_col=gene_to_col,
                    stratum_sizes=stratum_sizes,
                    stratum_proximity_sum=stratum_proximity_sum,
                    stratum_proximity_sumsq=stratum_proximity_sumsq,
                    estimate_background_median=estimate_background_median,
                )
            )

    df = pd.DataFrame(rows)
    df = df.sort_values(
        "avoidance_score", ascending=False, na_position="last"
    ).reset_index(drop=True)
    return df


def compare_smoothed_results_to_ground_truth(
    results,
    ground_truth: Union[str, PathLike, "pd.DataFrame"] = "proximity_ground_truths.csv",
    columns: Tuple[str, ...] = (
        "n_positive",
        "mean_proximity_positive",
        "mean_proximity_background",
        "median_proximity_positive",
        "median_proximity_background",
        "avoidance_score",
        "avoidance_score_median",
        "resampling_pvalue_one_sided",
        "resampling_pvalue_reported",
        "resampling_zscore",
    ),
):
    """
    Compare a smoothed-screen result table to saved ground-truth values.

    Returns one row per overlapping gene with `<metric>_delta` and
    `<metric>_abs_delta` columns so drift can be inspected directly.
    """
    import pandas as pd

    if isinstance(results, pd.DataFrame):
        results_df = results.copy()
    else:
        results_df = pd.DataFrame(results)

    if isinstance(ground_truth, pd.DataFrame):
        ground_truth_df = ground_truth.copy()
    else:
        ground_truth_df = pd.read_csv(ground_truth)

    merged = ground_truth_df.merge(
        results_df, on="gene", suffixes=("_ground_truth", "_candidate")
    )
    for col in columns:
        gt_col = f"{col}_ground_truth"
        cand_col = f"{col}_candidate"
        if gt_col not in merged.columns or cand_col not in merged.columns:
            continue
        delta = merged[cand_col] - merged[gt_col]
        merged[f"{col}_delta"] = delta
        merged[f"{col}_abs_delta"] = np.abs(delta)
    return merged


# -----------------------------------------------------------------------------
# Optional: avoidance-style score using smoothed proximity (low = avoided)
# -----------------------------------------------------------------------------


def gene_avoidance_score_smoothed(
    adata,
    gene: str,
    virus_proximity: np.ndarray,
    strata: np.ndarray,
    rng: np.random.Generator,
    *,
    gene_expr_threshold: float = 1.0,
    n_resamples: int = 500,
    min_positive_cells: int = 10,
) -> dict:
    """
    Virus avoidance metric using smoothed proximity instead of nearest distance.

    "Avoidance" here means gene-positive cells have *lower* mean virus_proximity
    than stratum-matched background (they sit in less viral-rich neighborhoods).
    Same logic as virus_avoidance.gene_avoidance_score but the score is
    (background_mean_proximity - gene_positive_mean_proximity) so positive
    => gene+ cells in lower viral field => avoidance.

    Parameters
    ----------
    adata : AnnData
        AnnData with .X, .var_names.
    gene : str
        Gene symbol.
    virus_proximity : np.ndarray
        Shape (n_cells,) from compute_smoothed_virus_proximity.
    strata : np.ndarray
        Integer stratum per cell (e.g. from virus_avoidance.make_matching_strata).
    rng : np.random.Generator
        Random generator.
    gene_expr_threshold : float
        Expression >= this => gene-positive.
    n_resamples : int
        Resamples for null distribution.
    min_positive_cells : int
        Skip gene if fewer gene+ cells.

    Returns
    -------
    dict
        gene, n_positive, mean_proximity_positive, mean_proximity_background,
        avoidance_score (positive = gene+ in lower viral field), p-value and
        z-score from resampling (one-sided: gene+ lower than null).
    """
    from virus_avoidance import get_gene_vector, sample_matched_background

    try:
        expr = get_gene_vector(adata, gene)
    except KeyError:
        return _empty_smoothed_result(gene, "gene_missing")

    positive_mask = expr >= gene_expr_threshold
    n_positive = int(np.sum(positive_mask))
    if n_positive < min_positive_cells:
        return _empty_smoothed_result(gene, "too_few_positive", n_positive=n_positive)

    prox_pos = virus_proximity[positive_mask]
    mean_pos = float(np.mean(prox_pos))
    median_pos = float(np.median(prox_pos))

    # Matched background (no exclude_mask by default for smoothed metric)
    bg_mask = sample_matched_background(
        positive_mask, strata, rng, exclude_mask=None
    )
    n_bg = np.sum(bg_mask)
    if n_bg == 0:
        return _empty_smoothed_result(gene, "empty_background")

    prox_bg = virus_proximity[bg_mask]
    mean_bg = float(np.mean(prox_bg))
    median_bg = float(np.median(prox_bg))
    # Avoidance = background - gene+ (positive when gene+ are in lower viral field)
    avoidance_score = mean_bg - mean_pos
    avoidance_score_median = median_bg - median_pos

    # Null: distribution of mean proximity of matched backgrounds
    null_means = np.zeros(n_resamples)
    for i in range(n_resamples):
        bg_m = sample_matched_background(
            positive_mask, strata, rng, exclude_mask=None
        )
        if np.sum(bg_m) > 0:
            null_means[i] = np.mean(virus_proximity[bg_m])
        else:
            null_means[i] = np.nan
    null_means = null_means[~np.isnan(null_means)]
    if len(null_means) == 0:
        pvalue = np.nan
        pvalue_reported = np.nan
        zscore = np.nan
    else:
        # One-sided: gene+ *lower* than background => avoidance
        # p = proportion of null means <= observed gene+ mean
        pvalue = float(np.mean(null_means <= mean_pos))
        n_valid = len(null_means)
        pvalue_reported = np.clip(
            pvalue, 1.0 / (n_valid + 1), 1.0 - 1.0 / (n_valid + 1)
        )
        null_mean = np.mean(null_means)
        null_std = np.std(null_means)
        zscore = (
            float((mean_pos - null_mean) / null_std)
            if null_std > 0
            else (0.0 if mean_pos == null_mean else np.nan)
        )

    return {
        "gene": gene,
        "n_positive": n_positive,
        "mean_proximity_positive": mean_pos,
        "mean_proximity_background": mean_bg,
        "median_proximity_positive": median_pos,
        "median_proximity_background": median_bg,
        "avoidance_score": avoidance_score,
        "avoidance_score_median": avoidance_score_median,
        "resampling_pvalue_one_sided": pvalue,
        "resampling_pvalue_reported": pvalue_reported,
        "resampling_zscore": zscore,
    }


def _empty_smoothed_result(
    gene: str, reason: str, n_positive: Optional[int] = None
) -> dict:
    """Placeholder result when analysis is skipped."""
    return {
        "gene": gene,
        "n_positive": n_positive if n_positive is not None else 0,
        "mean_proximity_positive": np.nan,
        "mean_proximity_background": np.nan,
        "median_proximity_positive": np.nan,
        "median_proximity_background": np.nan,
        "avoidance_score": np.nan,
        "avoidance_score_median": np.nan,
        "resampling_pvalue_one_sided": np.nan,
        "resampling_pvalue_reported": np.nan,
        "resampling_zscore": np.nan,
    }


# -----------------------------------------------------------------------------
# Usage
# -----------------------------------------------------------------------------
#
# # Per-cell smoothed viral "field" (high = in/near LCMV hotspot):
# from smoothed_virus_proximity import compute_smoothed_virus_proximity
# virus_proximity = compute_smoothed_virus_proximity(
#     adata,
#     lcmv_genes=("LCMV_GP", "LCMV_NP"),
#     k=15,
#     kernel="gaussian",
# )
#
# # Optional: avoidance score using this metric (gene+ in lower viral field?)
# from virus_avoidance import make_matching_strata
# strata = make_matching_strata(adata, ...)
# rng = np.random.default_rng(42)
# result = gene_avoidance_score_smoothed(
#     adata, "Cxcl13", virus_proximity, strata, rng,
# )
#
# # Fast whole-panel screen (analytic matched-background null):
# from smoothed_virus_proximity import (
#     run_smoothed_avoidance_screen,
#     compare_smoothed_results_to_ground_truth,
# )
# fast_df = run_smoothed_avoidance_screen(
#     adata,
#     genes=None,  # all genes except the LCMV genes
#     k=15,
#     kernel="gaussian",
#     gene_expr_threshold=1.0,
#     n_resamples=500,  # used only for reported p-value clipping
#     seed=42,
#     use_analytic_null=True,
# )
# validation_df = compare_smoothed_results_to_ground_truth(
#     fast_df, "proximity_ground_truths.csv"
# )
