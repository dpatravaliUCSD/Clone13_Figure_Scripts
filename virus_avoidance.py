"""
Spatial virus avoidance analysis for Xenium / AnnData data.

Identifies genes whose expressing cells are spatially DEPLETED near LCMV+ cells
(distance-based analysis preserving tissue geometry). Not a global autocorrelation
metric (e.g. Moran's I); compares gene-positive cell distances to LCMV vs.
stratum-matched background.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
from typing import Optional, Sequence, Tuple, Union

# -----------------------------------------------------------------------------
# 1. Gene expression vector
# -----------------------------------------------------------------------------


def get_gene_vector(adata, gene: str) -> np.ndarray:
    """
    Return a dense 1D numpy array of expression values for a single gene.

    Safely handles both sparse and dense AnnData .X matrices. Uses .var_names
    to look up the gene column.

    Parameters
    ----------
    adata : AnnData
        AnnData object with .X (cells x genes) and .var_names.
    gene : str
        Gene symbol (must be in adata.var_names).

    Returns
    -------
    np.ndarray
        Shape (n_cells,) float64 expression vector.

    Raises
    ------
    KeyError
        If gene is not in adata.var_names.
    """
    if gene not in adata.var_names:
        raise KeyError(f"Gene '{gene}' not found in adata.var_names")
    col = np.where(adata.var_names == gene)[0][0]
    x = adata.X
    if sparse.issparse(x):
        # Sparse: extract column and convert to dense 1D
        v = x[:, col]
        return np.asarray(v.toarray().ravel(), dtype=np.float64)
    return np.asarray(x[:, col].ravel(), dtype=np.float64)


# -----------------------------------------------------------------------------
# 2. LCMV+ cell mask
# -----------------------------------------------------------------------------


def get_lcmv_mask(
    adata,
    lcmv_genes: Tuple[str, ...] = ("LCMV_GP", "LCMV_NP"),
    min_expr: float = 1.0,
) -> np.ndarray:
    """
    Define LCMV+ cells by summed viral gene expression.

    A cell is LCMV+ if the sum of expression across the given viral genes
    is >= min_expr. Uses the same sparse-safe extraction as get_gene_vector.

    Parameters
    ----------
    adata : AnnData
        AnnData with .X and .var_names.
    lcmv_genes : tuple of str
        Viral gene symbols to sum. Default ("LCMV_GP", "LCMV_NP").
    min_expr : float
        Threshold: cell is LCMV+ if sum(expression of lcmv_genes) >= min_expr.

    Returns
    -------
    np.ndarray
        Boolean mask of shape (n_cells,); True where cell is LCMV+.

    Raises
    ------
    ValueError
        If none of lcmv_genes are present in adata.var_names.
    """
    var_set = set(adata.var_names)
    missing = [g for g in lcmv_genes if g not in var_set]
    if len(missing) == len(lcmv_genes):
        raise ValueError(
            f"None of the viral genes {lcmv_genes} found in adata.var_names. "
            "Cannot define LCMV+ cells."
        )
    if missing:
        # Optional: warn or use only available genes
        pass
    genes_to_use = [g for g in lcmv_genes if g in var_set]
    summed = np.zeros(adata.n_obs, dtype=np.float64)
    for g in genes_to_use:
        summed += get_gene_vector(adata, g)
    return summed >= min_expr


# -----------------------------------------------------------------------------
# 3. Nearest distance to LCMV+ cells
# -----------------------------------------------------------------------------


def compute_nearest_distance_to_lcmv(
    coords: np.ndarray,
    lcmv_mask: np.ndarray,
) -> np.ndarray:
    """
    For every cell, compute Euclidean distance to the nearest LCMV+ cell.

    Uses scipy.spatial.cKDTree on LCMV+ coordinates only; then queries with
    all cell coordinates so that full tissue geometry is preserved (no
    subsetting). LCMV+ cells themselves get distance 0 to “nearest” LCMV+.

    Parameters
    ----------
    coords : np.ndarray
        Shape (n_cells, 2) or (n_cells, 3) spatial coordinates.
    lcmv_mask : np.ndarray
        Boolean mask of shape (n_cells,); True for LCMV+ cells.

    Returns
    -------
    np.ndarray
        Shape (n_cells,) float64: distance from each cell to nearest LCMV+ cell.

    Raises
    ------
    ValueError
        If no LCMV+ cells (tree would be empty).
    """
    n_lcmv = np.sum(lcmv_mask)
    if n_lcmv == 0:
        raise ValueError(
            "No LCMV+ cells in lcmv_mask. Cannot compute nearest-distance map."
        )
    lcmv_coords = np.asarray(coords[lcmv_mask], dtype=np.float64)
    tree = cKDTree(lcmv_coords)
    # k=1: only nearest neighbor; distance in same units as coords
    dists, _ = tree.query(coords, k=1)
    return np.asarray(dists, dtype=np.float64)


# -----------------------------------------------------------------------------
# 4. Matching strata for background
# -----------------------------------------------------------------------------


def make_matching_strata(
    adata,
    crypt_villi_axis_key: str = "crypt_villi_axis",
    n_axis_bins: int = 5,
    infection_key: Optional[str] = "infection",
    cell_type_key: Optional[str] = None,
) -> np.ndarray:
    """
    Create per-cell stratum labels for matched background sampling.

    Strata are defined by (optionally) infection/condition, crypt-villus axis
    bins, and optionally cell type. Axis is binned into n_axis_bins quantile-
    or equal-width bins. Missing values in optional keys are assigned a
    dedicated stratum so no cell is dropped.

    Parameters
    ----------
    adata : AnnData
        AnnData with .obs containing the keys below.
    crypt_villi_axis_key : str
        Key in adata.obs for crypt-villus axis (continuous or ordinal).
    n_axis_bins : int
        Number of bins along the axis (e.g. crypt-to-villus).
    infection_key : str or None
        Key for infection/condition; if None, not used.
    cell_type_key : str or None
        Key for cell type; if None, not used.

    Returns
    -------
    np.ndarray
        Integer stratum label per cell, shape (n_cells,). Strata are encoded
        as unique integers (e.g. 0, 1, 2, ...).
    """
    parts = []
    # Crypt-villus axis bins (biological: position along tissue axis)
    axis = adata.obs[crypt_villi_axis_key].values
    axis = np.asarray(axis, dtype=float)
    nan_axis = np.isnan(axis)
    if np.any(~nan_axis):
        # Bin non-NaN values; assign NaN to a separate bin
        valid = axis[~nan_axis]
        try:
            bins = np.percentile(valid, np.linspace(0, 100, n_axis_bins + 1))
            bins = np.unique(bins)
            if len(bins) < 2:
                axis_bin = np.zeros(len(axis), dtype=int)
            else:
                axis_bin = np.digitize(axis, bins) - 1
                axis_bin = np.clip(axis_bin, 0, len(bins) - 2)
        except Exception:
            axis_bin = np.zeros(len(axis), dtype=int)
        axis_bin[nan_axis] = -1
    else:
        axis_bin = np.zeros(len(axis), dtype=int)
    parts.append(axis_bin.astype(str))

    if infection_key and infection_key in adata.obs.columns:
        inf = adata.obs[infection_key].astype(str).values
        parts.append(inf)
    if cell_type_key and cell_type_key in adata.obs.columns:
        ct = adata.obs[cell_type_key].astype(str).values
        parts.append(ct)

    # Combine into a single stratum label per cell
    if len(parts) == 1:
        combined = parts[0]
    else:
        combined = np.array(["|".join(p) for p in zip(*parts)])
    _, stratum_ids = np.unique(combined, return_inverse=True)
    return stratum_ids


# -----------------------------------------------------------------------------
# 5. Matched background sampling
# -----------------------------------------------------------------------------


def sample_matched_background(
    positive_mask: np.ndarray,
    strata: np.ndarray,
    rng: np.random.Generator,
    n_background: Optional[int] = None,
    exclude_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Sample a background set of cells with the same stratum composition as
    gene-positive cells, without sampling gene-positive (or excluded) cells.

    For each stratum, the number of background cells matches the number of
    gene-positive cells in that stratum. Pool per stratum = cells in stratum
    that are not positive and not in exclude_mask. If the pool is too small,
    all available cells in that stratum are used (no replacement from other
    strata to keep matching valid).

    Parameters
    ----------
    positive_mask : np.ndarray
        Boolean, shape (n_cells,); True for gene-positive cells.
    strata : np.ndarray
        Integer stratum per cell, shape (n_cells,).
    rng : np.random.Generator
        Random number generator for reproducibility.
    n_background : int or None
        If set, cap total background size to this value (randomly subsample
        across strata if needed). If None, total = number of positive cells.
    exclude_mask : np.ndarray or None
        Boolean, shape (n_cells,). If provided, these cells are excluded from
        the background pool (e.g. LCMV+ cells).

    Returns
    -------
    np.ndarray
        Boolean mask of shape (n_cells,); True for sampled background cells.
    """
    exclude = exclude_mask if exclude_mask is not None else np.zeros(len(positive_mask), dtype=bool)
    # Eligible for background: not gene-positive, not excluded
    eligible = ~positive_mask & ~exclude
    n_pos = np.sum(positive_mask)
    if n_pos == 0:
        return np.zeros(len(positive_mask), dtype=bool)

    background = np.zeros(len(positive_mask), dtype=bool)
    uniq_s = np.unique(strata)
    for s in uniq_s:
        in_stratum = strata == s
        pos_in_s = positive_mask & in_stratum
        pool_in_s = eligible & in_stratum
        n_pos_s = np.sum(pos_in_s)
        n_pool_s = np.sum(pool_in_s)
        if n_pos_s == 0 or n_pool_s == 0:
            continue
        pool_idx = np.where(pool_in_s)[0]
        n_draw = min(n_pos_s, n_pool_s)
        chosen = rng.choice(pool_idx, size=n_draw, replace=False)
        background[chosen] = True

    if n_background is not None and np.sum(background) > n_background:
        bg_idx = np.where(background)[0]
        bg_idx = rng.choice(bg_idx, size=n_background, replace=False)
        background = np.zeros(len(positive_mask), dtype=bool)
        background[bg_idx] = True
    return background


# -----------------------------------------------------------------------------
# 6. Single-gene avoidance score
# -----------------------------------------------------------------------------


def gene_avoidance_score(
    adata,
    gene: str,
    dist_to_lcmv: np.ndarray,
    lcmv_mask: np.ndarray,
    strata: np.ndarray,
    rng: np.random.Generator,
    *,
    gene_expr_threshold: float = 1.0,
    exclude_lcmv_from_background: bool = True,
    n_resamples: int = 500,
    min_positive_cells: int = 10,
) -> dict:
    """
    Compute virus avoidance metric for one gene: gene-positive cells vs.
    stratum-matched background (nearest-LCMV distance).

    Gene-positive cells are those with expression >= gene_expr_threshold.
    Background is sampled to match stratum counts of gene-positive cells.
    Avoidance score = mean(nearest-LCMV distance for gene+) -
    mean(nearest-LCMV distance for background). Positive score => gene+
    cells tend to be farther from virus than expected. Significance is
    estimated by repeated matched-background resampling (null = distribution
    of background mean distances).

    Parameters
    ----------
    adata : AnnData
        AnnData with .X and .var_names.
    gene : str
        Gene symbol.
    dist_to_lcmv : np.ndarray
        Shape (n_cells,) from compute_nearest_distance_to_lcmv.
    lcmv_mask : np.ndarray
        Boolean LCMV+ mask (used for exclude_lcmv_from_background).
    strata : np.ndarray
        Integer stratum per cell from make_matching_strata.
    rng : np.random.Generator
        Random generator.
    gene_expr_threshold : float
        Expression >= this => gene-positive.
    exclude_lcmv_from_background : bool
        If True, LCMV+ cells are not used in background sampling.
    n_resamples : int
        Number of matched-background draws for null distribution.
    min_positive_cells : int
        If gene-positive count < this, return result with NaN/None stats.

    Returns
    -------
    dict
        gene, n_positive, mean_dist_positive, mean_dist_background,
        median_dist_positive, median_dist_background, avoidance_score,
        avoidance_score_median, resampling_pvalue_one_sided,
        resampling_pvalue_reported (clipped for display when p is 0 or 1),
        resampling_zscore.
    """
    try:
        expr = get_gene_vector(adata, gene)
    except KeyError:
        return _empty_avoidance_result(gene, reason="gene_missing")

    positive_mask = expr >= gene_expr_threshold
    n_positive = np.sum(positive_mask)
    if n_positive < min_positive_cells:
        return _empty_avoidance_result(
            gene, reason="too_few_positive", n_positive=int(n_positive)
        )

    dist_pos = dist_to_lcmv[positive_mask]
    mean_dist_positive = float(np.mean(dist_pos))
    median_dist_positive = float(np.median(dist_pos))

    exclude_mask = lcmv_mask if exclude_lcmv_from_background else None
    # Single matched background for point estimate
    bg_mask = sample_matched_background(
        positive_mask, strata, rng, exclude_mask=exclude_mask
    )
    n_bg = np.sum(bg_mask)
    if n_bg == 0:
        return _empty_avoidance_result(gene, reason="empty_background")

    dist_bg = dist_to_lcmv[bg_mask]
    mean_dist_background = float(np.mean(dist_bg))
    median_dist_background = float(np.median(dist_bg))
    avoidance_score = mean_dist_positive - mean_dist_background
    avoidance_score_median = median_dist_positive - median_dist_background

    # Null: distribution of mean distance of matched-background samples
    null_means = np.zeros(n_resamples)
    for i in range(n_resamples):
        bg_m = sample_matched_background(
            positive_mask, strata, rng, exclude_mask=exclude_mask
        )
        if np.sum(bg_m) > 0:
            null_means[i] = np.mean(dist_to_lcmv[bg_m])
        else:
            null_means[i] = np.nan
    null_means = null_means[~np.isnan(null_means)]
    if len(null_means) == 0:
        pvalue = np.nan
        zscore = np.nan
    else:
        # One-sided: gene+ farther than background => high mean_dist_positive
        # p = proportion of null (background) means >= observed gene+ mean
        pvalue = float(np.mean(null_means >= mean_dist_positive))
        null_mean = np.mean(null_means)
        null_std = np.std(null_means)
        if null_std > 0:
            zscore = float((mean_dist_positive - null_mean) / null_std)
        else:
            zscore = np.nan if mean_dist_positive != null_mean else 0.0

    # With n_resamples draws, p-value has resolution 1/n_resamples. Reporting
    # exactly 0 or 1 means observed fell outside all null draws; report a bound.
    n_valid = len(null_means)
    pvalue_reported = np.clip(
        pvalue, 1.0 / (n_valid + 1), 1.0 - 1.0 / (n_valid + 1)
    ) if n_valid > 0 else pvalue

    return {
        "gene": gene,
        "n_positive": int(n_positive),
        "mean_dist_positive": mean_dist_positive,
        "mean_dist_background": mean_dist_background,
        "median_dist_positive": median_dist_positive,
        "median_dist_background": median_dist_background,
        "avoidance_score": avoidance_score,
        "avoidance_score_median": avoidance_score_median,
        "resampling_pvalue_one_sided": pvalue,
        "resampling_pvalue_reported": pvalue_reported,  # clipped so 0/1 become "p < 1/(n+1)" / "p > n/(n+1)"
        "resampling_zscore": zscore,
    }


def _empty_avoidance_result(gene: str, reason: str, n_positive: Optional[int] = None) -> dict:
    """Return a result dict with NaN/zero placeholders when analysis is skipped."""
    d = {
        "gene": gene,
        "n_positive": n_positive if n_positive is not None else 0,
        "mean_dist_positive": np.nan,
        "mean_dist_background": np.nan,
        "median_dist_positive": np.nan,
        "median_dist_background": np.nan,
        "avoidance_score": np.nan,
        "avoidance_score_median": np.nan,
        "resampling_pvalue_one_sided": np.nan,
        "resampling_pvalue_reported": np.nan,
        "resampling_zscore": np.nan,
    }
    return d


# -----------------------------------------------------------------------------
# 7. Genome-wide avoidance screen
# -----------------------------------------------------------------------------


def run_avoidance_screen(
    adata,
    genes: Optional[Sequence[str]] = None,
    lcmv_genes: Tuple[str, ...] = ("LCMV_GP", "LCMV_NP"),
    lcmv_min_expr: float = 1.0,
    gene_expr_threshold: float = 1.0,
    crypt_villi_axis_key: str = "crypt_villi_axis",
    n_axis_bins: int = 5,
    infection_key: Optional[str] = "infection",
    cell_type_key: Optional[str] = None,
    exclude_lcmv_from_background: bool = True,
    n_resamples: int = 500,
    min_positive_cells: int = 10,
    seed: Optional[int] = 42,
) -> pd.DataFrame:
    """
    Run virus avoidance analysis across many genes; return DataFrame ranked by
    avoidance score.

    For each gene, computes distance-based avoidance (gene+ vs stratum-matched
    background) and resampling-based p-value/z-score. Excludes viral genes
    from the gene list if present. Handles missing genes and too-few-positive
    by returning rows with NaN for that gene.

    Parameters
    ----------
    adata : AnnData
        AnnData with .obsm["X_spatial"], .X, .var_names, and .obs for strata.
    genes : sequence of str or None
        Genes to test. If None, uses all adata.var_names except lcmv_genes.
    lcmv_genes : tuple of str
        Viral genes used to define LCMV+ cells.
    lcmv_min_expr : float
        Sum of viral expression >= this => LCMV+.
    gene_expr_threshold : float
        Expression >= this => gene-positive.
    crypt_villi_axis_key, n_axis_bins, infection_key, cell_type_key
        Passed to make_matching_strata.
    exclude_lcmv_from_background : bool
        Exclude LCMV+ cells from background sampling.
    n_resamples : int
        Resamples per gene for null distribution.
    min_positive_cells : int
        Skip gene if gene-positive count < this.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        One row per gene with columns: gene, n_positive, mean_dist_positive,
        mean_dist_background, median_dist_positive, median_dist_background,
        avoidance_score, avoidance_score_median, resampling_pvalue_one_sided,
        resampling_zscore. Sorted by avoidance_score descending (strongest
        avoidance first).
    """
    coords = np.asarray(adata.obsm["X_spatial"], dtype=np.float64)
    if coords.ndim != 2 or coords.shape[0] != adata.n_obs:
        raise ValueError(
            "adata.obsm['X_spatial'] must be (n_cells, 2 or 3). "
            f"Got shape {getattr(adata.obsm['X_spatial'], 'shape', None)}."
        )

    lcmv_mask = get_lcmv_mask(adata, lcmv_genes=lcmv_genes, min_expr=lcmv_min_expr)
    dist_to_lcmv = compute_nearest_distance_to_lcmv(coords, lcmv_mask)
    strata = make_matching_strata(
        adata,
        crypt_villi_axis_key=crypt_villi_axis_key,
        n_axis_bins=n_axis_bins,
        infection_key=infection_key,
        cell_type_key=cell_type_key,
    )
    rng = np.random.default_rng(seed)

    if genes is None:
        genes = list(adata.var_names)
    genes = [g for g in genes if g not in lcmv_genes]
    if not genes:
        return pd.DataFrame()

    rows = []
    for gene in genes:
        row = gene_avoidance_score(
            adata,
            gene,
            dist_to_lcmv,
            lcmv_mask,
            strata,
            rng,
            gene_expr_threshold=gene_expr_threshold,
            exclude_lcmv_from_background=exclude_lcmv_from_background,
            n_resamples=n_resamples,
            min_positive_cells=min_positive_cells,
        )
        rows.append(row)
    df = pd.DataFrame(rows)
    # Rank by avoidance: strongest positive avoidance first
    df = df.sort_values("avoidance_score", ascending=False, na_position="last").reset_index(drop=True)
    return df


# -----------------------------------------------------------------------------
# Usage example, output interpretation, and limitations
# -----------------------------------------------------------------------------
#
# USAGE EXAMPLE (e.g. in 13_virus_avoidance.ipynb):
#
#   from virus_avoidance import run_avoidance_screen
#
#   df = run_avoidance_screen(
#       adata,
#       genes=None,  # all genes, or e.g. ["Cxcl13", "Ccl19", ...]
#       lcmv_genes=("LCMV_GP", "LCMV_NP"),
#       lcmv_min_expr=1.0,
#       gene_expr_threshold=1.0,
#       crypt_villi_axis_key="crypt_villi_axis",
#       n_axis_bins=5,
#       infection_key="infection",
#       cell_type_key=None,
#       exclude_lcmv_from_background=True,
#       n_resamples=500,
#       min_positive_cells=10,
#       seed=42,
#   )
#   print(df.head(20))
#
# OUTPUT COLUMNS:
#   - gene: gene symbol
#   - n_positive: number of cells with expression >= gene_expr_threshold
#   - mean_dist_positive: mean distance to nearest LCMV+ cell (gene+ cells)
#   - mean_dist_background: mean distance to nearest LCMV+ (matched background)
#   - median_dist_positive, median_dist_background: median versions
#   - avoidance_score: mean_dist_positive - mean_dist_background. Positive =>
#       gene-expressing cells tend to be farther from virus than matched background.
#   - avoidance_score_median: median-based analogue
#   - resampling_pvalue_one_sided: proportion of null (background) resamples
#       with mean distance >= observed gene+ mean. Small p => significant avoidance.
#     p=0.0 means in every resample the background mean was BELOW the gene+ mean
#     => gene+ cells are much farther from LCMV than background (strong avoidance).
#     p=1.0 means in every resample the background mean was >= gene+ mean =>
#     no avoidance (gene+ as close or closer than background). With n_resamples
#     the resolution is 1/n; exact 0 or 1 means observed fell outside the null.
#   - resampling_pvalue_reported: same as above but clipped so 0 -> 1/(n+1),
#     1 -> n/(n+1), for reporting (e.g. "p < 0.002" instead of "p = 0").
#   - resampling_zscore: (observed mean - null mean) / null std; positive =>
#       gene+ cells farther than expected.
#
# LIMITATIONS:
#   - Binary thresholding: gene positivity is expression >= threshold. This
#     ignores expression level and may miss graded or low-level patterns.
#   - Anatomical confounding: if matching (strata) is too coarse, background
#     may not fully capture tissue context (e.g. crypt vs villus, regional
#     bias). Strong anatomical structure can inflate or mask true avoidance.
#   - Nearest-distance vs global autocorrelation: this metric is local
#     (distance to viral niche), not a global spatial autocorrelation like
#     Moran's I. It does not measure clustering of the gene per se, only
#     depletion near virus relative to matched background.
#   - Resampling null: the null is "mean distance of random stratum-matched
#     cells," not a full spatial point-process null. Edge effects and
#     small LCMV+ clusters can affect the distance distribution.
#
if __name__ == "__main__":
    pass
