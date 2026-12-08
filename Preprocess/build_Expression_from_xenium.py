#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Preprocess raw 10x Xenium spatial transcriptomics data into stDGRN input format.

Pipeline: cell/gene QC -> CPM normalization -> log(CPM + 1) -> zero-variance filtering ->
external TF retention + top-N highly variable non-TF gene selection (normalized dispersion).
"""

import os
import argparse
import numpy as np
import pandas as pd
import warnings
import zarr
from scipy.sparse import csr_matrix

# Default configuration (relative to stDGRN repository root; overridden by CLI arguments)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_NAME = "Dataset8"
XENIUM_DIR = os.path.join(REPO_ROOT, "raw_data", "Xenium")
OUTPUT_ROOT = os.path.join(REPO_ROOT, "Datasets", "Real", "TFs+1000", "Non-Specific")
TF_LIST_PATH = os.path.join(REPO_ROOT, "TF_lists", "human-tfs.csv")

TOP_NON_TF_GENES = 1000
MAX_CELLS = 5000
MIN_GENE_CELL_FRAC = 0.01
MIN_CELL_GENE_COUNT = 20
N_BINS = 20


def load_external_tf_genes(tf_list_path):
    """Load external TF gene symbols (.txt, .csv, or .tsv) as an uppercase set."""
    suffix = os.path.splitext(tf_list_path)[1].lower()

    if suffix == ".txt":
        with open(tf_list_path, "r") as f:
            raw = {line.strip() for line in f if line.strip()}
    else:
        sep = "\t" if suffix == ".tsv" else ","
        df = pd.read_csv(tf_list_path, sep=sep)
        tf_col = None
        for col in df.columns:
            if any(kw in col.lower() for kw in
                   ["tf", "gene", "symbol", "name", "regulator"]):
                tf_col = col
                break
        if tf_col is None:
            tf_col = df.columns[0]
        print(f"  Using column '{tf_col}' as TF column (from {os.path.basename(tf_list_path)})")
        raw = set(df[tf_col].dropna().astype(str).str.strip())

    return {g.upper() for g in raw if g}


def cpm_normalize(count_matrix):
    """Counts Per Million (CPM) normalization for a (n_genes, n_cells) count matrix."""
    lib_sizes = count_matrix.sum(axis=0, keepdims=True)
    lib_sizes = np.where(lib_sizes == 0, 1, lib_sizes)
    cpm_matrix = count_matrix / lib_sizes * 1e6
    return cpm_matrix


def log_transform(cpm_matrix):
    """Apply log(CPM + 1) transformation."""
    return np.log1p(cpm_matrix)


def select_cells_with_raw_indices(mat, min_cell_gene_count, max_cells=None):
    """Apply cell QC and optional top-cell selection while preserving original Xenium indices."""
    raw_cell_idx = np.arange(mat.shape[1])

    cell_gene_counts = np.asarray((mat > 0).sum(axis=0)).ravel()
    cell_mask = cell_gene_counts >= min_cell_gene_count
    mat = mat[:, cell_mask]
    raw_cell_idx = raw_cell_idx[cell_mask]

    if max_cells is not None and max_cells < mat.shape[1]:
        cell_totals = np.asarray(mat.sum(axis=0)).ravel()
        top_cells_idx = np.argsort(cell_totals)[::-1][:max_cells]
        top_cells_idx = np.sort(top_cells_idx)
        mat = mat[:, top_cells_idx]
        raw_cell_idx = raw_cell_idx[top_cells_idx]

    return mat, raw_cell_idx


def export_selected_cell_coords(xenium_dir, selected_raw_cell_idx, output_dir, dataset):
    """Export 2D coordinates from Xenium cells.zarr aligned to selected cell indices."""
    cells_zarr = os.path.join(xenium_dir, "cells.zarr")
    if not os.path.exists(cells_zarr):
        raise FileNotFoundError(f"Coordinate source not found: {cells_zarr}")

    cells_root = zarr.open(cells_zarr, mode="r")
    if "cell_summary" not in cells_root:
        raise ValueError(f"zarr at {cells_zarr} has no 'cell_summary' array")

    coords_all = np.asarray(cells_root["cell_summary"][:])[:, :2].astype(np.float64)
    selected_raw_cell_idx = np.asarray(selected_raw_cell_idx, dtype=np.int64)
    if selected_raw_cell_idx.ndim != 1:
        raise ValueError(f"selected_raw_cell_idx must be 1D, got {selected_raw_cell_idx.shape}")
    if len(selected_raw_cell_idx) == 0:
        raise ValueError("No selected cells available for coordinate export")
    if selected_raw_cell_idx.max() >= coords_all.shape[0]:
        raise ValueError(
            f"cell_idx contains {selected_raw_cell_idx.max()}, "
            f"but coords only has {coords_all.shape[0]} rows"
        )

    coords_selected = coords_all[selected_raw_cell_idx]
    coords_csv = os.path.join(output_dir, f"{dataset}_coords.csv")
    pd.DataFrame(coords_selected).to_csv(coords_csv, header=False, index=False)
    return coords_csv, coords_selected.shape


def _normalized_dispersion_hvg(expr_log, gene_names, n_bins=20):
    """Compute Seurat/scanpy-style bin-normalized log dispersion (median + MAD)."""
    n_genes = expr_log.shape[0]

    gene_mean = expr_log.mean(axis=1)
    gene_var = expr_log.var(axis=1)

    gene_mean_safe = gene_mean.copy()
    gene_mean_safe[gene_mean_safe == 0] = 1e-12
    dispersion = gene_var / gene_mean_safe
    dispersion[gene_mean == 0] = 0.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        log_mean = np.log(gene_mean_safe)
        log_disp = np.log(dispersion)

    log_mean[gene_mean == 0] = 0.0
    log_disp[dispersion == 0] = 0.0

    df = pd.DataFrame({
        'gene': gene_names,
        'mean': gene_mean,
        'variance': gene_var,
        'dispersion': dispersion,
        'log_mean': log_mean,
        'log_disp': log_disp,
    })
    df.index = gene_names

    try:
        df['mean_bin'] = pd.qcut(df['log_mean'], q=n_bins, duplicates='drop')
    except ValueError:
        df['mean_bin'] = pd.qcut(df['log_mean'], q=min(5, n_genes), duplicates='drop')

    disp_norm = np.full(n_genes, np.nan)

    for _, group in df.groupby('mean_bin', observed=True):
        idx = group.index
        log_disp_bin = df.loc[idx, 'log_disp'].values

        median_val = np.median(log_disp_bin)
        mad_val = np.median(np.abs(log_disp_bin - median_val))
        mad_val = mad_val * 1.4826 if mad_val > 0 else 1.0

        z_scores = (log_disp_bin - median_val) / mad_val

        for i, gene_idx in enumerate(idx):
            pos = np.where(gene_names == gene_idx)[0]
            if len(pos) > 0:
                disp_norm[pos[0]] = z_scores[i]

    disp_norm = np.nan_to_num(disp_norm, nan=0.0)
    df['dispersion_norm'] = disp_norm

    return df


def select_highly_variable_genes(expr_log, gene_names, n_top=500, n_bins=20):
    """Select top-N highly variable genes by bin-normalized dispersion."""
    hvg_df = _normalized_dispersion_hvg(expr_log, gene_names, n_bins=n_bins)
    hvg_scores = hvg_df['dispersion_norm'].values

    sorted_idx = np.argsort(hvg_scores)[::-1]
    n_select = min(n_top, len(gene_names))
    hvg_idx = sorted_idx[:n_select]

    hvg_mask = np.zeros(len(gene_names), dtype=bool)
    hvg_mask[hvg_idx] = True

    return hvg_mask, hvg_scores, hvg_df


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess 10x Xenium Zarr data into stDGRN ExpressionData and aligned coordinates."
    )
    parser.add_argument("--dataset", default=DATASET_NAME, help="Dataset name")
    parser.add_argument("--xenium_dir", default=XENIUM_DIR, help="Path to Xenium output directory")
    parser.add_argument("--output_root", default=OUTPUT_ROOT, help="Output root directory for stDGRN datasets")
    parser.add_argument("--tf_list_path", default=TF_LIST_PATH,
                        help="Path to external TF list (.txt/.csv/.tsv)")
    parser.add_argument("--top_non_tf", type=int, default=TOP_NON_TF_GENES,
                        help="Number of top highly variable non-TF genes to retain (default: 1000)")
    parser.add_argument("--max_cells", type=int, default=MAX_CELLS, help="Maximum number of cells to retain")
    parser.add_argument("--min_gene_cell_frac", type=float, default=MIN_GENE_CELL_FRAC,
                        help="Minimum fraction of cells expressing a gene")
    parser.add_argument("--min_cell_gene_count", type=int, default=MIN_CELL_GENE_COUNT,
                        help="Minimum number of detected genes per cell")
    parser.add_argument("--n_bins", type=int, default=N_BINS,
                        help="Number of mean-expression bins for HVG normalized dispersion")

    args = parser.parse_args()

    output_dir = os.path.join(args.output_root, args.dataset)
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 65)
    print("[Step 0] Loading external TF list")
    print("=" * 65)

    if not os.path.exists(args.tf_list_path):
        raise FileNotFoundError(
            f"External TF list not found: {args.tf_list_path}\n"
            f"Please provide a valid external TF list file (e.g., human-tfs.csv).")

    combined_tf_genes = load_external_tf_genes(args.tf_list_path)
    print(f"  External TF list: {args.tf_list_path}")
    print(f"  Total external TFs: {len(combined_tf_genes)}")

    cfm_path = os.path.join(args.xenium_dir, "cell_feature_matrix.zarr")
    print(f"\n[Step 1] Loading Xenium Zarr: {cfm_path}")

    root = zarr.open(cfm_path, mode="r")
    cfm = root["cell_features"]

    data = cfm["data"][:]
    indices = cfm["indices"][:]
    indptr = cfm["indptr"][:]
    attrs = dict(cfm.attrs)

    n_features = int(attrs["number_features"])
    n_cells = int(attrs["number_cells"])
    print(f"         Raw dimensions: {n_features} features x {n_cells} cells")

    mat = csr_matrix((data, indices, indptr),
                     shape=(n_features, n_cells), dtype=np.int32)

    feature_names = np.array(attrs["feature_keys"])
    feature_types = np.array(attrs["feature_types"])

    gene_mask = np.isin(
        feature_types,
        ["Gene Expression", "gene", "Gene expression", "GeneExpression"]
    )
    if gene_mask.any():
        mat = mat[gene_mask]
        feature_names = feature_names[gene_mask]
        print(f"[Step 2] Retained Gene Expression features: {mat.shape[0]} genes")
    else:
        print("[Step 2] No feature_types metadata found; retaining all features")

    cell_gene_counts = np.asarray((mat > 0).sum(axis=0)).ravel()
    qc_pass_cell_count = int((cell_gene_counts >= args.min_cell_gene_count).sum())
    n_before_cell = mat.shape[1]
    mat, selected_raw_cell_idx = select_cells_with_raw_indices(
        mat,
        min_cell_gene_count=args.min_cell_gene_count,
        max_cells=args.max_cells,
    )
    print(f"[Step 3] Cell QC (>={args.min_cell_gene_count} detected genes): "
          f"{n_before_cell} -> {qc_pass_cell_count} cells")

    n_cells_current = mat.shape[1]
    min_cells_for_gene = max(1, int(n_cells_current * args.min_gene_cell_frac))
    gene_cell_counts = np.asarray((mat > 0).sum(axis=1)).ravel()
    gene_mask_expr = gene_cell_counts >= min_cells_for_gene

    n_before_gene = mat.shape[0]
    mat = mat[gene_mask_expr]
    feature_names = feature_names[gene_mask_expr]
    print(f"[Step 4] Gene QC (>={args.min_gene_cell_frac*100:.1f}% cells, "
          f">={min_cells_for_gene} cells): {n_before_gene} -> {mat.shape[0]} genes")

    if args.max_cells is not None and args.max_cells < qc_pass_cell_count:
        print(f"[Step 5] Retained top {mat.shape[1]} cells by total counts")

    cell_idx_path = os.path.join(output_dir, f"{args.dataset}_cell_idx.npy")
    np.save(cell_idx_path, selected_raw_cell_idx)
    coords_csv, coords_shape = export_selected_cell_coords(
        args.xenium_dir,
        selected_raw_cell_idx,
        output_dir,
        args.dataset,
    )
    print(f"[Step 5] Saved selected cell indices: {cell_idx_path}")
    print(f"[Step 5] Saved aligned coords: {coords_csv} shape={coords_shape}")

    print(f"\n[Step 6] CPM normalization + log(CPM + 1)")
    count_matrix = mat.toarray().astype(np.float64)
    cpm_matrix = cpm_normalize(count_matrix)
    expr_log = log_transform(cpm_matrix)
    print(f"         log(CPM+1) range: [{expr_log.min():.4f}, {expr_log.max():.4f}]")

    gene_var = expr_log.var(axis=1)
    var_mask = gene_var > 1e-8
    n_removed = int((~var_mask).sum())
    expr_log = expr_log[var_mask]
    feature_names = feature_names[var_mask]
    gene_var = gene_var[var_mask]
    print(f"[Step 7] Removed zero-variance genes: {n_removed}, remaining: {len(feature_names)}")

    print(f"\n[Step 8] Gene selection: all matched TFs + top {args.top_non_tf} HVG non-TF genes")
    print(f"         HVG method: normalized dispersion ({args.n_bins} bins, median+MAD)")

    feature_names_upper = np.array([str(g).upper() for g in feature_names])
    is_tf = np.isin(feature_names_upper, list(combined_tf_genes))
    tf_idx = np.where(is_tf)[0]
    print(f"         Matched TF genes: {len(tf_idx)}")

    non_tf_idx = np.where(~is_tf)[0]

    if len(non_tf_idx) > args.top_non_tf:
        non_tf_expr = expr_log[non_tf_idx]
        non_tf_names = feature_names[non_tf_idx]

        hvg_mask, hvg_scores, hvg_df = select_highly_variable_genes(
            non_tf_expr, non_tf_names,
            n_top=args.top_non_tf,
            n_bins=args.n_bins
        )

        selected_non_tf_idx = non_tf_idx[hvg_mask]

        selected_df = hvg_df.loc[hvg_mask]
        print(f"         Selected non-TF HVG dispersion_norm range: "
              f"[{selected_df['dispersion_norm'].min():.3f}, "
              f"{selected_df['dispersion_norm'].max():.3f}]")
        print(f"         Selected non-TF HVG mean expression range: "
              f"[{selected_df['mean'].min():.4f}, {selected_df['mean'].max():.4f}]")

        hvg_diag_path = os.path.join(output_dir, f"{args.dataset}_hvg_diagnostics.csv")
        hvg_df_export = hvg_df[['mean', 'variance', 'dispersion', 'dispersion_norm']].copy()
        hvg_df_export['is_hvg'] = hvg_mask
        hvg_df_export.to_csv(hvg_diag_path)
        print(f"         Saved HVG diagnostics: {hvg_diag_path}")
    else:
        selected_non_tf_idx = non_tf_idx

    print(f"         Selected HVG non-TF genes: {len(selected_non_tf_idx)}")

    keep_idx = np.sort(np.concatenate([tf_idx, selected_non_tf_idx]))
    keep_idx = np.unique(keep_idx)

    expr_final = expr_log[keep_idx]
    names_final = feature_names[keep_idx]

    print(f"         Total selected genes: {len(names_final)} "
          f"(TF: {len(tf_idx)}, non-TF: {len(selected_non_tf_idx)})")

    cell_ids = [f"cell_{i}" for i in range(expr_final.shape[1])]
    expr_df = pd.DataFrame(expr_final, index=names_final, columns=cell_ids)

    expr_csv = os.path.join(output_dir, f"{args.dataset}-ExpressionData.csv")
    expr_df.to_csv(expr_csv)
    print(f"\n[Step 9] Saved: {expr_csv}")

    final_upper = np.array([str(g).upper() for g in names_final])
    n_tf_final = np.isin(final_upper, list(combined_tf_genes)).sum()

    print(f"\n=== Final Summary ===")
    print(f"  Shape: {expr_final.shape[0]} genes x {expr_final.shape[1]} cells")
    print(f"  External TFs: {n_tf_final}")
    print(f"  Non-TF genes: {expr_final.shape[0] - n_tf_final}")
    print(f"  Values: log(CPM + 1), range=[{expr_final.min():.4f}, {expr_final.max():.4f}], mean={expr_final.mean():.4f}")
    print(f"  TF list: {os.path.basename(args.tf_list_path)}")


if __name__ == "__main__":
    main()
