"""Multi-scale bivariate Moran's I spatial gene-association graph builder for stDGRN.

Computes directed bivariate Moran's I matrices across multiple spatial KNN scales
(default k in {3, 10, 30}) and aggregates them via max-abs selection while preserving sign.
"""

import os
import argparse
import warnings
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy import sparse

warnings.filterwarnings('ignore')

# Default configuration (relative to stDGRN repository root; overridden by CLI arguments)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_NAME = "Dataset1"
OUTPUT_ROOT = os.path.join(REPO_ROOT, "Datasets", "Real", "TFs+500", "Non-Specific")
COORDS_PATH = None
CELL_IDX_PATH = None

SCALES = "3,10,30"
AGGREGATOR = "max_abs"
OUT_SUFFIX = "_moran"
SAVE_PER_SCALE = False


def resolve_configured_paths(dataset, data_dir=None, coords_path=None):
    """Resolve default dataset directory, coordinate source, and optional cell index path."""
    resolved_dir = data_dir or os.path.join(OUTPUT_ROOT, dataset)
    coords = coords_path or COORDS_PATH or os.path.join(resolved_dir, f"{dataset}_coords.csv")

    cell_idx = CELL_IDX_PATH
    if cell_idx is None:
        norm_coords = os.path.normpath(coords).lower()
        is_raw_xenium = norm_coords.endswith(('.zarr', '.parquet')) or os.path.isdir(coords)
        if is_raw_xenium:
            candidate = os.path.join(resolved_dir, f"{dataset}_cell_idx.npy")
            if os.path.exists(candidate):
                cell_idx = candidate

    return resolved_dir, coords, cell_idx


def load_coords(path):
    """Load 2D spatial coordinates as an (n_cells, 2) float64 array."""
    if path.endswith('.npy'):
        arr = np.load(path)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError(f"Expected (n, 2) array; got shape {arr.shape}")
        return arr[:, :2].astype(np.float64)

    if path.endswith('.csv'):
        df = pd.read_csv(path, header=None)
        return df.iloc[:, :2].values.astype(np.float64)

    if path.endswith('.parquet'):
        df = pd.read_parquet(path)
        for cx, cy in [('x_centroid', 'y_centroid'),
                       ('x', 'y'),
                       ('X', 'Y')]:
            if cx in df.columns and cy in df.columns:
                return df[[cx, cy]].values.astype(np.float64)
        raise ValueError(f"No (x,y) columns found in {path}; cols={list(df.columns)}")

    if path.endswith('.zarr') or os.path.isdir(path):
        import zarr
        z = zarr.open(path, mode='r')
        if 'cell_summary' in z:
            return z['cell_summary'][:][:, :2].astype(np.float64)
        raise ValueError(f"zarr at {path} has no 'cell_summary' group")

    raise ValueError(f"Unrecognized coords source: {path}")


def build_knn_sparse(coords, k=8, sigma=None):
    """Build a row-normalized Gaussian-weighted KNN spatial weight matrix."""
    n = coords.shape[0]
    tree = cKDTree(coords)
    dists, nbrs = tree.query(coords, k=min(k + 1, n))

    if sigma is None:
        valid = dists[:, 1:].ravel()
        valid = valid[valid > 0]
        sigma = float(np.median(valid)) if len(valid) > 0 else 1.0

    rows, cols, vals = [], [], []
    for i in range(n):
        for d, j in zip(dists[i, 1:], nbrs[i, 1:]):
            if j >= n:
                continue
            w = float(np.exp(-(d ** 2) / (2 * sigma ** 2))) if d > 0 else 1.0
            rows.append(i); cols.append(j); vals.append(w)
            rows.append(j); cols.append(i); vals.append(w)

    W = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    W = W.maximum(W.T)
    row_sum = np.array(W.sum(axis=1)).flatten()
    row_sum[row_sum == 0] = 1.0
    D_inv = sparse.diags(1.0 / row_sum)
    W_norm = D_inv @ W
    return W_norm.tocsr(), sigma


def bivariate_moran(X, W_norm):
    """Compute the asymmetric bivariate Moran's I matrix for (n_genes, n_cells) expression X."""
    n_genes, n_cells = X.shape

    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True, ddof=1)
    sd = np.where(sd < 1e-8, 1.0, sd)
    X_z = (X - mu) / sd
    X_z[(X.std(axis=1, ddof=1) < 1e-8)] = 0.0

    X_z_lag = X_z @ W_norm.T

    M = (X_z @ X_z_lag.T) / n_cells
    np.fill_diagonal(M, 0.0)
    return M.astype(np.float32)


def multi_scale_moran(X, coords, scales=(3, 10, 30), aggregator='max_abs'):
    """Compute and aggregate bivariate Moran's I matrices across multiple KNN scales."""
    per_scale = {}
    for k in scales:
        print(f"\n[Scale k={k}] Building KNN graph...")
        W_norm, sigma = build_knn_sparse(coords, k=k)
        print(f"  sigma_k={k} = {sigma:.4f}")
        print(f"[Scale k={k}] Computing Bivariate Moran's I...")
        M_k = bivariate_moran(X, W_norm)
        print(f"  range   : [{M_k.min():.4f}, {M_k.max():.4f}]")
        print(f"  abs-mean: {np.abs(M_k).mean():.4f}")
        print(f"  abs-max : {np.abs(M_k).max():.4f}")
        per_scale[k] = M_k

    if aggregator == 'stack':
        return None, per_scale

    stacked = np.stack([per_scale[k] for k in scales], axis=0)

    if aggregator == 'max_abs':
        abs_stacked = np.abs(stacked)
        idx = np.argmax(abs_stacked, axis=0)
        G = stacked.shape[1]
        ii, jj = np.meshgrid(np.arange(G), np.arange(G), indexing='ij')
        agg = stacked[idx, ii, jj]
    elif aggregator == 'mean':
        agg = stacked.mean(axis=0)
    elif aggregator == 'sum':
        agg = stacked.sum(axis=0)
    else:
        raise ValueError(f"Unknown aggregator: {aggregator}")

    return agg.astype(np.float32), per_scale


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,
                                 description=__doc__)
    ap.add_argument('--dataset', default=DATASET_NAME)
    ap.add_argument('--data_dir', default=None,
                    help="stDGRN dataset directory. Defaults to OUTPUT_ROOT/DATASET_NAME.")
    ap.add_argument('--coords', default=None,
                    help="Coordinate source: .npy / .csv / .parquet / cells.zarr. "
                         "Defaults to <data_dir>/<dataset>_coords.csv.")
    ap.add_argument('--cell_idx', default=None,
                    help="Optional .npy index file to subset coords to expression cells. "
                         "Auto-detected from <dataset>_cell_idx.npy only when --coords is a raw Xenium .zarr/.parquet source.")
    ap.add_argument('--scales', default=SCALES,
                    help="Comma-separated k values for multi-scale KNN (default: 3,10,30)")
    ap.add_argument('--aggregator', default=AGGREGATOR,
                    choices=['max_abs', 'mean', 'sum', 'stack'])
    ap.add_argument('--out_suffix', default=OUT_SUFFIX,
                    help="Suffix appended to output filenames (default: '_moran')")
    ap.add_argument('--save_per_scale', action='store_true',
                    default=SAVE_PER_SCALE,
                    help="Also save each per-scale Moran matrix")
    args = ap.parse_args()

    default_data_dir, default_coords, default_cell_idx = resolve_configured_paths(
        args.dataset, data_dir=args.data_dir, coords_path=args.coords)
    if args.data_dir is None:
        args.data_dir = default_data_dir
    if args.coords is None:
        args.coords = default_coords
    if args.cell_idx is None:
        args.cell_idx = default_cell_idx

    print("=" * 70)
    print(f"  build_SpatialAdj_moran.py  --  dataset={args.dataset}")
    print("=" * 70)
    print(f"  data_dir: {args.data_dir}")
    print(f"  coords:   {args.coords}")
    print(f"  cell_idx: {args.cell_idx if args.cell_idx else '(none)'}")

    if not os.path.exists(args.coords):
        raise FileNotFoundError(
            f"Coordinate source not found: {args.coords}\n"
            f"Pass --coords explicitly or configure COORDS_PATH.")

    print(f"\nLoading coords from: {args.coords}")
    coords = load_coords(args.coords)
    print(f"  raw cells: {coords.shape[0]}")

    if args.cell_idx is not None and os.path.exists(args.cell_idx):
        idx = np.load(args.cell_idx)
        coords = coords[idx]
        print(f"  after cell_idx subset: {coords.shape[0]}")

    expr_csv = os.path.join(args.data_dir, f"{args.dataset}-ExpressionData.csv")
    print(f"\nLoading expression: {expr_csv}")
    expr_df = pd.read_csv(expr_csv, index_col=0)
    X = expr_df.values
    print(f"  expr shape (genes x cells): {X.shape}")

    if X.shape[1] != coords.shape[0]:
        raise ValueError(
            f"Cell-count mismatch: expr has {X.shape[1]} cells, coords has "
            f"{coords.shape[0]}. Check --cell_idx alignment.")

    scales = tuple(int(k.strip()) for k in args.scales.split(','))
    print(f"\nScales:     {scales}")
    print(f"Aggregator: {args.aggregator}")

    agg, per_scale = multi_scale_moran(X, coords, scales=scales,
                                       aggregator=args.aggregator)

    if agg is not None:
        agg = np.nan_to_num(agg, nan=0.0)
        n_asym = int(np.sum(np.abs(agg - agg.T) > 0.01))
        print("\n---- Aggregated A_sp summary ----")
        print(f"  shape       : {agg.shape}")
        print(f"  range       : [{agg.min():.4f}, {agg.max():.4f}]")
        print(f"  abs-mean    : {np.abs(agg).mean():.4f}")
        print(f"  symmetric?  : {np.allclose(agg, agg.T)}")
        print(f"  asym edges (|M[i,j]-M[j,i]|>0.01): {n_asym}")

        base = os.path.join(args.data_dir,
                            f"{args.dataset}-SpatialAdj{args.out_suffix}")
        pd.DataFrame(agg).to_csv(base + ".csv", header=False, index=False)
        print(f"\n  Saved: {base}.csv")

        base_d = os.path.join(args.data_dir,
                              f"{args.dataset}-SpatialAdj_Directed{args.out_suffix}")
        pd.DataFrame(agg).to_csv(base_d + ".csv", header=False, index=False)
        print(f"  Saved: {base_d}.csv")

    if args.save_per_scale or args.aggregator == 'stack':
        for k, M in per_scale.items():
            p = os.path.join(args.data_dir,
                             f"{args.dataset}-SpatialAdj{args.out_suffix}_k{k}.csv")
            pd.DataFrame(M).to_csv(p, header=False, index=False)
            print(f"  Per-scale saved: {p}")

    print("\nDone.")


if __name__ == "__main__":
    main()
