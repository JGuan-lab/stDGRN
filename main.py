"""stDGRN main entry point for data preparation, 3-fold edge-level cross-validation, and final inference."""

import numpy as np
import pandas as pd
import time
import os
from pathlib import Path

# Optional DLL search paths for local CUDA/cuDNN libraries on Windows
_cudnn_dll_dir = os.environ.get('CUDNN_DLL_DIR', '')
if _cudnn_dll_dir and os.path.isdir(_cudnn_dll_dir):
    if hasattr(os, 'add_dll_directory'):
        os.add_dll_directory(_cudnn_dll_dir)
    os.environ['PATH'] = _cudnn_dll_dir + os.pathsep + os.environ.get('PATH', '')

_cuda_shims_dir = str(Path(__file__).resolve().parent / 'cuda_shims')
if os.path.isdir(_cuda_shims_dir):
    if hasattr(os, 'add_dll_directory'):
        os.add_dll_directory(_cuda_shims_dir)
    os.environ['PATH'] = _cuda_shims_dir + os.pathsep + os.environ.get('PATH', '')

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()


CONFIG = {
    # Paths
    'input_path': os.environ.get('DEEPRIG_INPUT', './Datasets/Sim/TFs+500/cells500/SIM500_hESC'),
    'output_path': './Output',

    # Model
    'model': 'DeepRIG_Directed_PU',
    'fusion_method': 'hierarchical',

    # Training
    'learning_rate': 0.001,
    'epochs': 600,
    'hidden1': int(os.environ.get('DEEPRIG_HIDDEN1', 200)),
    'dim': 300,
    'dropout': 0.4,
    'weight_decay': float(os.environ.get('DEEPRIG_WD', 1e-4)),
    'early_stopping': 50,
    'ratio': int(os.environ.get('DEEPRIG_RATIO', 8)),

    # Cross-validation
    'cv': 3,
    'train_ratio': 0.7,
    'val_ratio': 0.15,

    # Signed expression edges
    'keep_negative_corr': True,

    # PU learning and correlation-aware negative sampling
    'use_pu_learning': True,
    'unlabeled_weight': 0.3,
    'neg_sampling_strategy': 'correlation_aware',
    'sampling_suppression': 0.3,
    'weight_tiers': None,

    # Auxiliary branch decoders and gate regularization
    'aux_weight': 0.2,
    'gate_anti_collapse_weight': 0.05,

    # Optional OLS residualization of spatial adjacency against expression correlation
    'spatial_residualize': False,

    # Spatial graph and sparsification
    'use_directed_spatial': True,
    'sparsify_k': 20,

    # Node feature normalization
    'feature_norm': 'zscore',

    # TF definition and gene subsetting:
    #   Real datasets:      tf_list_path='./TF_lists/{human,mouse}-tfs.csv',
    #                       tf_source_mode='external_only', gene_subset_mode='tf_outgoing'
    #   Simulated datasets: tf_list_path=None,
    #                       tf_source_mode='label_only', gene_subset_mode='none'
    'tf_list_path': None,
    'tf_source_mode': 'label_only',
    'gene_subset_mode': 'none',

    # Random seed
    'seed': 123,
}


def prepare_data(data_path, label_path, keep_negative_corr=True,
                 tf_list_path=None, tf_source_mode='label_only',
                 gene_subset_mode='none', spatial_residualize=False):
    """Load expression matrix, reference network, spatial adjacency, and resolve regulator TFs."""
    from Core.utils import (load_tf_list, resolve_tf_set,
                            subset_to_active_genes, reindex_labels,
                            subset_matrix)

    label_file = pd.read_csv(label_path, header=0, sep=',')
    data = pd.read_csv(data_path, header=0, index_col=0).T

    var_names = list(data.columns)
    num_genes = len(var_names)

    tf_from_labels = {g for g in label_file['Gene1'] if g in var_names}

    tf_external = None
    if tf_list_path is not None:
        print(f"\n  Loading external TF list: {tf_list_path}")
        tf_external = load_tf_list(tf_list_path, var_names)

    TF = resolve_tf_set(tf_source_mode, tf_external, tf_from_labels)

    print(f"\n  TF source mode: {tf_source_mode}")
    print(f"    TFs from labels:   {len(tf_from_labels)}")
    if tf_external is not None:
        print(f"    TFs from external: {len(tf_external)}")
        overlap = tf_from_labels & tf_external
        label_only_tfs = tf_from_labels - tf_external
        external_only_tfs = tf_external - tf_from_labels
        print(f"    Overlap:           {len(overlap)}")
        if len(label_only_tfs) > 0:
            examples = ', '.join(sorted(list(label_only_tfs))[:5])
            suffix = '...' if len(label_only_tfs) > 5 else ''
            print(f"    In labels only:    {len(label_only_tfs)} ({examples}{suffix})")
        if len(external_only_tfs) > 0:
            examples = ', '.join(sorted(list(external_only_tfs))[:5])
            suffix = '...' if len(external_only_tfs) > 5 else ''
            print(f"    In external only:  {len(external_only_tfs)} ({examples}{suffix})")
    print(f"    Final TF count:    {len(TF)}")

    if gene_subset_mode != 'none' and tf_source_mode != 'label_only':
        print(f"\n  Gene subset mode: {gene_subset_mode}")

        include_all = (gene_subset_mode == 'tf_outgoing')
        kept_genes, filtered_labels_df, old_to_new = subset_to_active_genes(
            var_names, TF, label_file, include_all_targets=include_all)

        labels, AM = reindex_labels(filtered_labels_df, kept_genes)

        if gene_subset_mode == 'tf_and_targets':
            n_new = len(kept_genes)
            node_feat_full = data.T.values
            node_feat = subset_matrix(node_feat_full, old_to_new, n_new)

            data_subset = data[kept_genes]
            print("\n  Computing correlation matrix (subset)...")
            corr = data_subset.corr(method='spearman')
        else:
            kept_genes = var_names
            node_feat = data.T.values

            print("\n  Computing correlation matrix (full)...")
            corr = data.corr(method='spearman')

        var_names = kept_genes
        num_genes = len(var_names)

    else:
        if gene_subset_mode != 'none':
            print(f"\n  [WARN] gene_subset_mode='{gene_subset_mode}' requires "
                  f"tf_source_mode != 'label_only'. Falling back to no subsetting.")

        AM = np.zeros([num_genes, num_genes])
        labels = []
        for _, row in label_file.iterrows():
            if row[0] in var_names and row[1] in var_names:
                i, j = var_names.index(row[0]), var_names.index(row[1])
                AM[i, j] = 1
                labels.append([i, j, 1])
        labels = np.array(labels)
        node_feat = data.T.values

        print("\n  Computing correlation matrix...")
        corr = data.corr(method='spearman')

    if keep_negative_corr:
        adj_expr = corr.values.copy()
    else:
        adj_expr = np.abs(corr.values)
    n_bad_corr = np.size(adj_expr) - np.isfinite(adj_expr).sum()
    if n_bad_corr:
        print(f"  WARNING: Replacing {n_bad_corr} non-finite correlations with 0")
        adj_expr = np.nan_to_num(adj_expr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(adj_expr, 0)

    n_pos = np.sum(adj_expr > 0)
    n_neg = np.sum(adj_expr < 0)
    print(f"  Positive correlations: {n_pos}, Negative: {n_neg}")

    # Load precomputed multi-scale spatial association graph
    data_dir = Path(data_path).parent
    dataset_name = Path(data_path).stem.replace('-ExpressionData', '')
    sp_path = data_dir / f"{dataset_name}-SpatialAdj_Directed_moran.csv"
    if not sp_path.exists():
        sp_path = data_dir / f"{dataset_name}-SpatialAdj_moran.csv"

    if sp_path.exists():
        print(f"  Loading spatial adjacency: {sp_path}")
        adj_sp_full = pd.read_csv(sp_path, header=None).values

        if gene_subset_mode == 'tf_and_targets' and tf_source_mode != 'label_only':
            adj_sp = subset_matrix(adj_sp_full, old_to_new, num_genes)
        else:
            adj_sp = adj_sp_full
        n_bad_sp = np.size(adj_sp) - np.isfinite(adj_sp).sum()
        if n_bad_sp:
            print(f"  WARNING: Replacing {n_bad_sp} non-finite spatial adjacency values with 0")
            adj_sp = np.nan_to_num(adj_sp, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        print("  WARNING: No spatial adjacency found, using expression copy")
        adj_sp = adj_expr.copy()

    if spatial_residualize:
        print("\n  Residualizing spatial adjacency against expression correlation...")
        n = adj_expr.shape[0]
        off_diag = ~np.eye(n, dtype=bool)
        x = adj_expr[off_diag].astype(np.float64)
        y = adj_sp[off_diag].astype(np.float64)

        var_x = np.var(x)
        if var_x > 1e-12:
            beta = np.cov(x, y, ddof=0)[0, 1] / var_x
            alpha = y.mean() - beta * x.mean()
            adj_sp_resid = adj_sp - (alpha + beta * adj_expr)
            np.fill_diagonal(adj_sp_resid, 0.0)

            corr_before = np.corrcoef(x, y)[0, 1]
            x_resid = adj_sp_resid[off_diag]
            corr_after = np.corrcoef(x, x_resid)[0, 1]
            r2 = corr_before ** 2

            print(f"    OLS fit:     beta={beta:.4f}, alpha={alpha:.4f}")
            print(f"    Sp-Expr corr: {corr_before:+.4f} -> {corr_after:+.4f}")
            print(f"    Variance explained by expr (R^2): {r2*100:.1f}%")
            print(f"    Sp range:    [{adj_sp.min():.4f}, {adj_sp.max():.4f}] "
                  f"-> [{adj_sp_resid.min():.4f}, {adj_sp_resid.max():.4f}]")
            adj_sp = adj_sp_resid.astype(np.float32)
        else:
            print("    [WARN] adj_expr variance ~0, skipping residualization")

    print(f"\n  Data summary:")
    print(f"    Genes: {num_genes}, Cells: {node_feat.shape[1]}")
    print(f"    TFs: {len(TF)}, Known edges: {len(labels)}")
    print(f"    Feature range: [{node_feat.min():.2f}, {node_feat.max():.2f}]")
    print(f"    Feature mean/std: {node_feat.mean():.4f} / {node_feat.std():.4f}")
    if gene_subset_mode != 'none' and tf_source_mode != 'label_only':
        n_orig_in_data = sum(
            1 for _, r in label_file.iterrows()
            if r['Gene1'] in set(var_names) and r['Gene2'] in set(var_names))
        print(f"    Original edges (in data): {n_orig_in_data}")
        print(f"    After TF filtering:       {len(labels)}")
        print(f"    Edge reduction:           "
              f"{(1 - len(labels)/max(n_orig_in_data,1))*100:.1f}%")

    return labels, adj_expr, adj_sp, AM, var_names, TF, node_feat


def _final_refit_indices(n_labels, val_ratio=0.15, seed=123):
    """Split all known labels into train and validation indices for final inference."""
    if n_labels <= 0:
        return [], []

    rng = np.random.RandomState(seed)
    indices = rng.permutation(n_labels).tolist()
    if n_labels == 1:
        return indices, []

    val_size = int(n_labels * val_ratio)
    val_size = max(1, min(val_size, n_labels - 1))
    final_val_arr = indices[:val_size]
    final_train_arr = indices[val_size:]
    return final_train_arr, final_val_arr


def main():
    config = CONFIG.copy()

    np.random.seed(config['seed'])
    tf.set_random_seed(config['seed'])

    from train import train_improved, cross_validate

    ipath = Path(config['input_path'])
    opath = Path(config['output_path'])
    opath.mkdir(parents=True, exist_ok=True)

    dataset = ipath.name
    data_file = str(ipath / f"{dataset}-ExpressionData.csv")
    label_file = str(ipath / f"{dataset}-network.csv")

    print("=" * 70)
    print("  stDGRN")
    print("=" * 70)
    print(f"\n  Model: {config['model']}")
    print(f"  Fusion: {config['fusion_method']}")
    print(f"  PU Learning: {config['use_pu_learning']} "
          f"(base_uw={config['unlabeled_weight']})")
    print(f"  Neg Sampling: {config['neg_sampling_strategy']}")
    if config['neg_sampling_strategy'] == 'correlation_aware':
        print(f"    Sampling suppression: {config.get('sampling_suppression', 0.3)}")
        wt = config.get('weight_tiers')
        if wt is None:
            uw = config['unlabeled_weight']
            print(f"    Loss weight tiers:    auto from base_uw={uw} "
                  f"-> [{uw:.2f}, {uw/2:.2f}, 0.05]")
        else:
            print(f"    Loss weight tiers:    {wt}")
    print(f"  Ratio: {config['ratio']}")
    print(f"  Sparsify K: {config['sparsify_k']}")
    print(f"  Feature Norm: {config['feature_norm']}")

    print(f"  TF Source: {config['tf_source_mode']}")
    print(f"  Gene Subset Mode: {config.get('gene_subset_mode', 'none')}")
    if config.get('tf_list_path'):
        print(f"  TF List: {config['tf_list_path']}")
    elif config['tf_source_mode'] == 'external_only':
        print(f"  [WARN] tf_source_mode='external_only' but tf_list_path is None!")
        print(f"         Please set tf_list_path or change tf_source_mode.")

    print(f"  CV folds: {config['cv']}")

    for f in [data_file, label_file]:
        if not Path(f).exists():
            raise FileNotFoundError(f"Missing: {f}")

    print("\n" + "-" * 40)
    print("  Data Preparation")
    print("-" * 40)
    labels, adj_expr, adj_sp, AM, gene_names, TF, node_feat = prepare_data(
        data_file, label_file, config['keep_negative_corr'],
        tf_list_path=config.get('tf_list_path'),
        tf_source_mode=config.get('tf_source_mode', 'label_only'),
        gene_subset_mode=config.get('gene_subset_mode', 'none'),
        spatial_residualize=config.get('spatial_residualize', False))

    print("\n" + "-" * 40)
    print("  Training")
    print("-" * 40)
    start = time.time()

    # Use shared edge-level folds when available; otherwise fall back to random edge CV
    edge_folds_file = ipath / f"{dataset}_edge_folds.csv"
    edge_folds = None
    if edge_folds_file.exists():
        _efd = pd.read_csv(edge_folds_file, dtype={'Gene1': str, 'Gene2': str})
        edge_folds = {(g1, g2): int(f) for g1, g2, f in
                      zip(_efd['Gene1'], _efd['Gene2'], _efd['fold'])}
        print(f"\n  [CV] Loaded shared edge folds: {edge_folds_file.name} ({len(edge_folds)} edges)")
    else:
        print(f"\n  [CV] {edge_folds_file.name} not found; using random edge-level CV")

    if config['cv'] > 1:
        cv_output = cross_validate(
            config, adj_expr, adj_sp, node_feat, labels, AM,
            gene_names, TF, str(opath), dataset,
            n_folds=config['cv'], adj_expr_raw=adj_expr.copy(), edge_folds=edge_folds)
        cv_path = str(opath / f"CV_predictions_{dataset}.csv")
        cv_output.to_csv(cv_path, header=True, index=False)
        print(f"\n  CV predictions saved: {cv_path}")

    final_train_arr, final_val_arr = _final_refit_indices(
        labels.shape[0],
        val_ratio=config.get('val_ratio', 0.15),
        seed=config.get('seed', 123))

    print("\n  Final inference: refit on all known labels, exclude all known edges")
    result_path = str(opath / f"pred_final_{dataset}.csv")
    output = train_improved(
        config, adj_expr, adj_sp, node_feat, labels, AM,
        gene_names, TF, result_path,
        train_indices=final_train_arr, val_indices=final_val_arr,
        test_indices=[], adj_expr_raw=adj_expr.copy(),
        output_exclude_mode='all_known')

    final_path = str(opath / f"Inferred_result_{dataset}.csv")
    output.to_csv(final_path, header=True, index=False)

    elapsed = time.time() - start
    print(f"\n{'='*70}")
    print(f"  Done! {elapsed:.1f}s ({elapsed/60:.1f}min)")
    print(f"  Predicted edges: {len(output)}")
    print(f"  Output: {final_path}")
    print(f"{'='*70}")

    print(f"\n  Top 10 predictions:")
    print(output.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
