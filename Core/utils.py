"""Utility functions for data preprocessing, graph normalization, TF filtering, and PU sampling in stDGRN."""

import random
import numpy as np
import pandas as pd
import scipy.sparse as sp
from pathlib import Path
from Core.inits import glorot


def subset_to_active_genes(var_names, TF, labels_df, include_all_targets=True):
    """Filter reference edges to TF-outgoing pairs and determine the active gene subset."""
    var_set = set(var_names)
    var_name_to_idx = {g: i for i, g in enumerate(var_names)}

    tf_outgoing_mask = labels_df['Gene1'].isin(TF)
    in_dataset_mask = labels_df['Gene1'].isin(var_set) & labels_df['Gene2'].isin(var_set)
    filtered_labels_df = labels_df[tf_outgoing_mask & in_dataset_mask].copy()

    n_orig = len(labels_df[in_dataset_mask])
    n_filtered = len(filtered_labels_df)
    n_dropped = n_orig - n_filtered

    if include_all_targets:
        kept_set = set(var_names)
    else:
        targets_in_labels = set(filtered_labels_df['Gene2'].unique())
        kept_set = TF | targets_in_labels

    kept_genes = [g for g in var_names if g in kept_set]
    old_to_new = {var_name_to_idx[g]: i for i, g in enumerate(kept_genes)}

    print(f"\n  Gene subsetting:")
    print(f"    Original genes:     {len(var_names)}")
    print(f"    External TFs:       {len(TF)} (in dataset)")
    print(f"    Labels before:      {n_orig} (Gene1 & Gene2 in dataset)")
    print(f"    Labels after:       {n_filtered} (Gene1 in TF only)")
    print(f"    Dropped edges:      {n_dropped} (Gene1 not in external TF)")
    if not include_all_targets:
        print(f"    Subset genes:       {len(kept_genes)}")
    else:
        print(f"    Subset genes:       {len(kept_genes)} (all genes kept, "
              f"labels restricted to TF outgoing)")

    return kept_genes, filtered_labels_df, old_to_new


def reindex_labels(labels_df, var_names_new):
    """Map gene names in labels_df to integer indices and build the binary adjacency matrix."""
    g2i = {g: i for i, g in enumerate(var_names_new)}
    n = len(var_names_new)
    AM = np.zeros((n, n), dtype=np.int32)
    labels_list = []

    for _, row in labels_df.iterrows():
        g1, g2 = row['Gene1'], row['Gene2']
        if g1 in g2i and g2 in g2i:
            i, j = g2i[g1], g2i[g2]
            AM[i, j] = 1
            labels_list.append([i, j, 1])

    labels = np.array(labels_list, dtype=np.int32) if labels_list else np.zeros((0, 3), dtype=np.int32)
    return labels, AM


def subset_matrix(mat, old_to_new, n_new):
    """Extract subset rows (and columns if square) according to old_to_new index mapping."""
    old_indices = sorted(old_to_new.keys(), key=lambda x: old_to_new[x])

    if mat.shape[0] == mat.shape[1]:
        return mat[np.ix_(old_indices, old_indices)]
    else:
        return mat[old_indices]


def load_tf_list(tf_list_path, var_names):
    """Load an external TF list (.txt, .csv, or .tsv) and match against dataset gene names."""
    tf_list_path = Path(tf_list_path)
    if not tf_list_path.exists():
        raise FileNotFoundError(f"TF list file not found: {tf_list_path}")

    suffix = tf_list_path.suffix.lower()
    var_set = set(var_names)

    if suffix == '.txt':
        with open(tf_list_path, 'r') as f:
            raw_tfs = {line.strip() for line in f if line.strip()}

    elif suffix in ('.csv', '.tsv'):
        sep = '\t' if suffix == '.tsv' else ','
        df = pd.read_csv(tf_list_path, sep=sep)

        tf_col = None
        priority_keywords = ['tf', 'gene', 'symbol', 'name', 'regulator']
        for col in df.columns:
            if any(kw in col.lower() for kw in priority_keywords):
                tf_col = col
                break
        if tf_col is None:
            tf_col = df.columns[0]

        raw_tfs = set(df[tf_col].dropna().astype(str).str.strip())
        print(f"  Using column '{tf_col}' from {tf_list_path.name}")

    else:
        raise ValueError(f"Unsupported TF list format: {suffix}. Use .txt, .csv, or .tsv")

    var_case_map = {}
    for gene in var_names:
        var_case_map.setdefault(gene.casefold(), gene)

    tf_set = set()
    n_matched_raw = 0
    for tf_name in raw_tfs:
        if tf_name in var_set:
            matched = tf_name
        else:
            matched = var_case_map.get(tf_name.casefold())

        if matched is not None:
            tf_set.add(matched)
            n_matched_raw += 1

    n_missing = len(raw_tfs) - n_matched_raw

    print(f"  External TF list: {len(raw_tfs)} total, "
          f"{len(tf_set)} matched to dataset, "
          f"{n_missing} not in gene list")

    return tf_set


def resolve_tf_set(tf_source_mode, tf_external, tf_from_labels):
    """Resolve the active regulator TF set based on tf_source_mode."""
    if tf_source_mode == 'external_only':
        if tf_external is None:
            raise ValueError(
                "tf_source_mode='external_only' but no external TF list provided. "
                "Please set tf_list_path in CONFIG.")
        if len(tf_external) == 0:
            raise ValueError(
                "tf_source_mode='external_only' but the external TF list matched 0 "
                "genes in the expression matrix. Check species and gene-name format.")
        tf_final = tf_external

    elif tf_source_mode == 'union':
        if tf_external is None:
            print("  [WARN] tf_source_mode='union' but no external TF list; "
                  "falling back to label-derived TFs")
            tf_final = tf_from_labels
        else:
            tf_final = tf_external | tf_from_labels

    elif tf_source_mode == 'label_only':
        tf_final = tf_from_labels

    else:
        raise ValueError(
            f"Unknown tf_source_mode: {tf_source_mode}. "
            f"Use 'external_only', 'union', or 'label_only'.")

    return tf_final


def normalize_features(features, method='zscore'):
    """Normalize gene expression features row-wise."""
    if method == 'none':
        return features.astype(np.float32)

    features = np.array(features, dtype=np.float32)

    if method == 'zscore':
        mu = features.mean(axis=1, keepdims=True)
        std = features.std(axis=1, keepdims=True)
        std = np.where(std < 1e-8, 1.0, std)
        return ((features - mu) / std).astype(np.float32)

    elif method == 'minmax':
        fmin = features.min(axis=1, keepdims=True)
        fmax = features.max(axis=1, keepdims=True)
        denom = fmax - fmin
        denom = np.where(denom < 1e-8, 1.0, denom)
        return ((features - fmin) / denom).astype(np.float32)

    else:
        raise ValueError(f"Unknown normalization method: {method}")


def normalize_adj_symmetric(adj):
    """Symmetric normalization: D^{-1/2} (A + I) D^{-1/2}."""
    adj = np.array(adj, dtype=np.float32)
    adj = adj + np.eye(adj.shape[0], dtype=np.float32)
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1)).flatten()
    d_inv_sqrt = np.power(rowsum, -0.5)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    D = sp.diags(d_inv_sqrt)
    return (D @ adj @ D).toarray().astype(np.float32)


def normalize_adj_signed(adj, add_self_loop=True):
    """Row-wise absolute-sum normalization for signed adjacency matrices."""
    adj = np.array(adj, dtype=np.float32)
    if add_self_loop:
        adj = adj + np.eye(adj.shape[0], dtype=np.float32)
    row_abs_sum = np.abs(adj).sum(axis=1, keepdims=True)
    row_abs_sum = np.where(row_abs_sum == 0, 1.0, row_abs_sum)
    return (adj / row_abs_sum).astype(np.float32)


def normalize_adj_asymmetric(adj, add_self_loop=True):
    """Asymmetric row normalization using row absolute sums."""
    adj = np.array(adj, dtype=np.float32)
    if add_self_loop:
        adj = adj + np.eye(adj.shape[0], dtype=np.float32)
    row_abs_sum = np.abs(adj).sum(axis=1)
    row_abs_sum = np.where(row_abs_sum == 0, 1.0, row_abs_sum)
    return (np.diag(1.0 / row_abs_sum) @ adj).astype(np.float32)


def preprocess_adj(adj, signed=False):
    """Normalize an adjacency matrix with self-loops."""
    if signed or np.any(adj < 0):
        return normalize_adj_signed(adj, add_self_loop=True)
    return normalize_adj_symmetric(adj)


def sparsify_adj(adj, method='topk', k=20, threshold=None, symmetric=True):
    """Sparsify a dense correlation or association matrix via top-k or thresholding."""
    adj = np.array(adj, dtype=np.float32)
    n = adj.shape[0]
    np.fill_diagonal(adj, 0)

    if method == 'topk':
        adj_abs = np.abs(adj)
        adj_sparse = np.zeros_like(adj)

        for i in range(n):
            row = adj_abs[i]
            nonzero_count = np.count_nonzero(row)
            actual_k = min(k, nonzero_count)
            if actual_k == 0:
                continue
            top_indices = np.argpartition(row, -actual_k)[-actual_k:]
            for j in top_indices:
                if row[j] > 0:
                    adj_sparse[i, j] = adj[i, j]

        if symmetric:
            mask_union = (adj_sparse != 0) | (adj_sparse.T != 0)
            adj_sym = np.where(
                np.abs(adj_sparse) >= np.abs(adj_sparse.T),
                adj_sparse, adj_sparse.T)
            adj_sparse = adj_sym * mask_union

        return adj_sparse

    elif method == 'threshold':
        if threshold is None:
            nonzero_abs = np.abs(adj[adj != 0])
            threshold = np.percentile(nonzero_abs, 75) if len(nonzero_abs) > 0 else 0.1
        mask = np.abs(adj) >= threshold
        adj_sparse = adj * mask
        if symmetric:
            mask_sym = mask | mask.T
            adj_sparse = adj * mask_sym
        return adj_sparse

    else:
        raise ValueError(f"Unknown sparsification method: {method}")


def _build_logits_and_mask(labels, indices, n_gene):
    """Build flattened label vector and binary positive mask for a subset of edge indices."""
    logits = sp.csr_matrix(
        (labels[indices, 2], (labels[indices, 0], labels[indices, 1])),
        shape=(n_gene, n_gene)
    ).toarray().reshape([-1, 1])
    mask = np.array(logits[:, 0] != 0, dtype=np.int32).reshape([-1, 1])
    return logits.astype(np.float32), mask


def load_data_dual(adj_expr, adj_sp, train_arr, test_arr, labels, AM):
    """Prepare unsigned dual-graph inputs and train/test masks."""
    n_gene = AM.shape[0]
    logits_train, train_mask = _build_logits_and_mask(labels, train_arr, n_gene)
    logits_test, test_mask = _build_logits_and_mask(labels, test_arr, n_gene)
    adj_e = preprocess_adj(adj_expr, signed=False)
    adj_s = preprocess_adj(adj_sp, signed=False)
    return adj_e, adj_s, n_gene, logits_train, logits_test, train_mask, test_mask, np.abs(labels)


def load_data_dual_signed(adj_expr, adj_sp, train_arr, test_arr, labels, AM):
    """Prepare signed dual-graph inputs and train/test masks."""
    n_gene = AM.shape[0]
    logits_train, train_mask = _build_logits_and_mask(labels, train_arr, n_gene)
    logits_test, test_mask = _build_logits_and_mask(labels, test_arr, n_gene)
    adj_e = preprocess_adj(adj_expr, signed=True)
    adj_s = preprocess_adj(adj_sp, signed=True)
    return adj_e, adj_s, n_gene, logits_train, logits_test, train_mask, test_mask, np.abs(labels)


def load_data_directed(adj_expr, adj_sp_directed, train_arr, test_arr, labels, AM):
    """Prepare signed expression graph and directed spatial graph inputs."""
    n_gene = AM.shape[0]
    logits_train, train_mask = _build_logits_and_mask(labels, train_arr, n_gene)
    logits_test, test_mask = _build_logits_and_mask(labels, test_arr, n_gene)
    adj_e = preprocess_adj(adj_expr, signed=True)
    adj_s = normalize_adj_asymmetric(adj_sp_directed, add_self_loop=True)
    return adj_e, adj_s, n_gene, logits_train, logits_test, train_mask, test_mask, np.abs(labels)


def generate_mask(labels, ratio, N, n_gene):
    """Uniformly sample negative edges across all gene pairs."""
    A = sp.csr_matrix(
        (labels[:, 2], (labels[:, 0], labels[:, 1])),
        shape=(n_gene, n_gene)).toarray()
    mask = np.zeros((n_gene, n_gene), dtype=np.int32)
    label_neg = []
    while len(label_neg) < ratio * N:
        a = random.randint(0, n_gene - 1)
        b = random.randint(0, n_gene - 1)
        if A[a, b] != 1 and mask[a, b] != 1 and a != b:
            mask[a, b] = 1
            label_neg.append([a, b])
    return mask.reshape([-1, 1]), np.array(label_neg, dtype=np.int32)


def generate_mask_fixed(labels, ratio, N, n_gene, seed=None):
    """Seeded uniform negative sampling."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    return generate_mask(labels, ratio, N, n_gene)


def generate_mask_tf_space(labels, ratio, N, n_gene, TF_indices=None, seed=None):
    """Uniformly sample unlabeled edges within the TF-to-gene candidate space."""
    if seed is not None:
        np.random.seed(seed)

    A = sp.csr_matrix(
        (labels[:, 2], (labels[:, 0], labels[:, 1])),
        shape=(n_gene, n_gene)).toarray()

    if TF_indices is not None and len(TF_indices) > 0:
        TF_list = np.array(list(TF_indices))
    else:
        TF_list = None

    target_count = ratio * N
    mask = np.zeros((n_gene, n_gene), dtype=np.int32)
    found = 0

    batch_size = min(target_count * 3, 100000)
    max_rounds = 200

    for _ in range(max_rounds):
        if found >= target_count:
            break
        if TF_list is not None:
            srcs = TF_list[np.random.randint(0, len(TF_list), size=batch_size)]
        else:
            srcs = np.random.randint(0, n_gene, size=batch_size)
        tgts = np.random.randint(0, n_gene, size=batch_size)
        valid = (srcs != tgts) & (A[srcs, tgts] != 1) & (mask[srcs, tgts] != 1)
        valid_srcs = srcs[valid]
        valid_tgts = tgts[valid]
        pairs = np.unique(np.stack([valid_srcs, valid_tgts], axis=1), axis=0)
        need = target_count - found
        pairs = pairs[:need]
        if len(pairs) > 0:
            mask[pairs[:, 0], pairs[:, 1]] = 1
            found += len(pairs)

    return mask.reshape([-1, 1]), None


def generate_mask_pu_weighted(labels, ratio, n_pos, n_gene,
                              unlabeled_weight=0.5, TF_indices=None):
    """Uniform PU-weighted unlabeled edge sampling."""
    positive_set_flat = set()
    for i in range(len(labels)):
        s, t = int(labels[i, 0]), int(labels[i, 1])
        positive_set_flat.add(s * n_gene + t)

    n_neg = n_pos * ratio

    if TF_indices is not None and len(TF_indices) > 0:
        TF_list = np.array(list(TF_indices))
    else:
        TF_list = None

    neg_mask = np.zeros((n_gene * n_gene, 1), dtype=np.int32)
    sample_weights = np.ones((n_gene * n_gene, 1), dtype=np.float32)
    found = 0

    batch_size = min(n_neg * 3, 100000)
    max_rounds = 200

    for _ in range(max_rounds):
        if found >= n_neg:
            break
        if TF_list is not None:
            srcs = TF_list[np.random.randint(0, len(TF_list), size=batch_size)]
        else:
            srcs = np.random.randint(0, n_gene, size=batch_size)
        tgts = np.random.randint(0, n_gene, size=batch_size)
        flat_idx = srcs * n_gene + tgts

        valid = (srcs != tgts) & (neg_mask[flat_idx, 0] != 1)
        valid_flat = flat_idx[valid]
        valid_mask = np.array([f not in positive_set_flat for f in valid_flat])
        valid_flat = valid_flat[valid_mask]

        valid_flat = np.unique(valid_flat)
        need = n_neg - found
        valid_flat = valid_flat[:need]

        if len(valid_flat) > 0:
            neg_mask[valid_flat, 0] = 1
            sample_weights[valid_flat, 0] = unlabeled_weight
            found += len(valid_flat)

    return neg_mask, None, sample_weights


DEFAULT_WEIGHT_TIERS = [
    (0.1, None),
    (0.4, None),
    (1.01, None),
]


def _resolve_weight_tiers(weight_tiers, base_uw):
    """Resolve correlation thresholds and corresponding unlabeled loss weights."""
    resolved = []
    for i, tier in enumerate(weight_tiers):
        thresh = tier[0]
        w = tier[1]
        if w is None:
            if i == 0:
                w = base_uw
            elif i == 1:
                w = base_uw / 2.0
            else:
                w = 0.05
        resolved.append((thresh, float(w)))
    return resolved


def precompute_negative_pool(labels, n_gene, TF_indices=None, corr_matrix=None,
                             sampling_suppression=0.3):
    """Precompute the unlabeled candidate pool and correlation-suppressed sampling probabilities."""
    positive_set = set()
    for i in range(len(labels)):
        positive_set.add((int(labels[i, 0]), int(labels[i, 1])))

    if TF_indices is not None and len(TF_indices) > 0:
        tf_list = sorted(TF_indices)
    else:
        tf_list = list(range(n_gene))

    srcs_list, tgts_list = [], []
    for s in tf_list:
        for t in range(n_gene):
            if s != t and (s, t) not in positive_set:
                srcs_list.append(s)
                tgts_list.append(t)

    srcs = np.array(srcs_list, dtype=np.int32)
    tgts = np.array(tgts_list, dtype=np.int32)
    n_candidates = len(srcs)

    if corr_matrix is not None:
        abs_corr = np.abs(corr_matrix[srcs, tgts]).astype(np.float64)
        abs_corr = np.nan_to_num(abs_corr, nan=0.0, posinf=1.0, neginf=1.0)
    else:
        abs_corr = np.zeros(n_candidates, dtype=np.float64)

    if sampling_suppression > 0 and corr_matrix is not None:
        floor = 0.1
        sampling_probs = np.maximum(1.0 - sampling_suppression * abs_corr, floor)
    else:
        sampling_probs = np.ones(n_candidates, dtype=np.float64)

    prob_sum = sampling_probs.sum()
    if (not np.isfinite(prob_sum)) or prob_sum <= 0:
        sampling_probs = np.ones(n_candidates, dtype=np.float64)
        prob_sum = sampling_probs.sum()
    sampling_probs = sampling_probs / prob_sum
    corr_stats = _compute_pool_stats(abs_corr, sampling_probs, corr_matrix is not None)

    pool = {
        'srcs': srcs,
        'tgts': tgts,
        'abs_corr': abs_corr,
        'sampling_probs': sampling_probs,
        'n_candidates': n_candidates,
        'corr_stats': corr_stats,
    }
    return pool


def _compute_pool_stats(abs_corr, sampling_probs, has_corr):
    """Compute summary statistics for the unlabeled candidate pool."""
    if not has_corr:
        return {'mode': 'uniform'}
    return {
        'mean_abs_corr': float(np.mean(abs_corr)),
        'median_abs_corr': float(np.median(abs_corr)),
        'p25_abs_corr': float(np.percentile(abs_corr, 25)),
        'p75_abs_corr': float(np.percentile(abs_corr, 75)),
        'tier_low_frac': float(np.mean(abs_corr < 0.1)),
        'tier_mid_frac': float(np.mean((abs_corr >= 0.1) & (abs_corr < 0.4))),
        'tier_high_frac': float(np.mean(abs_corr >= 0.4)),
        'sampling_prob_min': float(np.min(sampling_probs)),
        'sampling_prob_max': float(np.max(sampling_probs)),
        'sampling_prob_ratio': float(np.max(sampling_probs) / (np.min(sampling_probs) + 1e-12)),
    }


def sample_from_pool(pool, n_neg, n_gene, base_uw=0.3, weight_tiers=None):
    """Draw unlabeled edges without replacement and assign correlation-tiered PU loss weights."""
    n_candidates = pool['n_candidates']
    actual_neg = min(n_neg, n_candidates)

    chosen_idx = np.random.choice(
        n_candidates, size=actual_neg, replace=False, p=pool['sampling_probs'])

    chosen_srcs = pool['srcs'][chosen_idx]
    chosen_tgts = pool['tgts'][chosen_idx]
    chosen_abs_corr = pool['abs_corr'][chosen_idx]
    flat_idx = chosen_srcs.astype(np.int64) * n_gene + chosen_tgts.astype(np.int64)

    neg_mask = np.zeros((n_gene * n_gene, 1), dtype=np.int32)
    sample_weights = np.ones((n_gene * n_gene, 1), dtype=np.float32)
    neg_mask[flat_idx, 0] = 1

    if weight_tiers is None:
        weight_tiers = DEFAULT_WEIGHT_TIERS
    resolved_tiers = _resolve_weight_tiers(weight_tiers, base_uw)

    per_sample_w = np.empty(actual_neg, dtype=np.float32)
    prev_thresh = 0.0
    for thresh, w in resolved_tiers:
        tier_mask = (chosen_abs_corr >= prev_thresh) & (chosen_abs_corr < thresh)
        per_sample_w[tier_mask] = w
        prev_thresh = thresh

    sample_weights[flat_idx, 0] = per_sample_w
    return neg_mask, None, sample_weights


def print_pool_diagnostics(pool, base_uw=0.3, weight_tiers=None):
    """Print diagnostic statistics for the correlation-aware PU negative pool."""
    stats = pool['corr_stats']
    print(f"\n  Negative sampling diagnostics (correlation-aware PU):")
    print(f"    Total candidates: {pool['n_candidates']:,}")

    if 'mode' in stats and stats['mode'] == 'uniform':
        print(f"    Mode: uniform (no correlation data)")
        return

    print(f"    Candidate |corr| distribution:")
    print(f"      Mean: {stats['mean_abs_corr']:.4f}, "
          f"Median: {stats['median_abs_corr']:.4f}")
    print(f"      P25: {stats['p25_abs_corr']:.4f}, "
          f"P75: {stats['p75_abs_corr']:.4f}")

    print(f"    Tier distribution of candidates:")
    print(f"      |corr| < 0.1 (low correlation):    "
          f"{stats['tier_low_frac']*100:.1f}%")
    print(f"      0.1 <= |corr| < 0.4 (moderate):    "
          f"{stats['tier_mid_frac']*100:.1f}%")
    print(f"      |corr| >= 0.4 (high PU risk):      "
          f"{stats['tier_high_frac']*100:.1f}%")

    print(f"    Sampling probability range:")
    print(f"      Min: {stats['sampling_prob_min']:.6f}, "
          f"Max: {stats['sampling_prob_max']:.6f}")
    print(f"      Max/Min ratio: {stats['sampling_prob_ratio']:.1f}x")

    if weight_tiers is None:
        weight_tiers = DEFAULT_WEIGHT_TIERS
    resolved = _resolve_weight_tiers(weight_tiers, base_uw)
    print(f"    Loss weight tiers:")
    prev = 0.0
    for thresh, w in resolved:
        if thresh > 1.0:
            print(f"      |corr| >= {prev:.1f}:        weight = {w:.4f}")
        else:
            print(f"      {prev:.1f} <= |corr| < {thresh:.1f}: weight = {w:.4f}")
        prev = thresh


def construct_feed_dict_dual(adj_expr, adj_sp, features, labels,
                             labels_mask, negative_mask, placeholders):
    return {
        placeholders['adjacency_matrix_expr']: adj_expr,
        placeholders['adjacency_matrix_sp']: adj_sp,
        placeholders['features']: features,
        placeholders['labels']: labels,
        placeholders['labels_mask']: labels_mask,
        placeholders['negative_mask']: negative_mask,
    }


def div_list(ls, n):
    """Split a list into n roughly equal parts."""
    j = len(ls) // n
    parts = [ls[i:i + j] for i in range(0, (n - 1) * j, j)]
    parts.append(ls[(n - 1) * j:])
    return parts
