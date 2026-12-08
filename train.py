"""Training and edge-level cross-validation module for stDGRN."""

from __future__ import division, print_function
import numpy as np
import time
import os
from pathlib import Path


def _add_dll_path(path):
    if path and os.path.isdir(path):
        if hasattr(os, 'add_dll_directory'):
            os.add_dll_directory(path)
        os.environ['PATH'] = path + os.pathsep + os.environ.get('PATH', '')


_add_dll_path(os.environ.get('CUDNN_DLL_DIR', ''))
_add_dll_path(str(Path(__file__).resolve().parent / 'cuda_shims'))

import tensorflow.compat.v1 as tf
import pandas as pd

from Core.utils import (
    load_data_dual, load_data_dual_signed, load_data_directed,
    generate_mask_pu_weighted, generate_mask_tf_space,
    construct_feed_dict_dual, div_list, sparsify_adj,
    normalize_features, _build_logits_and_mask,
    precompute_negative_pool, sample_from_pool, print_pool_diagnostics,
)
from Core.models import get_model
from Core.metrics import compute_metrics_numpy


class EarlyStopping:
    """Early stopping handler with in-memory best-weight checkpointing."""

    def __init__(self, patience=15, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = None
        self.best_epoch = 0
        self.counter = 0
        self._best_weights = None
        self._var_list = None
        self._assign_ops = None

    def set_session(self, sess):
        self._var_list = tf.trainable_variables()
        self._placeholders = [tf.placeholder(dtype=v.dtype, shape=v.shape)
                              for v in self._var_list]
        self._assign_ops = [v.assign(p) for v, p in
                            zip(self._var_list, self._placeholders)]
        self._sess = sess

    def step(self, val_loss, epoch):
        """Return True if validation loss has not improved for `patience` epochs."""
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
            self._best_weights = self._sess.run(self._var_list)
            return False
        self.counter += 1
        return self.counter >= self.patience

    def restore_best(self):
        if self._best_weights is not None:
            feed = {p: w for p, w in zip(self._placeholders, self._best_weights)}
            self._sess.run(self._assign_ops, feed_dict=feed)
            print(f"  Restored best weights from epoch {self.best_epoch + 1}")

    def cleanup(self):
        self._best_weights = None


def split_train_val_test(labels, train_ratio=0.7, val_ratio=0.15, seed=None):
    if seed is not None:
        np.random.seed(seed)
    n = labels.shape[0]
    idx = np.random.permutation(n)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return (idx[:n_train].tolist(),
            idx[n_train:n_train + n_val].tolist(),
            idx[n_train + n_val:].tolist())


def compute_pos_weight(ratio, unlabeled_weight):
    """Compute balanced positive-edge loss weight for PU learning."""
    pw = ratio * unlabeled_weight
    print(f"  pos_weight = ratio({ratio}) * base_uw({unlabeled_weight}) = {pw:.2f}")
    return pw


def load_data_with_config(adj_expr, adj_sp, train_arr, test_arr, labels, AM,
                          use_directed=False, keep_negative=False):
    """Dispatch graph normalization loader based on directed/signed configuration."""
    if use_directed:
        return load_data_directed(adj_expr, adj_sp, train_arr, test_arr, labels, AM)
    elif keep_negative:
        return load_data_dual_signed(adj_expr, adj_sp, train_arr, test_arr, labels, AM)
    else:
        return load_data_dual(adj_expr, adj_sp, train_arr, test_arr, labels, AM)


def infer_direction(adj_expr_raw, gene_names, results_df, threshold=0.1):
    """Annotate predicted edges as activation, repression, or uncertain from Spearman correlation."""
    g2i = {name: idx for idx, name in enumerate(gene_names)}
    directions, corrs = [], []
    for _, row in results_df.iterrows():
        i, j = g2i.get(row['Gene1']), g2i.get(row['Gene2'])
        if i is None or j is None:
            directions.append('unknown'); corrs.append(0.0); continue
        c = adj_expr_raw[i, j]
        corrs.append(c)
        if abs(c) < threshold:
            directions.append('uncertain')
        elif c > 0:
            directions.append('activation')
        else:
            directions.append('repression')
    return directions, corrs


def train_improved(config, adj_expr, adj_sp, features, labels, AM,
                   gene_names, TF, result_path,
                   train_indices=None, val_indices=None, test_indices=None,
                   adj_expr_raw=None, verbose=True,
                   output_exclude_mode='train_val'):
    """Train stDGRN on a single train/val/test split and export ranked TF-to-gene predictions."""
    tf.reset_default_graph()

    seed = config.get('seed', 123)
    np.random.seed(seed)
    tf.set_random_seed(seed)

    if adj_expr_raw is None:
        adj_expr_raw = adj_expr.copy()

    feat_norm = config.get('feature_norm', 'zscore')
    if feat_norm != 'none':
        print(f"\nNormalizing features ({feat_norm})...")
        features = normalize_features(features, method=feat_norm)
        feat_range = (features.min(), features.max(), features.mean(), features.std())
        print(f"  After normalization: range=[{feat_range[0]:.2f}, {feat_range[1]:.2f}], "
              f"mean={feat_range[2]:.4f}, std={feat_range[3]:.4f}")

    sparsify_k = config.get('sparsify_k', 20)
    use_directed = config.get('use_directed_spatial', False)
    print(f"\nSparsifying adjacency matrices (top-{sparsify_k})...")

    adj_expr_sparse = sparsify_adj(adj_expr, method='topk', k=sparsify_k, symmetric=True)
    adj_sp_sparse = sparsify_adj(adj_sp, method='topk', k=sparsify_k,
                                 symmetric=(not use_directed))

    n_expr_edges = np.count_nonzero(adj_expr_sparse)
    n_sp_edges = np.count_nonzero(adj_sp_sparse)
    n_total = adj_expr.shape[0] ** 2
    print(f"  Expression graph: {n_expr_edges}/{n_total} edges "
          f"({n_expr_edges/n_total*100:.1f}%)")
    print(f"  Spatial graph:    {n_sp_edges}/{n_total} edges "
          f"({n_sp_edges/n_total*100:.1f}%)")

    g2i = {name: idx for idx, name in enumerate(gene_names)}
    TF_indices = {g2i[g] for g in TF if g in g2i}
    print(f"\n  Using {len(TF_indices)} TF indices for unlabeled edge sampling")

    if train_indices is not None:
        train_arr, val_arr, test_arr = train_indices, val_indices, test_indices
    else:
        train_arr, val_arr, test_arr = split_train_val_test(
            labels, config.get('train_ratio', 0.7),
            config.get('val_ratio', 0.15), seed=seed)

    print(f"\n  Split: train={len(train_arr)}, val={len(val_arr)}, test={len(test_arr)}")

    n_gene = AM.shape[0]

    keep_negative = config.get('keep_negative_corr', False)
    adj_e, adj_s, _, logits_train, logits_test, train_mask, test_mask, labels_data = \
        load_data_with_config(adj_expr_sparse, adj_sp_sparse, train_arr, test_arr, labels, AM,
                              use_directed, keep_negative)

    logits_val, val_mask = _build_logits_and_mask(labels, val_arr, n_gene)

    ratio = config.get('ratio', 8)
    use_pu = config.get('use_pu_learning', True)
    uw = config.get('unlabeled_weight', 0.3)
    lr = config.get('learning_rate', 0.001)
    wd = config.get('weight_decay', 1e-4)
    h1 = config.get('hidden1', 200)
    dr = config.get('dropout', 0.3)
    dim = config.get('dim', 300)
    epochs = config.get('epochs', 600)

    neg_strategy = config.get('neg_sampling_strategy', 'correlation_aware')
    sampling_suppression = config.get('sampling_suppression', 0.3)
    weight_tiers = config.get('weight_tiers', None)

    aux_weight = config.get('aux_weight', 0.2)
    gate_anti_collapse_weight = config.get('gate_anti_collapse_weight', 0.05)

    if use_pu:
        pos_weight = compute_pos_weight(ratio, uw)
    else:
        pos_weight = float(ratio)

    neg_pool = None
    if use_pu and neg_strategy == 'correlation_aware':
        print(f"\n  Building correlation-aware unlabeled candidate pool...")
        print(f"    Sampling suppression: {sampling_suppression}")

        neg_pool = precompute_negative_pool(
            labels=labels,
            n_gene=n_gene,
            TF_indices=TF_indices,
            corr_matrix=adj_expr_raw,
            sampling_suppression=sampling_suppression,
        )
        print_pool_diagnostics(neg_pool, base_uw=uw, weight_tiers=weight_tiers)
    else:
        print(f"\n  Negative sampling: uniform")

    placeholders = {
        'adjacency_matrix_expr': tf.placeholder(tf.float32, shape=adj_e.shape),
        'adjacency_matrix_sp': tf.placeholder(tf.float32, shape=adj_s.shape),
        'features': tf.placeholder(tf.float32, shape=features.shape),
        'labels': tf.placeholder(tf.float32, shape=(None, 1)),
        'labels_mask': tf.placeholder(tf.int32),
        'negative_mask': tf.placeholder(tf.int32),
        'sample_weights': tf.placeholder(tf.float32, shape=(None, 1)),
    }

    model_type = config.get('model', 'DeepRIG_Directed_PU')
    fusion = config.get('fusion_method', 'hierarchical')

    model = get_model(
        model_type, placeholders, features.shape[1], n_gene, dim,
        use_pu_learning=use_pu,
        fusion_method=fusion,
        learning_rate=lr, weight_decay=wd,
        hidden1=h1, dropout=dr,
        pos_weight=pos_weight,
        aux_weight=aux_weight,
        gate_anti_collapse_weight=gate_anti_collapse_weight)

    sess_config = tf.ConfigProto(allow_soft_placement=True)
    sess_config.gpu_options.allow_growth = True
    sess_config.log_device_placement = bool(config.get('log_device_placement', False))
    sess = tf.Session(config=sess_config)
    sess.run(tf.global_variables_initializer())

    early_stop = EarlyStopping(patience=config.get('early_stopping', 15))
    early_stop.set_session(sess)

    # Fixed uniform unlabeled edges for validation and test evaluation
    val_neg_mask, _ = generate_mask_tf_space(
        labels, ratio, len(val_arr), n_gene, TF_indices, seed=seed * 2)
    test_neg_mask, _ = generate_mask_tf_space(
        labels, ratio, len(test_arr), n_gene, TF_indices, seed=seed * 3)
    val_neg_mask = val_neg_mask.astype(np.int32)
    test_neg_mask = test_neg_mask.astype(np.int32)

    val_weights = np.ones((n_gene * n_gene, 1), dtype=np.float32)
    val_weights[val_neg_mask.flatten() == 1] = uw

    for epoch in range(epochs):
        t0 = time.time()

        if use_pu:
            if neg_pool is not None:
                neg_mask, _, sample_w = sample_from_pool(
                    neg_pool,
                    n_neg=ratio * len(train_arr),
                    n_gene=n_gene,
                    base_uw=uw,
                    weight_tiers=weight_tiers)
            else:
                neg_mask, _, sample_w = generate_mask_pu_weighted(
                    labels, ratio, len(train_arr), n_gene,
                    unlabeled_weight=uw, TF_indices=TF_indices)
        else:
            neg_mask, _ = generate_mask_tf_space(
                labels, ratio, len(train_arr), n_gene, TF_indices)
            neg_mask = neg_mask.astype(np.int32)
            sample_w = np.ones((n_gene * n_gene, 1), dtype=np.float32)

        fd_train = construct_feed_dict_dual(
            adj_e, adj_s, features, logits_train, train_mask, neg_mask, placeholders)
        fd_train[placeholders['sample_weights']] = sample_w

        _, t_loss, t_acc = sess.run(
            [model.opt_op, model.loss, model.accuracy], feed_dict=fd_train)

        fd_val = construct_feed_dict_dual(
            adj_e, adj_s, features, logits_val, val_mask, val_neg_mask, placeholders)
        fd_val[placeholders['sample_weights']] = val_weights
        v_loss, v_acc = sess.run([model.loss, model.accuracy], feed_dict=fd_val)

        if verbose and (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:4d} | train_loss={t_loss:.4f} acc={t_acc:.4f} | "
                  f"val_loss={v_loss:.4f} acc={v_acc:.4f} | {time.time()-t0:.1f}s")

        if early_stop.step(v_loss, epoch):
            print(f"  Early stopping at epoch {epoch + 1} "
                  f"(best: {early_stop.best_epoch + 1})")
            break

    early_stop.restore_best()

    fd_test = construct_feed_dict_dual(
        adj_e, adj_s, features, logits_test, test_mask, test_neg_mask, placeholders)
    fd_test[placeholders['sample_weights']] = np.ones((n_gene * n_gene, 1), dtype=np.float32)
    raw_logits = sess.run(model.outputs, feed_dict=fd_test)

    raw_logits = np.array(raw_logits)[:, 0].reshape((n_gene, n_gene))
    probs = 1 / (1 + np.exp(-raw_logits))

    if output_exclude_mode == 'train_val':
        known_positive = logits_train.reshape((n_gene, n_gene))
        known_positive += logits_val.reshape((n_gene, n_gene))
    elif output_exclude_mode == 'all_known':
        known_positive = AM.astype(np.float32).copy()
    else:
        raise ValueError(
            "output_exclude_mode must be 'train_val' or 'all_known', "
            f"got {output_exclude_mode!r}")

    rows, cols, weights, logits_list, is_tf_list = [], [], [], [], []

    for i in range(n_gene):
        if gene_names[i] not in TF:
            continue
        for j in range(n_gene):
            if i == j or known_positive[i, j] != 0:
                continue
            rows.append(gene_names[i])
            cols.append(gene_names[j])
            weights.append(probs[i, j])
            logits_list.append(raw_logits[i, j])
            is_tf_list.append(True)

    results = pd.DataFrame({
        'Gene1': rows,
        'Gene2': cols,
        'EdgeWeight': weights,
        'RawLogit': logits_list,
        'is_known_TF': is_tf_list,
    })

    dirs, corrs = infer_direction(adj_expr_raw, gene_names, results)
    results['Direction'] = dirs
    results['ExprCorrelation'] = corrs
    results = results.sort_values('EdgeWeight', ascending=False)
    results.to_csv(result_path, header=True, index=False)

    print(f"\n  Prediction summary (TF -> Target only):")
    print(f"    Total predictions: {len(results)}")
    print(f"    Source TFs:        {results['Gene1'].nunique()}")
    print(f"    Neg sampling:      {neg_strategy}")
    if neg_pool is not None:
        print(f"    Mechanism:         correlation-aware (sampling + tiered loss weights)")

    early_stop.cleanup()
    sess.close()
    return results


def cross_validate(config, adj_expr, adj_sp, features, labels, AM,
                   gene_names, TF, output_path, dataset,
                   n_folds=3, adj_expr_raw=None, edge_folds=None):
    """Run edge-level k-fold cross-validation and aggregate out-of-fold predictions."""
    seed = config.get('seed', 123)
    np.random.seed(seed)

    if adj_expr_raw is None:
        adj_expr_raw = adj_expr.copy()

    always_train = []
    if edge_folds:
        label_fold = np.array(
            [int(edge_folds.get(
                (gene_names[int(r[0])], gene_names[int(r[1])]), -1)) for r in labels],
            dtype=int)
        fold_ids = sorted({int(f) for f in label_fold if f >= 0})
        folds = [np.where(label_fold == fid)[0].tolist() for fid in fold_ids]
        always_train = np.where(label_fold < 0)[0].tolist()
        n_folds = len(folds)
        print(f"  CV split: edge-level (shared {n_folds}-fold split"
              + (f", {len(always_train)} edges outside fold file assigned to train" if always_train else "")
              + ")")
    else:
        indices = np.random.permutation(labels.shape[0]).tolist()
        folds = div_list(indices, n_folds)
        print(f"  CV split: edge-level (random seed={seed}, {n_folds} folds)")
    fold_results = []

    for i in range(n_folds):
        print(f"\n{'='*60}")
        print(f"  Fold {i+1}/{n_folds}")
        print(f"{'='*60}")

        test_arr = folds[i]
        train_val = [idx for j, fold in enumerate(folds) if j != i for idx in fold]
        train_val = train_val + always_train
        np.random.shuffle(train_val)
        val_size = len(train_val) // 5
        val_arr = train_val[:val_size]
        train_arr = train_val[val_size:]

        result_path = os.path.join(output_path, f"pred_fold{i}_{dataset}.csv")

        fold_pred = train_improved(
            config, adj_expr.copy(), adj_sp.copy(), features,
            labels.copy(), AM, gene_names, TF, result_path,
            train_indices=train_arr, val_indices=val_arr,
            test_indices=test_arr, adj_expr_raw=adj_expr_raw)
        fold_results.append(fold_pred)

    all_preds = pd.concat(fold_results, ignore_index=True)
    group_cols = ['Gene1', 'Gene2']

    agg_dict = {}
    for c in ['EdgeWeight', 'RawLogit', 'ExprCorrelation']:
        if c in all_preds.columns:
            agg_dict[c] = 'mean'

    if 'is_known_TF' in all_preds.columns:
        agg_dict['is_known_TF'] = 'first'

    if 'Direction' in all_preds.columns:
        agg_dict['Direction'] = lambda x: x.mode()[0] if len(x.mode()) > 0 else 'unknown'

    output = all_preds.groupby(group_cols, as_index=False).agg(agg_dict)
    output = output.sort_values('EdgeWeight', ascending=False)

    print(f"\nAggregated {len(all_preds)} fold predictions -> {len(output)} unique edges")

    if 'is_known_TF' in output.columns:
        n_tf = output['is_known_TF'].sum()
        print(f"  From known TFs: {n_tf}, From non-TF: {len(output) - n_tf}")

    return output


train = train_improved
