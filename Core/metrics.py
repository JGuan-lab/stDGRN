"""Loss functions and evaluation metrics for stDGRN."""

import tensorflow.compat.v1 as tf
import numpy as np


def masked_loss(preds, labels, mask, negative_mask, pos_weight=10.0):
    """Weighted binary cross-entropy loss over masked positive and negative edges."""
    preds = tf.cast(preds, tf.float32)
    labels = tf.cast(labels, tf.float32)
    full_mask = tf.cast(mask + negative_mask, tf.float32)

    bce = tf.nn.weighted_cross_entropy_with_logits(
        targets=labels, logits=preds, pos_weight=pos_weight)
    bce *= full_mask
    return tf.reduce_sum(bce) / (tf.reduce_sum(full_mask) + 1e-8)


def masked_loss_pu(preds, labels, mask, negative_mask,
                   sample_weights, pos_weight=1.0):
    """Positive-unlabeled (PU) weighted binary cross-entropy loss normalized by sample count."""
    preds = tf.cast(preds, tf.float32)
    labels = tf.cast(labels, tf.float32)
    positive_mask = tf.cast(mask, tf.float32)
    neg_mask = tf.cast(negative_mask, tf.float32)
    sample_weights = tf.cast(sample_weights, tf.float32)

    bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=labels, logits=preds)
    pos_loss = bce * positive_mask * pos_weight
    neg_loss = bce * neg_mask * sample_weights

    total_loss = pos_loss + neg_loss
    n_samples = tf.reduce_sum(positive_mask) + tf.reduce_sum(neg_mask)
    return tf.reduce_sum(total_loss) / (n_samples + 1e-8)


def masked_accuracy(preds, labels, mask, negative_mask):
    """Binary classification accuracy over masked positive and negative edges."""
    preds = tf.cast(preds, tf.float32)
    labels = tf.cast(labels, tf.float32)

    full_mask = tf.cast(mask + negative_mask, tf.bool)
    full_mask = tf.reshape(full_mask, [-1])

    preds_valid = tf.boolean_mask(tf.reshape(preds, [-1]), full_mask)
    labels_valid = tf.boolean_mask(tf.reshape(labels, [-1]), full_mask)

    pred_binary = tf.cast(tf.greater_equal(tf.sigmoid(preds_valid), 0.5), tf.float32)
    return tf.reduce_mean(tf.cast(tf.equal(pred_binary, labels_valid), tf.float32))


def compute_metrics_numpy(y_true, y_pred_prob, threshold=0.5):
    """Compute classification and ranking metrics (AUROC, AUPRC, F1, etc.)."""
    from sklearn.metrics import (
        roc_auc_score, average_precision_score,
        precision_score, recall_score, f1_score, accuracy_score
    )

    y_pred = (np.asarray(y_pred_prob) >= threshold).astype(int)
    y_true = np.asarray(y_true)

    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
    }

    try:
        metrics['auroc'] = roc_auc_score(y_true, y_pred_prob)
    except ValueError:
        metrics['auroc'] = 0.5

    try:
        metrics['auprc'] = average_precision_score(y_true, y_pred_prob)
    except ValueError:
        metrics['auprc'] = 0.0

    return metrics


def early_precision_at_k(y_true, y_pred_prob, k_list=(50, 100, 200, 500)):
    """Compute Early Precision @ k."""
    order = np.argsort(y_pred_prob)[::-1]
    y_sorted = np.asarray(y_true)[order]
    return {
        f'EP@{k}': np.sum(y_sorted[:min(k, len(y_sorted))]) / min(k, len(y_sorted))
        for k in k_list
    }
