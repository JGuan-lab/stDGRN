#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Unified candidate-grid evaluation script for stDGRN predictions (AUROC, AUPR, AUPR ratio, EPR)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent


def load_tf_set(tf_path: Path, genes: list[str]) -> list[str]:
    """Intersect dataset genes with an external TF list (case-insensitive, preserving gene casing)."""
    tf_df = pd.read_csv(tf_path)
    tf_col = "TF" if "TF" in tf_df.columns else tf_df.columns[0]
    tf_upper = {str(t).strip().upper() for t in tf_df[tf_col].dropna()}
    return sorted(g for g in genes if str(g).upper() in tf_upper)


def load_pairs(path: Path, genes_set: set[str]) -> pd.DataFrame:
    """Load predicted edges (Gene1, Gene2, EdgeWeight), filtering self-loops/NaNs and taking max per pair."""
    d = pd.read_csv(path, dtype={"Gene1": str, "Gene2": str})
    if "EdgeWeight" not in d.columns:
        d = d.rename(columns={d.columns[2]: "EdgeWeight"})
    d = d[["Gene1", "Gene2", "EdgeWeight"]].copy()
    d["EdgeWeight"] = pd.to_numeric(d["EdgeWeight"], errors="coerce")
    d = d.dropna(subset=["EdgeWeight"])
    d = d[d["Gene1"] != d["Gene2"]]
    d = d[d["Gene1"].isin(genes_set) & d["Gene2"].isin(genes_set)]
    if d.empty:
        return d
    return d.groupby(["Gene1", "Gene2"], as_index=False)["EdgeWeight"].max()


def main():
    ap = argparse.ArgumentParser(
        description="Evaluate stDGRN predictions on the unified TF-to-gene candidate grid (AUC/AUPR/AUPR ratio/EPR)")
    ap.add_argument("-p", "--pred_file", type=str,
                    default=str(ROOT / "Output" / "CV_predictions_Dataset11.csv"),
                    help="Path to prediction CSV (Gene1, Gene2, EdgeWeight)")
    ap.add_argument("-n", "--network", type=str,
                    default=str(ROOT / "Datasets" / "Real" / "TFs+500" / "STRING" / "Dataset11" / "Dataset11-network.csv"),
                    help="Path to reference ground-truth network CSV")
    ap.add_argument("--tf-list", type=str, default=str(ROOT / "TF_lists" / "human-tfs.csv"),
                    help="Path to TF list CSV (human default; use ./TF_lists/mouse-tfs.csv for mouse)")
    ap.add_argument("--expression", type=str, default=None,
                    help="Path to expression matrix CSV (auto-inferred from -n directory as <dataset>-ExpressionData.csv)")
    args = ap.parse_args()

    pred_path = Path(args.pred_file)
    net_path = Path(args.network)
    tf_path = Path(args.tf_list)
    for p in (pred_path, net_path, tf_path):
        if not p.exists():
            raise FileNotFoundError(p)

    dataset = net_path.stem.replace("-network", "")
    expr_path = (Path(args.expression) if args.expression
                 else net_path.parent / f"{dataset}-ExpressionData.csv")
    if not expr_path.exists():
        raise FileNotFoundError(f"Expression matrix not found: {expr_path} (specify via --expression)")

    genes = pd.read_csv(expr_path, index_col=0).index.astype(str).tolist()
    G = len(genes)
    gidx = {g: i for i, g in enumerate(genes)}
    genes_set = set(genes)

    tf_names = load_tf_set(tf_path, genes)
    if not tf_names:
        raise ValueError(f"Empty intersection between TF list and expression genes; check species/TF list: {tf_path}")
    tf_set = set(tf_names)
    tf_idx = np.array([gidx[t] for t in tf_names], dtype=np.int64)
    T = len(tf_idx)

    # Full candidate grid: {(t, g) : t in TFs, g in all genes, t != g}
    allg = np.arange(G, dtype=np.int64)
    tf_col = np.repeat(tf_idx, G)
    g_col = np.tile(allg, T)
    keep = tf_col != g_col
    grid_codes = (tf_col * G + g_col)[keep]
    n_total = int(grid_codes.size)

    gold = pd.read_csv(net_path, dtype=str)
    gold = gold[gold["Gene1"] != gold["Gene2"]]
    gold = gold[gold["Gene1"].isin(tf_set) & gold["Gene2"].isin(genes_set)]
    label_full = np.zeros(G * G, dtype=np.int8)
    if not gold.empty:
        gcodes = gold["Gene1"].map(gidx).to_numpy() * G + gold["Gene2"].map(gidx).to_numpy()
        label_full[gcodes] = 1
    labels = label_full[grid_codes]
    n_pos = int(labels.sum())
    if not (0 < n_pos < n_total):
        raise ValueError(f"Invalid positive edge count in candidate grid (n_pos={n_pos}, n_total={n_total})")

    d = load_pairs(pred_path, genes_set)
    extra_tfs = sorted(set(d["Gene1"]) - tf_set) if not d.empty else []
    score_full = np.full(G * G, np.nan, dtype=np.float64)
    if not d.empty:
        c = d["Gene1"].map(gidx).to_numpy() * G + d["Gene2"].map(gidx).to_numpy()
        score_full[c] = d["EdgeWeight"].to_numpy()
    s = score_full[grid_codes]
    n_pred = int(np.isfinite(s).sum())
    fill = float(np.nanmin(s)) if n_pred > 0 else 0.0
    pos_covered = int(np.isfinite(s[labels == 1]).sum())
    s = np.where(np.isfinite(s), s, fill)

    density = n_pos / n_total
    auc = float(roc_auc_score(labels, s))
    aupr = float(average_precision_score(labels, s))
    aupr_ratio = aupr / density
    top = np.argsort(-s, kind="mergesort")[:n_pos]
    epr = (int(labels[top].sum()) / n_pos) / density

    print("=" * 70)
    print(f"  Unified Candidate-Grid Evaluation: {dataset}")
    print("=" * 70)
    print(f"  Predictions : {pred_path.name}")
    print(f"  Reference   : {net_path.name}")
    print(f"  TF list     : {tf_path.name}")
    print(f"  Expression  : {expr_path.name}  ({G} genes)")
    print(f"  Grid size   : {T} TFs x {G} genes - self-loops = {n_total} pairs")
    print(f"  Positives   : {n_pos} (label=1) | Negatives: {n_total - n_pos}")
    print(f"  Coverage    : {n_pred} scored, {n_total - n_pred} filled with min score ({fill:.4g})")
    print(f"  Positive edges covered: {pos_covered}/{n_pos}", end="")
    if pos_covered < n_pos:
        print(f"  [WARN: {n_pos - pos_covered} reference edges missing from predictions -> filled with min score; "
              f"ensure CV_predictions_*.csv is used rather than Inferred_result_*.csv]")
    else:
        print()
    if extra_tfs:
        print(f"  [Check] {len(extra_tfs)} Gene1 entries outside TF set (ignored): "
              f"{extra_tfs[:5]} -- verify species/TF list alignment")
    print("-" * 70)
    print(f"  AUC        : {auc:.4f}")
    print(f"  AUPR       : {aupr:.4f}")
    print(f"  AUPR ratio : {aupr_ratio:.4f}   (random=1)")
    print(f"  EPR        : {epr:.4f}   (random=1)")
    print("=" * 70)


if __name__ == "__main__":
    main()
