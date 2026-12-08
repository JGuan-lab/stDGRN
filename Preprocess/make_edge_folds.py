#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate shared k-fold edge-level cross-validation splits (<dataset>_edge_folds.csv) for stDGRN."""
from __future__ import annotations

import argparse
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Datasets" / "Real" / "TFs+500" / "Non-Specific"


def gold_edges(expr_path: Path, gold_path: Path, tf_path: Path) -> pd.DataFrame:
    """Filter reference edges to non-self-loop TF-outgoing pairs present in the expression matrix."""
    genes = set(pd.read_csv(expr_path, index_col=0).index.astype(str))
    tf_df = pd.read_csv(tf_path)
    tf_col = "TF" if "TF" in tf_df.columns else tf_df.columns[0]
    tf_upper = {str(t).strip().upper() for t in tf_df[tf_col].dropna()}

    gold = pd.read_csv(gold_path, dtype=str)
    gold = gold[gold["Gene1"] != gold["Gene2"]]
    gold = gold[gold["Gene1"].isin(genes) & gold["Gene2"].isin(genes)]
    gold = gold[gold["Gene1"].str.upper().isin(tf_upper)]
    gold = gold.drop_duplicates(subset=["Gene1", "Gene2"])
    return gold[["Gene1", "Gene2"]].reset_index(drop=True)


def make_edge_folds(edges: pd.DataFrame, k: int, seed: int) -> np.ndarray:
    """Randomly shuffle edges and split evenly into k folds."""
    n = len(edges)
    rng = np.random.RandomState(seed)
    order = rng.permutation(n)
    fold = np.empty(n, dtype=int)
    for f, idx_chunk in enumerate(np.array_split(order, k)):
        fold[idx_chunk] = f
    return fold


def discover(data_root: Path) -> list[Path]:
    out = []
    if not data_root.is_dir():
        return out
    for d in data_root.iterdir():
        if not d.is_dir():
            continue
        ds = d.name
        if (d / f"{ds}-ExpressionData.csv").exists() and \
           (d / f"{ds}-network.csv").exists():
            out.append(d)

    def _sort_key(p: Path):
        m = re.search(r"\d+", p.name)
        return (int(m.group()) if m else 10**9, p.name)

    return sorted(out, key=_sort_key)


def resolve_dataset_dir(token: str, data_root: Path) -> Path:
    p = Path(token)
    if p.is_dir():
        return p
    if (data_root / token).is_dir():
        return data_root / token
    if token.isdigit():
        return data_root / f"Dataset{token}"
    return data_root / token


def main():
    ap = argparse.ArgumentParser(description="Generate shared k-fold edge-level splits for stDGRN")
    ap.add_argument("--data-dir", type=str, default=str(DATA),
                    help="Parent directory containing dataset folders (default: ./Datasets/Real/TFs+500/Non-Specific)")
    ap.add_argument("-d", "--datasets", nargs="*", default=None,
                    help="Dataset folder names, indices (e.g., 1 -> Dataset1), or full paths; omit to auto-discover under --data-dir")
    ap.add_argument("--tf-list", default=str(ROOT / "TF_lists" / "human-tfs.csv"),
                    help="Path to external TF list (human default; use ./TF_lists/mouse-tfs.csv for mouse)")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true",
                    help="Overwrite existing edge fold files (default: skip)")
    args = ap.parse_args()

    tf_path = Path(args.tf_list)
    if not tf_path.exists():
        raise FileNotFoundError(tf_path)

    data_root = Path(args.data_dir)
    dataset_dirs = ([resolve_dataset_dir(t, data_root) for t in args.datasets]
                    if args.datasets else discover(data_root))
    print(f"TF list: {tf_path.name}  folds={args.folds}  seed={args.seed}")
    print(f"Datasets ({len(dataset_dirs)}): {', '.join(d.name for d in dataset_dirs)}\n")

    for ddir in dataset_dirs:
        ds = ddir.name
        expr = ddir / f"{ds}-ExpressionData.csv"
        gold = ddir / f"{ds}-network.csv"
        out = ddir / f"{ds}_edge_folds.csv"
        if not expr.exists() or not gold.exists():
            print(f"  {ds}: SKIP (missing ExpressionData or network)")
            continue
        if out.exists() and not args.overwrite:
            print(f"  {ds}: {out.name} already exists -- skipping (use --overwrite to regenerate)")
            continue

        edges = gold_edges(expr, gold, tf_path)
        if len(edges) < args.folds:
            print(f"  {ds}: SKIP (only {len(edges)} valid edges < folds={args.folds})")
            continue
        edges = edges.copy()
        edges["fold"] = make_edge_folds(edges, args.folds, args.seed)
        edges = edges.sort_values(["fold", "Gene1", "Gene2"]).reset_index(drop=True)
        edges.to_csv(out, index=False)
        sizes = edges["fold"].value_counts().sort_index().to_dict()
        n_tf = edges["Gene1"].nunique()
        print(f"  {ds}: {len(edges)} edges / {n_tf} TFs -> {out.name}  folds={sizes}")


if __name__ == "__main__":
    main()
