"""
Routing analysis: Stage 2 with gold routing vs. Stage 2 behind Stage 1 (the full cascade).

Test set = the Stage 1 held-out reviews whose TRUE sentiment is negative (the Stage 2 test set).
  - Gold routing : every true-negative review reaches Stage 2 (= the Stage 2 test result).
  - Cascade      : only reviews that Stage 1 PREDICTS as negative reach Stage 2. Reviews that
                   Stage 1 misses get no dissatisfaction labels (all 12 = 0).
Reviews that Stage 1 wrongly routes as negative (true label not negative) have no dissatisfaction
labels, so they are counted and reported separately rather than scored.

Usage (from the repo root):
  python routing_analysis.py                                      # XLM-R
  python routing_analysis.py --tag bert-base-multilingual-uncased # mBERT
  python routing_analysis.py --results-dir results_before_adjudication   # sanity check on old run
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, hamming_loss, precision_score, recall_score

CATS = ["def", "dam", "perf", "pmq", "lst", "var", "mi", "auth", "pss", "del", "pack", "val"]
NEGATIVE_CODE = 1
NEGATIVE_NAMES = {"negative", "neg", "1"}


def is_negative(series):
    """Works whether Stage 1 labels are stored as codes (1) or names ('negative')."""
    if pd.api.types.is_numeric_dtype(series):
        return series == NEGATIVE_CODE
    return series.astype(str).str.strip().str.lower().isin(NEGATIVE_NAMES)


def scores(y, p):
    s = {"subset_accuracy": accuracy_score(y, p), "hamming_loss": hamming_loss(y, p)}
    for avg in ["macro", "micro", "weighted"]:
        s[f"{avg}_f1"] = f1_score(y, p, average=avg, zero_division=0)
        s[f"{avg}_precision"] = precision_score(y, p, average=avg, zero_division=0)
        s[f"{avg}_recall"] = recall_score(y, p, average=avg, zero_division=0)
    f1 = f1_score(y, p, average=None, zero_division=0)
    s.update({f"f1_{c}": f1[i] for i, c in enumerate(CATS)})
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="xlm-roberta-base")
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()
    r = args.results_dir

    s1 = pd.read_csv(os.path.join(r, f"stage1_{args.tag}_test_predictions.csv"))
    s2 = pd.read_csv(os.path.join(r, f"stage2_{args.tag}_test_predictions.csv"))
    if "row_id" not in s1.columns or "pred_label" not in s1.columns:
        raise KeyError(f"Stage 1 file needs row_id and pred_label. Found: {list(s1.columns)}")

    s1["routed"] = is_negative(s1["pred_label"])
    df = s2.merge(s1[["row_id", "routed"]], left_on="stage1_row_id", right_on="row_id", how="left")
    if df["routed"].isna().any():
        raise ValueError(f"{df['routed'].isna().sum()} Stage 2 test reviews have no Stage 1 prediction.")
    df["routed"] = df["routed"].astype(bool)

    y = df[[f"true_{c}" for c in CATS]].values.astype(int)
    p_gold = df[[f"pred_{c}" for c in CATS]].values.astype(int)
    p_casc = p_gold * df["routed"].values[:, None]

    gold, casc = scores(y, p_gold), scores(y, p_casc)
    n, n_routed = len(df), int(df["routed"].sum())

    # Non-negative reviews Stage 1 wrongly sent to Stage 2 (reported, not scored)
    true_col = next((c for c in ["true_label", "label", "sentiment", "y_true"] if c in s1.columns), None)
    n_false_routes = int((s1["routed"] & ~is_negative(s1[true_col])).sum()) if true_col else None

    print(f"Model: {args.tag}  (results dir: {r})")
    print(f"True-negative test reviews: {n}")
    print(f"Routed to Stage 2 by Stage 1: {n_routed} ({100 * n_routed / n:.1f}%)")
    print(f"Missed by Stage 1 (get no labels): {n - n_routed} ({100 * (n - n_routed) / n:.1f}%)")
    if n_false_routes is not None:
        print(f"Non-negative reviews wrongly routed to Stage 2 (not scored): {n_false_routes}")

    main_cols = ["macro_f1", "micro_f1", "weighted_f1", "subset_accuracy", "hamming_loss",
                 "macro_precision", "macro_recall", "micro_precision", "micro_recall"]
    table = pd.DataFrame({"gold_routing": gold, "cascade": casc})
    table["change"] = table["cascade"] - table["gold_routing"]
    print("\nOverall:")
    print(table.loc[main_cols].round(4).to_string())
    print("\nPer-category F1:")
    print(table.loc[[f"f1_{c}" for c in CATS]].round(4).to_string())

    out = os.path.join(r, f"stage2_{args.tag}_routing.csv")
    table.assign(n_test=n, n_routed=n_routed).to_csv(out)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
