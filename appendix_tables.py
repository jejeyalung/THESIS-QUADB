"""
Builds the appendix values that live in your repo's results/ and data/ folders.
Run from the repo root:  python appendix_tables.py
Prints Tables F2-F5 and one example review per category (Appendix A),
and saves Figures G1, G2, G3 to results/appendix/.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

R = "results"
OUT = f"{R}/appendix"
os.makedirs(OUT, exist_ok=True)

S1 = {"XLM-R": "xlm-roberta-base", "mBERT": "bert-base-multilingual-uncased",
      "VADER": "vader", "Polyglot": "polyglot"}
S2 = {"XLM-R": "xlm-roberta-base", "mBERT": "bert-base-multilingual-uncased"}
CATS = ["def", "dam", "perf", "pmq", "lst", "var", "mi", "auth", "pss", "del", "pack", "val"]


def fold_table(files, metrics, title):
    print(f"\n{title}")
    print("Metric | Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean | SD")
    for metric in metrics:
        for name, tag in files.items():
            d = pd.read_csv(f"{R}/{tag}_folds.csv").sort_values("fold")
            v = d[metric].to_numpy()
            cells = " | ".join(f"{x:.4f}" for x in v)
            print(f"{metric} | {name} | {cells} | {v.mean():.4f} | {v.std(ddof=1):.4f}")


# ---- Appendix F ----
fold_table({k: f"stage1_{v}" for k, v in S1.items()},
           ["macro_f1", "accuracy", "weighted_f1"], "TABLES F2-F4: Stage 1 per fold")
fold_table({k: f"stage2_{v}" for k, v in S2.items()},
           ["macro_f1", "subset_accuracy", "micro_f1", "weighted_f1", "hamming_loss"],
           "TABLE F5: Stage 2 per fold")

# ---- Appendix A: one example per category (single-label, 8-25 words) ----
df = pd.read_csv("data/SentiTaglish_ProductsAndServices_Dissatisfaction_Classification.csv")
if "review" not in df.columns and "a" in df.columns:
    df = df.rename(columns={"a": "review"})
df["n_labels"] = df[CATS].sum(axis=1)
df["n_words"] = df["review"].astype(str).str.split().str.len()
print("\nTABLE A2: example review per category")
for c in CATS:
    pool = df[(df[c] == 1) & (df["n_labels"] == 1) & df["n_words"].between(8, 25)]
    if pool.empty:
        pool = df[(df[c] == 1) & df["n_words"].between(8, 30)]
    if pool.empty:
        print(f"{c} | (no example found)")
        continue
    print(f"{c} | {pool.sample(1, random_state=42)['review'].iloc[0]}")

# ---- Appendix G: Figures G1 and G2 (Stage 2 per-category, split in two) ----
conf = pd.read_csv(f"{R}/stage2_xlm-roberta-base_test_confusion.csv").set_index("category")
for fig_no, group in [("G1", CATS[:6]), ("G2", CATS[6:])]:
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.5))
    for ax, c in zip(axes.ravel(), group):
        r = conf.loc[c]
        m = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ConfusionMatrixDisplay(m, display_labels=["no", "yes"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(c, fontsize=14)
        for t in ax.texts:
            t.set_fontsize(14)
    fig.tight_layout()
    fig.savefig(f"{OUT}/figure_{fig_no}.png", dpi=300)
    plt.close(fig)

# ---- Appendix G: Figure G3 (Stage 1 mBERT confusion matrix) ----
LABELS = ["negative", "neutral", "positive", "mixed"]
p = pd.read_csv(f"{R}/stage1_bert-base-multilingual-uncased_test_predictions.csv")
cm = confusion_matrix(p["sentiment_label"], p["pred_label"], labels=LABELS)
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, cmap="Blues", values_format="d")
fig.tight_layout()
fig.savefig(f"{OUT}/figure_G3.png", dpi=300)
plt.close(fig)

print(f"\nSaved figure_G1.png, figure_G2.png, figure_G3.png to {OUT}/")