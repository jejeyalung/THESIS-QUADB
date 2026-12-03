"""
SentiTaglish+ - CLI tool

An enhanced program building on ccosme's SentiTaglish sentiment work - takes
a CSV of raw customer reviews (just needs a 'review' column, no labels) and
produces sentiment + dissatisfaction-category predictions for each one.

Pipeline:
  1. Clean text (same preprocessing used during training - see preprocess.py)
  2. Stage 1 model predicts sentiment: negative / neutral / positive / mixed
  3. For reviews predicted negative, Stage 2 model predicts which of 12
     dissatisfaction categories apply (a review can have more than one)
  4. Writes an output CSV containing only the reviews predicted negative
     (with their dissatisfaction categories), plus a console summary
     with the processing time of each stage

Usage (from the repo root):
    python src/sentitaglishplus.py --input reviews.csv --output results.csv

Requires the trained models saved by the training notebooks:
    models/stage1_xlm-roberta-base_final/
    models/stage2_xlm-roberta-base_final/
"""

BANNER = r"""
 ____             _   _ _____           _ _     _
/ ___|  ___ _ __ | |_(_)_   _|_ _  __ _| (_)___| |__    _
\___ \ / _ \ '_ \| __| | | |/ _` |/ _` | | / __| '_ \ _| |_
 ___) |  __/ | | | |_| | | | (_| | (_| | | \__ \ | | |_   _|
|____/ \___|_| |_|\__|_| |_|\__,_|\__, |_|_|___/_| |_| |_|
                                  |___/
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import clean_text

STAGE1_MODEL_DIR = "models/stage1_xlm-roberta-base_final"
STAGE2_MODEL_DIR = "models/stage2_xlm-roberta-base_final"

STAGE1_LABELS = ["negative", "neutral", "positive", "mixed"]
CATEGORY_COLUMNS = ["def", "dam", "perf", "pmq", "lst", "var", "mi",
                    "auth", "pss", "del", "pack", "val"]
THRESHOLD = 0.5   # same fixed decision threshold as the Stage 2 notebooks

# Categories known to be unreliable due to limited training data. Flagged
# in output rather than silently presented as equally trustworthy.
LOW_CONFIDENCE_CATEGORIES = {"auth"}

MAX_LENGTH = 128
BATCH_SIZE = 16


def load_model(model_dir: str, device: str):
    if not Path(model_dir).exists():
        raise FileNotFoundError(
            f"Model directory not found: {model_dir}\n"
            f"Run the training notebooks first; they save the final models here."
        )
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()
    return tokenizer, model


def stage1_label_names(model) -> list:
    """Use the label names saved in the model config if they are the four sentiment
    names; otherwise fall back to the fixed order used in training."""
    id2label = model.config.id2label
    names = [str(id2label[k]).lower() for k in range(len(id2label))]
    return names if sorted(names) == sorted(STAGE1_LABELS) else STAGE1_LABELS


def predict_stage1(reviews_clean: list, tokenizer, model, device: str) -> list:
    """Returns a list of predicted sentiment label strings."""
    labels = stage1_label_names(model)
    predictions = []
    with torch.no_grad():
        for start in range(0, len(reviews_clean), BATCH_SIZE):
            batch = reviews_clean[start:start + BATCH_SIZE]
            inputs = tokenizer(
                batch, truncation=True, padding="max_length",
                max_length=MAX_LENGTH, return_tensors="pt"
            ).to(device)
            logits = model(**inputs).logits
            pred_ids = torch.argmax(logits, dim=-1).cpu().numpy()
            predictions.extend(labels[p] for p in pred_ids)
    return predictions


def predict_stage2(reviews_clean: list, tokenizer, model, device: str) -> list:
    """Returns a list of dicts, one per review, mapping category -> 0/1."""
    results = []
    with torch.no_grad():
        for start in range(0, len(reviews_clean), BATCH_SIZE):
            batch = reviews_clean[start:start + BATCH_SIZE]
            inputs = tokenizer(
                batch, truncation=True, padding="max_length",
                max_length=MAX_LENGTH, return_tensors="pt"
            ).to(device)
            probs = torch.sigmoid(model(**inputs).logits).cpu().numpy()
            for row_probs in probs:
                results.append({cat: int(row_probs[j] >= THRESHOLD)
                                for j, cat in enumerate(CATEGORY_COLUMNS)})
    return results


def print_summary(df: pd.DataFrame, timing: dict, device_name: str):
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)

    print("\nSentiment breakdown:")
    counts = df["predicted_sentiment"].value_counts()
    for label, count in counts.items():
        pct = 100 * count / len(df)
        print(f"  {label:10s}: {count:5d} ({pct:.1f}%)")

    negative_df = df[df["predicted_sentiment"] == "negative"]
    if len(negative_df) == 0:
        print("\nNo negative reviews found - no dissatisfaction breakdown to show.")
    else:
        print(f"\nDissatisfaction categories among {len(negative_df)} negative reviews:")
        cat_counts = []
        for cat in CATEGORY_COLUMNS:
            count = int(negative_df[cat].sum())
            pct = 100 * count / len(negative_df)
            flag = "  [LOW CONFIDENCE - limited training data]" if cat in LOW_CONFIDENCE_CATEGORIES else ""
            cat_counts.append((cat, count, pct, flag))
        cat_counts.sort(key=lambda x: -x[1])
        for cat, count, pct, flag in cat_counts:
            print(f"  {cat:6s}: {count:5d} ({pct:.1f}%){flag}")

    n_all, n_neg = len(df), len(negative_df)
    print(f"\nProcessing time ({device_name}):")
    print(f"  Model loading           : {timing['load']:.2f} s")
    print(f"  Stage 1 ({n_all} reviews) : {timing['stage1']:.2f} s "
          f"({1000 * timing['stage1'] / n_all:.1f} ms per review)")
    if n_neg:
        print(f"  Stage 2 ({n_neg} reviews) : {timing['stage2']:.2f} s "
              f"({1000 * timing['stage2'] / n_neg:.1f} ms per review)")
    total = timing["stage1"] + timing["stage2"]
    print(f"  Total inference         : {total:.2f} s ({1000 * total / n_all:.1f} ms per input review)")


def main():
    print(BANNER)
    parser = argparse.ArgumentParser(description="Analyze Taglish product reviews for sentiment and dissatisfaction reasons.")
    parser.add_argument("--input", required=True, help="Path to input CSV with a 'review' column")
    parser.add_argument("--output", required=True, help="Path to write the output CSV")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = "GPU" if device == "cuda" else "CPU"
    print(f"Using device: {device}")

    print(f"\nLoading input from {args.input} ...")
    df = pd.read_csv(args.input)
    if "review" not in df.columns:
        raise KeyError(f"Expected a 'review' column. Found: {list(df.columns)}")

    print(f"Loaded {len(df)} reviews")
    df["review_clean"] = df["review"].apply(clean_text)
    before = len(df)
    df = df[df["review_clean"] != ""].reset_index(drop=True)
    if before != len(df):
        print(f"Dropped {before - len(df)} rows that were empty after cleaning")

    timing = {"load": 0.0, "stage1": 0.0, "stage2": 0.0}

    print("\nLoading Stage 1 (sentiment) model...")
    t = time.perf_counter()
    tok1, model1 = load_model(STAGE1_MODEL_DIR, device)
    timing["load"] += time.perf_counter() - t

    print("Running sentiment predictions...")
    t = time.perf_counter()
    df["predicted_sentiment"] = predict_stage1(df["review_clean"].tolist(), tok1, model1, device)
    timing["stage1"] = time.perf_counter() - t

    print("\nLoading Stage 2 (dissatisfaction) model...")
    t = time.perf_counter()
    tok2, model2 = load_model(STAGE2_MODEL_DIR, device)
    timing["load"] += time.perf_counter() - t

    for cat in CATEGORY_COLUMNS:
        df[cat] = pd.Series(pd.NA, index=df.index, dtype="Int64")

    negative_indices = df[df["predicted_sentiment"] == "negative"].index.tolist()
    if negative_indices:
        print(f"Running dissatisfaction predictions on {len(negative_indices)} negative reviews...")
        t = time.perf_counter()
        stage2_results = predict_stage2(df.loc[negative_indices, "review_clean"].tolist(), tok2, model2, device)
        timing["stage2"] = time.perf_counter() - t
        for idx, result in zip(negative_indices, stage2_results):
            for cat, val in result.items():
                df.at[idx, cat] = val
    else:
        print("No negative reviews found, skipping Stage 2.")

    output_cols = ["review", "predicted_sentiment"] + CATEGORY_COLUMNS
    negative_only = df[df["predicted_sentiment"] == "negative"]
    negative_only[output_cols].to_csv(args.output, index=False)
    print(f"\nSaved {len(negative_only)} negative reviews (of {len(df)} total) to {args.output}")

    print_summary(df, timing, device_name)


if __name__ == "__main__":
    main()