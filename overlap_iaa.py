"""
Partial-overlap re-annotation and inter-annotator agreement (IAA) for the Stage 2 labels.

Panel design: the 3,408 negative reviews were split into four batches of 852 (A, B, C, D).
Each member blindly re-labels 30% of ANOTHER member's batch:
    A -> B's batch,  B -> C's,  C -> D's,  D -> A's
Result: ~70% of reviews labeled once, ~30% labeled twice. IAA is computed on the overlap.

Commands
  prepare   picks the 30% overlap (stratified by category) and writes forms_input.xlsx
            (review text only, no labels) for build_forms.gs
  iaa       reads the Google Forms responses, computes IAA, writes adjudication.xlsx
            (only reviews where the two annotators disagree)
  finalize  applies the adjudicated decisions and writes the final labels CSV
            (same columns and row order as the original file)

Usage
  python overlap_iaa.py prepare  --original data/SentiTaglish_ProductsAndServices_Dissatisfaction_Classification.csv
  python overlap_iaa.py iaa      --original <same csv> --responses responses.xlsx
  python overlap_iaa.py finalize --original <same csv> --adjudication annotation_out/adjudication.xlsx

Who labeled which rows: edit BATCHES below if your split was not rows 1-852 = A,
853-1704 = B, 1705-2556 = C, 2557-3408 = D (row numbers in the original CSV, 1-based).
"""
import argparse
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

CATS = ["def", "dam", "perf", "pmq", "lst", "var", "mi", "auth", "pss", "del", "pack", "val"]
BATCHES = {"A": (1, 852), "B": (853, 1704), "C": (1705, 2556), "D": (2557, 3408)}  # 1-based, inclusive
REANNOTATOR = {"B": "A", "C": "B", "D": "C", "A": "D"}  # batch owner -> who re-labels it (A re-labels B's, ...)
OVERLAP_FRACTION = 0.30
FORM_SIZE = 100
SEED = 42
OUT = Path("annotation_out")
ID_RE = re.compile(r"^\[(R\d{4})\]")
ROLE_Q = "Who is answering?"


def rid(row0: int) -> str:
    return f"R{row0 + 1:04d}"


def owner_of(row0: int) -> str:
    for who, (lo, hi) in BATCHES.items():
        if lo - 1 <= row0 <= hi - 1:
            return who
    raise ValueError(f"Row {row0 + 1} is not in any batch; check BATCHES")


def load_original(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    miss = [c for c in ["review"] + CATS if c not in df.columns]
    if miss:
        sys.exit(f"Original file is missing columns: {miss}")
    last = max(hi for _, hi in BATCHES.values())
    if last != len(df):
        sys.exit(f"BATCHES cover {last} rows but the file has {len(df)}. Edit BATCHES at the top of this script.")
    return df


# ------------------------------------------------------------------ prepare
def prepare(original: str) -> None:
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
    df = load_original(original)
    OUT.mkdir(exist_ok=True)
    plan, sheets = [], {}
    for owner, (lo, hi) in BATCHES.items():
        rows = np.arange(lo - 1, hi)
        n_pick = int(round(OVERLAP_FRACTION * len(rows)))
        Y = df.loc[rows, CATS].to_numpy()
        splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=n_pick, random_state=SEED)
        _, pick = next(splitter.split(rows.reshape(-1, 1), Y))
        chosen = rows[pick]
        rng = np.random.default_rng(SEED)
        if len(chosen) > n_pick:  # iterstrat can be off by a few; trim or top up to exactly 30%
            chosen = rng.choice(chosen, size=n_pick, replace=False)
        elif len(chosen) < n_pick:
            extra = rng.choice(np.setdiff1d(rows, chosen), size=n_pick - len(chosen), replace=False)
            chosen = np.concatenate([chosen, extra])
        chosen = np.sort(chosen)
        who = REANNOTATOR[owner]
        for r in chosen:
            plan.append({"review_id": rid(r), "row": int(r), "original_annotator": owner, "second_annotator": who})
        shuffled = np.random.default_rng(SEED).permutation(chosen)
        items = pd.DataFrame({"review_id": [rid(r) for r in shuffled],
                              "review": df.loc[shuffled, "review"].astype(str).to_numpy()})
        for k, start in enumerate(range(0, len(items), FORM_SIZE), 1):
            sheets[f"overlap_{who}_{k}"] = items.iloc[start:start + FORM_SIZE]
    plan = pd.DataFrame(plan)
    plan.to_csv(OUT / "overlap_plan.csv", index=False)
    with pd.ExcelWriter(OUT / "forms_input.xlsx") as xw:
        for name in sorted(sheets):
            sheets[name].to_excel(xw, sheet_name=name, index=False)

    print(f"Overlap: {len(plan)} of {len(df)} reviews ({len(plan) / len(df) * 100:.1f}%) will be labeled twice.")
    for owner in REANNOTATOR:
        sub = plan[plan.original_annotator == owner]
        cats = df.loc[sub.row, CATS].sum()
        print(f"  {REANNOTATOR[owner]} re-labels {len(sub)} of {owner}'s {BATCHES[owner][1] - BATCHES[owner][0] + 1} reviews "
              f"(includes auth={cats['auth']}, del={cats['del']}, pack={cats['pack']})")
    print(f"Wrote {OUT/'forms_input.xlsx'} ({len(sheets)} forms) and {OUT/'overlap_plan.csv'}")


# ------------------------------------------------------------------ agreement measures
def krippendorff_alpha_nominal(data: np.ndarray) -> float:
    """data: coders x units, np.nan = missing. Nominal Krippendorff's alpha."""
    vals = np.unique(data[~np.isnan(data)])
    if len(vals) < 2:
        return float("nan")
    idx = {v: i for i, v in enumerate(vals)}
    o = np.zeros((len(vals), len(vals)))
    for u in range(data.shape[1]):
        col = data[:, u]
        col = col[~np.isnan(col)]
        m = len(col)
        if m < 2:
            continue
        for i in range(m):
            for j in range(m):
                if i != j:
                    o[idx[col[i]], idx[col[j]]] += 1.0 / (m - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    d_o = (o.sum() - np.trace(o)) / n
    d_e = (np.outer(n_c, n_c).sum() - (n_c ** 2).sum()) / (n * (n - 1))
    return float(1 - d_o / d_e) if d_e > 0 else float("nan")


def alpha_two_coders(a: np.ndarray, b: np.ndarray) -> float:
    """Nominal Krippendorff's alpha when every unit has exactly two values (our overlap design).
    Same result as krippendorff_alpha_nominal, but vectorised so it can be bootstrapped."""
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    n = 2 * len(a)
    n1 = a.sum() + b.sum()
    n0 = n - n1
    if n0 == 0 or n1 == 0:
        return float("nan")
    return float(1 - (a != b).sum() * (n - 1) / (n0 * n1))


def kappa_binary(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    po = (a == b).mean()
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


N_BOOT = 1000


def boot_ci(fn, first: np.ndarray, sec: np.ndarray, rows=None):
    """95% percentile bootstrap CI, resampling REVIEWS (all 12 decisions of a review stay together)."""
    rows = np.arange(len(first)) if rows is None else np.asarray(rows)
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(N_BOOT):
        pick = rng.choice(rows, size=len(rows), replace=True)
        v = fn(first[pick], sec[pick])
        if not np.isnan(v):
            vals.append(v)
    if len(vals) < N_BOOT * 0.5:
        return (float("nan"), float("nan"))
    return (round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3))


def fmt_ci(ci) -> str:
    return "n/a" if np.isnan(ci[0]) else f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def gwet_ac1(a: np.ndarray, b: np.ndarray) -> float:
    """Gwet's AC1 for two raters, binary labels (more stable than kappa for rare categories)."""
    pa = float((a == b).mean())
    pi = (a.mean() + b.mean()) / 2
    pe = 2 * pi * (1 - pi)
    return float((pa - pe) / (1 - pe)) if pe < 1 else float("nan")


def kappa(a, b) -> float:
    return float(cohen_kappa_score(a, b)) if len(set(a) | set(b)) > 1 else float("nan")


# ------------------------------------------------------------------ responses
def parse_cell(cell):
    if pd.isna(cell) or str(cell).strip() == "":
        return None
    return {c for c in CATS + ["none"] if re.search(rf"(^|,\s*){c}:", str(cell))}


def read_second_labels(path: str) -> pd.DataFrame:
    """review_id -> (annotator, labels). Latest submission wins."""
    recs = []
    for sheet, d in pd.read_excel(path, sheet_name=None).items():
        if ROLE_Q not in d.columns:
            continue
        qcols = {c: ID_RE.match(str(c)).group(1) for c in d.columns if ID_RE.match(str(c))}
        ts = d.columns[0]
        for _, r in d.iterrows():
            who = str(r[ROLE_Q]).replace("Annotator", "").strip()
            for col, i in qcols.items():
                labs = parse_cell(r[col])
                if labs is not None:
                    recs.append({"review_id": i, "annotator": who, "labels": labs,
                                 "timestamp": pd.to_datetime(r[ts], errors="coerce")})
    if not recs:
        sys.exit("No responses found. Download the RESPONSES spreadsheet as .xlsx (File > Download > Microsoft Excel).")
    x = pd.DataFrame(recs).sort_values("timestamp")
    return x.groupby(["review_id", "annotator"], as_index=False).last()


# ------------------------------------------------------------------ iaa
def iaa(original: str, responses: str) -> None:
    df = load_original(original)
    plan = pd.read_csv(OUT / "overlap_plan.csv")
    second = read_second_labels(responses)

    lines = ["INTER-ANNOTATOR AGREEMENT (overlap subset, computed BEFORE adjudication)", "=" * 78]
    merged = plan.merge(second, left_on=["review_id", "second_annotator"], right_on=["review_id", "annotator"], how="left")
    missing = merged[merged.labels.isna()]
    if len(missing):
        lines.append(f"WARNING: {len(missing)} overlap reviews have no second label yet "
                     f"({missing.second_annotator.value_counts().to_dict()}). They are excluded below.")
        missing[["review_id", "original_annotator", "second_annotator"]].to_csv(OUT / "missing_second_labels.csv", index=False)
    wrong = second[~second.set_index(["review_id", "annotator"]).index.isin(
        plan.set_index(["review_id", "second_annotator"]).index)]
    if len(wrong):
        lines.append(f"WARNING: {len(wrong)} answers came from someone not assigned to that review (wrong name picked?). Ignored.")
    merged = merged[merged.labels.notna()].reset_index(drop=True)
    bad_none = merged[merged.labels.map(lambda s: "none" in s and len(s) > 1)]
    if len(bad_none):
        lines.append(f"WARNING: 'none' ticked together with a category on {len(bad_none)} reviews: "
                     f"{bad_none.review_id.head(10).tolist()}. Treated as the ticked categories.")

    first = df.loc[merged.row, CATS].to_numpy()
    sec = np.array([[int(c in s) for c in CATS] for s in merged.labels])
    lines.append(f"Overlap reviews with both labels: {len(merged)} "
                 f"({len(merged) / len(df) * 100:.1f}% of {len(df)}), {first.size} category decisions")

    # 1) Krippendorff's alpha: 4 coders, each overlap review labeled by exactly 2 (rest missing)
    coders = list(BATCHES)
    def alpha_for(col_first, col_sec):
        data = np.full((len(coders), len(merged)), np.nan)
        for u, r in merged.iterrows():
            data[coders.index(r.original_annotator), u] = col_first[u]
            data[coders.index(r.second_annotator), u] = col_sec[u]
        return krippendorff_alpha_nominal(data)

    rows = []
    for j, c in enumerate(CATS):
        a, b = first[:, j], sec[:, j]
        ci = boot_ci(alpha_two_coders, first[:, [j]], sec[:, [j]])
        rows.append({"category": c, "prevalence_%": round((a.mean() + b.mean()) / 2 * 100, 1),
                     "yes_first": int(a.sum()), "yes_second": int(b.sum()),
                     "disagree": int((a != b).sum()), "pct_agree": round((a == b).mean() * 100, 1),
                     "kripp_alpha": round(alpha_for(a, b), 3), "alpha_95ci": fmt_ci(ci),
                     "cohen_kappa": round(kappa(a, b), 3), "gwet_ac1": round(gwet_ac1(a, b), 3)})
    per_cat = pd.DataFrame(rows)
    # Overall alpha: every (review, category) decision is one unit
    data_all = np.full((len(coders), first.size), np.nan)
    for u, r in merged.iterrows():
        data_all[coders.index(r.original_annotator), u * 12:(u + 1) * 12] = first[u]
        data_all[coders.index(r.second_annotator), u * 12:(u + 1) * 12] = sec[u]
    alpha_overall = krippendorff_alpha_nominal(data_all)
    alpha_overall_ci = boot_ci(alpha_two_coders, first, sec)

    # 2) Pairwise Cohen's kappa
    pair_rows = []
    for owner, who in REANNOTATOR.items():
        m = (merged.original_annotator == owner).to_numpy()
        if not m.any():
            continue
        fa, sb = first[m], sec[m]
        ks = [kappa(fa[:, j], sb[:, j]) for j in range(12)]
        pair_rows.append({"pair": "-".join(sorted([owner, who])), "reviews": int(m.sum()),
                          "pooled_kappa": round(kappa(fa.ravel(), sb.ravel()), 3),
                          "kappa_95ci": fmt_ci(boot_ci(kappa_binary, fa, sb)),
                          "mean_kappa_over_categories": round(float(np.nanmean(ks)), 3),
                          "pct_agree": round((fa == sb).mean() * 100, 1),
                          "exact_set_match": round((fa == sb).all(axis=1).mean() * 100, 1)})
    pairs = pd.DataFrame(pair_rows)

    per_cat.to_csv(OUT / "iaa_per_category.csv", index=False)
    pairs.to_csv(OUT / "iaa_pairwise.csv", index=False)
    lines += ["", "Overall", "-------",
              f"Krippendorff's alpha (nominal, all {first.size} decisions, 4 coders): {alpha_overall:.3f} "
              f"(95% CI {fmt_ci(alpha_overall_ci)}, {N_BOOT} bootstrap resamples of reviews)",
              f"Mean per-category alpha: {per_cat.kripp_alpha.mean():.3f}",
              f"Raw agreement on category decisions: {(first == sec).mean() * 100:.1f}%",
              f"Reviews with identical label sets: {(first == sec).all(axis=1).mean() * 100:.1f}%",
              "", "Pairwise Cohen's kappa (first annotator - second annotator)", "---------------------------------------------------------",
              pairs.to_string(index=False),
              "", "Per category (alpha across all overlap; kappa and AC1 treat it as first vs second label)",
              "--------------------------------------------------------------------------------------",
              per_cat.to_string(index=False),
              "", "Reading the numbers: the panel's target is alpha >= 0.80. Interpretive thresholds are not universal",
              "(James, 2026, Sec. 5.1), so read each value with its 95% CI and the category's prevalence. Kappa and alpha",
              "can be low for rare categories even when raw agreement is high (the 'kappa paradox'); Gwet's AC1 is",
              "reported because it is more stable under class imbalance (James, 2026, Sec. 2.7)."]

    # Disagreement patterns (James, 2026, Sec. 5.3): when one annotator picked X and the other picked Y instead
    swap = pd.DataFrame(0, index=CATS, columns=CATS)
    for u in range(len(merged)):
        only1 = [c for j, c in enumerate(CATS) if first[u, j] and not sec[u, j]]
        only2 = [c for j, c in enumerate(CATS) if sec[u, j] and not first[u, j]]
        for x in only1:
            for y in only2:
                swap.at[x, y] += 1
    sym = swap + swap.T
    pairs_conf = sorted(((sym.at[x, y], x, y) for i, x in enumerate(CATS) for y in CATS[i + 1:] if sym.at[x, y] > 0), reverse=True)[:8]
    swap.to_csv(OUT / "iaa_category_swaps.csv")
    lines += ["", "Most common category swaps (one annotator chose X, the other chose Y instead)",
              "---------------------------------------------------------------------------"]
    lines += [f"  {x} <-> {y}: {n} reviews" for n, x, y in pairs_conf] or ["  none"]

    # Adjudication sheet: only reviews with any disagreement
    adj = []
    for u, r in merged.iterrows():
        diff = [c for j, c in enumerate(CATS) if first[u, j] != sec[u, j]]
        if not diff:
            continue
        row = {"review_id": r.review_id, "review": df.at[r.row, "review"],
               "annotator_1": r.original_annotator, "labels_1": ",".join(c for j, c in enumerate(CATS) if first[u, j]) or "none",
               "annotator_2": r.second_annotator, "labels_2": ",".join(c for j, c in enumerate(CATS) if sec[u, j]) or "none",
               "disputed": ",".join(diff)}
        for j, c in enumerate(CATS):
            row[c] = "" if c in diff else int(first[u, j])
        adj.append(row)
    adj = pd.DataFrame(adj)
    with pd.ExcelWriter(OUT / "adjudication.xlsx") as xw:
        adj.to_excel(xw, sheet_name="adjudicate", index=False)
        pd.DataFrame({"how to fill": [
            "Each row is a review where the two annotators disagreed on at least one category.",
            "Agreed categories are already filled (0 or 1). Blank cells are the disputed categories.",
            "Discuss each review (both annotators, or a third member decides) and type 1 or 0 in every blank cell.",
            "Do not change the pre-filled cells. Save as .xlsx and run: python overlap_iaa.py finalize ..."]}).to_excel(
            xw, sheet_name="README", index=False)
    lines += ["", f"Reviews needing adjudication: {len(adj)} ({len(adj) / max(len(merged), 1) * 100:.1f}% of the overlap). "
              f"Wrote {OUT/'adjudication.xlsx'}"]
    merged.assign(labels=merged.labels.map(lambda s: ",".join(sorted(s)))).to_csv(OUT / "second_labels.csv", index=False)
    report = "\n".join(lines)
    (OUT / "iaa_report.txt").write_text(report)
    print(report)


# ------------------------------------------------------------------ finalize
def finalize(original: str, adjudication: str) -> None:
    df = load_original(original)
    adj = pd.read_excel(adjudication, sheet_name="adjudicate")
    problems = []
    for _, r in adj.iterrows():
        for c in str(r.disputed).split(","):
            v = r[c]
            if pd.isna(v) or str(v).strip() not in {"0", "1", "0.0", "1.0"}:
                problems.append(f"{r.review_id}:{c}")
    if problems:
        sys.exit(f"{len(problems)} disputed cells are blank or not 0/1, e.g. {problems[:8]}. Fill them and re-run.")

    new = df.copy()
    row_of = {rid(i): i for i in range(len(df))}
    for _, r in adj.iterrows():
        i = row_of[r.review_id]
        for c in CATS:
            new.at[i, c] = int(float(r[c]))
    out_csv = OUT / Path(original).name.replace(".csv", "_adjudicated.csv")
    new.to_csv(out_csv, index=False)

    changed = (df[CATS].to_numpy() != new[CATS].to_numpy())
    cmp = pd.DataFrame({"category": CATS, "before": df[CATS].sum().to_numpy(), "after": new[CATS].sum().to_numpy(),
                        "changed": changed.sum(axis=0)})
    zero = int((new[CATS].sum(axis=1) == 0).sum())
    lines = ["FINAL LABELS (after adjudication) vs ORIGINAL", "=" * 50, cmp.to_string(index=False), "",
             f"Reviews whose labels changed: {int(changed.any(axis=1).sum())} of {len(new)}",
             f"Reviews with 2+ labels: {(new[CATS].sum(axis=1) >= 2).mean() * 100:.1f}% "
             f"(before: {(df[CATS].sum(axis=1) >= 2).mean() * 100:.1f}%)"]
    if zero:
        lines.append(f"NOTE: {zero} reviews now have no category. Decide as a group whether to keep or drop them.")
    lines.append(f"\nWrote {out_csv} (same columns and row order: point DATA_PATH in the Stage 2 notebooks to it)")
    report = "\n".join(lines)
    (OUT / "final_report.txt").write_text(report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare"); s.add_argument("--original", required=True)
    s = sub.add_parser("iaa"); s.add_argument("--original", required=True); s.add_argument("--responses", required=True)
    s = sub.add_parser("finalize"); s.add_argument("--original", required=True); s.add_argument("--adjudication", required=True)
    a = p.parse_args()
    if a.cmd == "prepare":
        prepare(a.original)
    elif a.cmd == "iaa":
        iaa(a.original, a.responses)
    else:
        finalize(a.original, a.adjudication)