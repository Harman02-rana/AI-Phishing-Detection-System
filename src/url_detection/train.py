"""Train baseline URL phishing classifiers from a labelled CSV.

Expected CSV columns by default:
    url   : URL string
    label : 1 = phishing, 0 = benign

Example:
    python -m src.url_detection.train --data data/urls/urls.csv
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, classification_report
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from .features import extract_url_features
from .url_normalize import normalize_url

def normalise_label(value):
    if isinstance(value, (int, np.integer, float, np.floating)):
        return int(value)
    s = str(value).strip().lower()
    if s in {"1", "phishing", "phish", "malicious", "bad", "yes"}:
        return 1
    if s in {"0", "benign", "legitimate", "legit", "safe", "good", "no"}:
        return 0
    raise ValueError(f"Unrecognised label {value!r}; map labels to 0=benign, 1=phishing.")

def get_host(url):
    from urllib.parse import urlsplit
    import re
    s = str(url).strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", s):
        s = "http://" + s
    try:
        return (urlsplit(s).hostname or str(url)).lower()
    except ValueError:
        return str(url).lower()

def group_split(X, y, groups, test_size, seed):
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    return train_idx, test_idx

def evaluate(name, model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    result = {
        "model": name,
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
    }
    if proba is not None and len(set(y)) == 2:
        result["roc_auc"] = float(roc_auc_score(y, proba))
    print(f"\n=== {name} ===")
    print(json.dumps(result, indent=2))
    print(classification_report(y, pred, target_names=["benign", "phishing"], zero_division=0))
    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="CSV with URL and label columns")
    ap.add_argument("--url-col", default="url")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--out", default="artifacts/url_detection")
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    if args.url_col not in df or args.label_col not in df:
        raise SystemExit(
            f"CSV needs columns {args.url_col!r} and {args.label_col!r}. "
            f"Found: {list(df.columns)}"
        )
    df = df[[args.url_col, args.label_col]].dropna().drop_duplicates()
    df[args.label_col] = df[args.label_col].map(normalise_label)
    df = df[df[args.url_col].astype(str).str.strip().ne("")]
    if df[args.label_col].nunique() != 2:
        raise SystemExit("Dataset must contain both classes: 0=benign and 1=phishing.")

    # Keep original URLs for grouping and leakage prevention
    original_urls = df[args.url_col].astype(str)

    # Apply the same normalization used during prediction
    normalized_urls = original_urls.map(normalize_url)

    # Extract features from normalized URLs
    X = pd.DataFrame(
        [extract_url_features(u) for u in normalized_urls]
    )

    y = df[args.label_col].astype(int).to_numpy()

    # Group using original hostnames
    groups = original_urls.map(get_host).to_numpy()

    # Hold out entire hostnames to reduce near-duplicate/domain leakage.
    trainval_idx, test_idx = group_split(X, y, groups, 0.20, 42)
    rel_train_idx, rel_val_idx = group_split(
        X.iloc[trainval_idx], y[trainval_idx], groups[trainval_idx], 0.25, 43
    )
    train_idx = trainval_idx[rel_train_idx]
    val_idx = trainval_idx[rel_val_idx]

    # ---------------------------------------
    # Adversarial training augmentation
    # ---------------------------------------

# ---------------------------------------
# Baseline training (NO adversarial augmentation)
# ---------------------------------------

    X_train = X.iloc[train_idx].reset_index(drop=True)
    y_train = y[train_idx]

    print("\nBaseline training summary")
    print("Original training records:", len(X_train))
    print("Adversarial records: 0")
    print("Total training records:", len(X_train))



    candidates = {
        "LogisticRegression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
        ),
        "RandomForest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",
                                   min_samples_leaf=2, n_jobs=-1, random_state=42)
        ),
        "ExtraTrees": make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(n_estimators=400, class_weight="balanced",
                                 min_samples_leaf=2, n_jobs=-1, random_state=42)
        ),
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    best_name, best_model, best_f1 = None, None, -1
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        val_result = evaluate(name + " validation", model, X.iloc[val_idx], y[val_idx])
        rows.append(val_result)
        if val_result["f1"] > best_f1:
            best_name, best_model, best_f1 = name, model, val_result["f1"]

    # Test is used once for the selected model after model selection.
    test_result = evaluate(best_name + " held-out test", best_model,
                           X.iloc[test_idx], y[test_idx])
    joblib.dump(
        {"model": best_model, "feature_names": list(X.columns),
         "model_name": best_name, "url_col": args.url_col},
        out / "url_phishing_model.joblib"
    )
    pd.DataFrame(rows).to_csv(out / "validation_comparison.csv", index=False)
    (out / "test_metrics.json").write_text(json.dumps(test_result, indent=2))
    print(f"\nSaved model to: {out / 'url_phishing_model.joblib'}")

if __name__ == "__main__":
    main()
