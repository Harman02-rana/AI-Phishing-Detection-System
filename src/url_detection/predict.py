
"""Predict whether a URL looks phishing-like using the saved lexical model."""

import argparse
import joblib
import pandas as pd

from .features import extract_url_features
from .url_normalize import normalize_url


def predict_url(url, artifact_path="artifacts/url_detection/url_phishing_model.joblib"):
    bundle = joblib.load(artifact_path)

    # Normalize URL before feature extraction
    cleaned_url = normalize_url(url)

    # Extract features from normalized URL
    X = pd.DataFrame(
        [extract_url_features(cleaned_url)],
        columns=bundle["feature_names"]
    )

    model = bundle["model"]
    label = int(model.predict(X)[0])
    score = float(model.predict_proba(X)[0, 1])

    return {
        "original_url": url,
        "normalized_url": cleaned_url,
        "prediction": "PHISHING" if label == 1 else "BENIGN",
        "phishing_probability": round(score, 4),
        "model": bundle["model_name"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument(
        "--model",
        default="artifacts/url_detection/url_phishing_model.joblib"
    )

    args = ap.parse_args()
    print(predict_url(args.url, args.model))


if __name__ == "__main__":
    main()
