
import json
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import joblib
import pandas as pd

from .features import extract_url_features

DATA_PATH = Path("data/urls/urls.csv")
MODEL_PATH = Path("artifacts/url_detection/url_phishing_model.joblib")
OUTPUT_PATH = Path("artifacts/url_detection")


# Attack 1: Character substitution
def character_attack(url):
    replacements = {
        "o": "0",
        "a": "4",
        "e": "3",
        "i": "1"
    }

    for old, new in replacements.items():
        if old in url:
            return url.replace(old, new, 1)

    return url


# Attack 2: Unicode homoglyph substitution
def homoglyph_attack(url):
    replacements = {
        "a": "\u0430",
        "o": "\u043e",
        "e": "\u0435",
        "c": "\u0441"
    }

    for old, new in replacements.items():
        if old in url:
            return url.replace(old, new, 1)

    return url


# Attack 3: URL path encoding


def encoding_attack(url):
    parts = urlsplit(url)

    path = parts.path or "/"

    if path == "/":
        path = "/login"

    changed = False
    new_path = ""

    for char in path:
        if char.isascii() and char.isalpha() and not changed:
            new_path += "%" + format(ord(char), "02X")
            changed = True
        else:
            new_path += char

    if not changed:
        new_path = path + "/login"

    return urlunsplit((
        parts.scheme,
        parts.netloc,
        new_path,
        parts.query,
        parts.fragment
    ))


from .url_normalize import normalize_url

def get_predictions(urls, bundle):
    normalized_urls = [normalize_url(url) for url in urls]

    features = pd.DataFrame(
        [extract_url_features(url) for url in normalized_urls],
        columns=bundle["feature_names"]
    )

    return bundle["model"].predict(features)


def main():

    print("Loading baseline and robust models...")

    baseline_path = Path(
        "artifacts/url_detection_baseline/url_phishing_model.joblib"
    )

    robust_path = Path(
        "artifacts/url_detection/url_phishing_model_robust.joblib"
    )

    df = pd.read_csv(DATA_PATH)

    phishing = df[df["label"] == 1]

    sample = phishing.sample(
        n=min(500, len(phishing)),
        random_state=42
    )

    original_urls = sample["url"].astype(str).tolist()

    baseline = joblib.load(baseline_path)
    robust = joblib.load(robust_path)

    attacks = {
        "Character Substitution": character_attack,
        "Homoglyph Attack": homoglyph_attack,
        "URL Encoding": encoding_attack
    }

    results = []

    for model_name, bundle in [
        ("Baseline", baseline),
        ("Robust", robust)
    ]:

        print(f"\nTesting {model_name} model...")

        clean_predictions = get_predictions(
            original_urls, bundle
        )

        clean_detected = int(
            (clean_predictions == 1).sum()
        )

        for attack_name, attack_function in attacks.items():

            modified_urls = [
                attack_function(url)
                for url in original_urls
            ]

            modified_predictions = get_predictions(
                modified_urls, bundle
            )

            successful_evasions = int(
                (
                    (clean_predictions == 1) &
                    (modified_predictions == 0)
                ).sum()
            )

            attack_success_rate = (
                successful_evasions / clean_detected
                if clean_detected else 0
            )

            results.append({
                "model": model_name,
                "attack": attack_name,
                "total_urls": len(original_urls),
                "clean_detected": clean_detected,
                "modified_detected": int(
                    (modified_predictions == 1).sum()
                ),
                "successful_evasions": successful_evasions,
                "attack_success_rate": round(
                    attack_success_rate, 4
                )
            })

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_PATH / "baseline_vs_robust_attacks.csv",
        index=False
    )

    print("\n========== MODEL COMPARISON ==========")
    print(results_df.to_string(index=False))

    print("\nResults saved to:")
    print(OUTPUT_PATH / "baseline_vs_robust_attacks.csv")


if __name__ == "__main__":
    main()
