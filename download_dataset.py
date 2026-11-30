
from ucimlrepo import fetch_ucirepo
import pandas as pd
from pathlib import Path

print("Connecting to UCI repository...")

try:
    dataset = fetch_ucirepo(id=967)

    X = dataset.data.features
    y = dataset.data.targets

    print("Dataset downloaded successfully!")
    print("Features:", X.shape)
    print("Targets:", y.shape)

    # Combine original features and target
    df = pd.concat([X, y], axis=1)

    # Create destination folder
    folder = Path("data/raw/phiusiil")
    folder.mkdir(parents=True, exist_ok=True)

    # Save original dataset without changing labels
    output = folder / "PhiUSIIL_Phishing_URL_Dataset.csv"
    df.to_csv(output, index=False)

    print("\nSaved successfully:", output)
    print("Total records:", len(df))
    print("\nOriginal label distribution:")
    print(df["label"].value_counts())

except Exception as e:
    print("Download failed:", repr(e))
    print("Check your internet connection and try again.")
