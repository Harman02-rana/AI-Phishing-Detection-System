
import pandas as pd
from pathlib import Path

input_file = Path(
    "data/raw/phiusiil/PhiUSIIL_Phishing_URL_Dataset.csv"
)

output_file = Path("data/urls/urls.csv")
output_file.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(input_file)

# Find columns regardless of capitalization
columns = {col.lower(): col for col in df.columns}
url_col = columns["url"]
label_col = columns["label"]

data = df[[url_col, label_col]].copy()
data.columns = ["url", "original_label"]

data["original_label"] = pd.to_numeric(
    data["original_label"], errors="coerce"
)

# Keep only valid labels and non-empty URLs
data = data.dropna(subset=["url", "original_label"])
data = data[data["original_label"].isin([0, 1])]
data["url"] = data["url"].astype(str).str.strip()
data = data[data["url"] != ""]

# Convert labels: phishing=1, legitimate=0
data["label"] = (data["original_label"] == 0).astype(int)

data = data[["url", "label"]].drop_duplicates()
data.to_csv(output_file, index=False)

print("Dataset prepared successfully!")
print("Saved at:", output_file)
print("Total records:", len(data))
print("\nClass distribution:")
print(data["label"].value_counts())
print("\nLabel meaning: 0=Legitimate, 1=Phishing")
