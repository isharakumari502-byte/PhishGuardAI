
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE = os.path.join(
    BASE_DIR, "dataset", "raw", "legitphish_original.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "dataset", "processed"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR, "legitphish_cleaned.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

print("Original dataset shape:", df.shape)

# Remove missing URLs and labels
df = df.dropna(subset=["URL", "ClassLabel"])

# Remove duplicate URLs
df = df.drop_duplicates(subset=["URL"], keep="first")

# Reverse original labels
df["label"] = df["ClassLabel"].map({
    0: 1,
    1: 0
})

df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)

# Remove original label column
df = df.drop(columns=["ClassLabel"])

# Save cleaned dataset
df.to_csv(OUTPUT_FILE, index=False)

print("\nDataset cleaning completed!")
print("Final dataset shape:", df.shape)
print("\nLabel distribution:")
print(df["label"].value_counts())
print("\n0 = Legitimate")
print("1 = Phishing")
print("\nSaved to:", OUTPUT_FILE)
