import pandas as pd
import os

# Define file paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(
    BASE_DIR,
    "dataset",
    "processed",
    "legitphish_cleaned.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "processed"
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "clean_urls.csv"
)

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load dataset
df = pd.read_csv(INPUT_FILE)

print("Original dataset shape:", df.shape)

# Check required columns
required_columns = {"URL", "label"}

if not required_columns.issubset(df.columns):
    raise ValueError("Dataset must contain URL and label columns")

# Remove missing values
df = df.dropna(subset=["URL", "label"]).copy()

# Convert URL to string and remove spaces
df["url"] = df["URL"].astype(str).str.strip()

# Remove empty URLs
df = df[df["url"] != ""]

# Convert labels to numeric
df["label"] = pd.to_numeric(
    df["label"],
    errors="coerce"
)

# Remove missing labels
df = df.dropna(subset=["label"])

# Convert labels to integers
df["label"] = df["label"].astype(int)

# Keep only expected labels
df = df[df["label"].isin([0, 1])]

# Remove duplicate URLs
df = df.drop_duplicates(subset=["url"])

# Remove original URL column
df = df.drop(columns=["URL"])

# Save processed dataset
df.to_csv(OUTPUT_FILE, index=False)

# Display results
print("\nDataset preprocessing completed!")

print("\nDataset shape:", df.shape)

print("\nLabel distribution:")
print(df["label"].value_counts().sort_index())

print("\nLabel meanings:")
print("0 = Legitimate")
print("1 = Phishing")

print("\nClean dataset saved:", OUTPUT_FILE)