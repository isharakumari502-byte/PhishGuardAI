
import pandas as pd
import matplotlib.pyplot as plt
import os

# 1. File paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE = os.path.join(
    BASE_DIR,
    "dataset",
    "processed",
    "legitphish_cleaned.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "dataset", "analysis")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 2. Load dataset
df = pd.read_csv(INPUT_FILE)

print("=" * 50)
print("PHISHGUARD AI - DATASET ANALYSIS")
print("=" * 50)

# 3. Basic information
print("\n1. Dataset Shape:")
print(df.shape)

print("\n2. Column Names:")
print(df.columns.tolist())

print("\n3. Dataset Information:")
df.info()

# 4. Missing values
print("\n4. Missing Values:")
print(df.isnull().sum())

# 5. Duplicate URLs
print("\n5. Duplicate URLs:")
print(df["URL"].duplicated().sum())

# 6. Label distribution
print("\n6. Label Distribution:")
print(df["label"].value_counts())

print("\nLabel Percentages:")
print(df["label"].value_counts(normalize=True) * 100)

# 7. Plot class distribution
label_counts = df["label"].value_counts().sort_index()

label_counts.plot(
    kind="bar",
    figsize=(7, 5)
)

plt.title("Legitimate vs Phishing URLs")
plt.xlabel("Label (0 = Legitimate, 1 = Phishing)")
plt.ylabel("Number of URLs")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "class_distribution.png")
)
plt.close()

# 8. Numerical feature statistics
print("\n7. Feature Statistics:")
print(df.drop(columns=["URL", "label"]).describe())

# 9. Average feature values by label
print("\n8. Feature Comparison by Class:")
print(
    df.drop(columns=["URL"])
      .groupby("label")
      .mean(numeric_only=True)
)

# 10. Correlation heatmap
numeric_df = df.drop(columns=["URL"]).select_dtypes(
    include="number"
)

correlation = numeric_df.corr()

plt.figure(figsize=(13, 10))

plt.imshow(correlation, cmap="coolwarm", aspect="auto")
plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=90
)

plt.yticks(
    range(len(correlation.columns)),
    correlation.columns
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "correlation_heatmap.png")
)
plt.close()

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Analysis files saved in:", OUTPUT_DIR)
