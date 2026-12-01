import pandas as pd

from backend.app.url_analysis.feature_extractor import extract_features

from ml.feature_config import FEATURE_COLUMNS


INPUT_FILE = "dataset/processed/clean_urls.csv"

OUTPUT_FILE = "dataset/processed/features.csv"


# Load dataset
df = pd.read_csv(INPUT_FILE)

feature_rows = []

# Extract features from each URL
for url in df["url"]:

    features = extract_features(url)

    row = {
        name: features[name]
        for name in FEATURE_COLUMNS
    }

    feature_rows.append(row)


# Create feature dataframe
features_df = pd.DataFrame(
    feature_rows,
    columns=FEATURE_COLUMNS
)

# Add labels
features_df["label"] = df["label"].values

# Save dataset
features_df.to_csv(OUTPUT_FILE, index=False)

print("Feature dataset created!")

print(features_df.head())