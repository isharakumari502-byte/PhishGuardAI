import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)


# File paths
DATASET_PATH = "dataset/processed/features.csv"
MODEL_DIR = "ml/saved_models"
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
TEST_PATH = "dataset/processed/test.csv"

RANDOM_STATE = 42


def evaluate_model(model, X, y):

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(y, predictions, zero_division=0),
        "Recall": recall_score(y, predictions, zero_division=0),
        "F1 Score": f1_score(y, predictions, zero_division=0),
        "ROC-AUC": roc_auc_score(y, probabilities),
        "PR-AUC": average_precision_score(y, probabilities)
    }


def train_models():

    print("\n========== PhishGuardAI Model Training ==========\n")

    # Load dataset
    df = pd.read_csv(DATASET_PATH)

    print("Dataset loaded successfully.")
    print("Dataset shape:", df.shape)

    # Check required label
    if "label" not in df.columns:
        raise ValueError("Dataset must contain a 'label' column.")

    if df["label"].isnull().any():
        raise ValueError("Dataset contains missing labels.")

    if set(df["label"].unique()) != {0, 1}:
        raise ValueError("Labels must contain exactly 0 and 1.")

    # Separate features and labels
    X = df.drop(columns=["label"])
    y = df["label"]

    feature_columns = X.columns.tolist()

    # Split into training, validation and testing sets
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=0.1764706,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    print("\nDataset split:")
    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))
    print("Testing records:", len(X_test))

    # Define models
    models = {

        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE
            ))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight="balanced"
        )
    }

    results = {}

    # Train and compare models
    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        metrics = evaluate_model(model, X_val, y_val)

        results[name] = {
            "model": model,
            "metrics": metrics
        }

        print(f"\n{name} Validation Results:")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

    # Select best model using validation F1 score
    best_name = max(
        results,
        key=lambda name: results[name]["metrics"]["F1 Score"]
    )

    best_model = results[best_name]["model"]

    print("\n======================================")
    print("Best Model:", best_name)
    print("======================================")

    # Save held-out test dataset
    os.makedirs(os.path.dirname(TEST_PATH), exist_ok=True)

    test_df = X_test.copy()
    test_df["label"] = y_test

    test_df.to_csv(TEST_PATH, index=False)

    # Save model artifact
    os.makedirs(MODEL_DIR, exist_ok=True)

    artifact = {
        "model": best_model,
        "model_name": best_name,
        "feature_columns": feature_columns,
        "threshold": 0.5
    }

    joblib.dump(artifact, MODEL_PATH)

    print("\nModel saved successfully!")
    print("Model location:", MODEL_PATH)
    print("Model size:", os.path.getsize(MODEL_PATH), "bytes")

    print("\nTest dataset saved:", TEST_PATH)

    print("\n========== Training Completed ==========\n")


if __name__ == "__main__":
    train_models()