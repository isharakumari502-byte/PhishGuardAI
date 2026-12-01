import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

MODEL_PATH = "ml/saved_models/best_model.pkl"
TEST_PATH = "dataset/processed/test.csv"


def evaluate_model():

    print("\n========== PhishGuardAI Model Evaluation ==========\n")

    # Load trained model
    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    model_name = artifact["model_name"]
    feature_columns = artifact["feature_columns"]

    # Load test dataset
    df = pd.read_csv(TEST_PATH)

    X_test = df[feature_columns]
    y_test = df["label"]

    # Predictions
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    # Calculate metrics
    print("Selected Model:", model_name)

    print("\n========== Performance Metrics ==========")

    print("Accuracy:",
          round(accuracy_score(y_test, predictions), 4))

    print("Precision:",
          round(precision_score(y_test, predictions), 4))

    print("Recall:",
          round(recall_score(y_test, predictions), 4))

    print("F1 Score:",
          round(f1_score(y_test, predictions), 4))

    print("ROC-AUC:",
          round(roc_auc_score(y_test, probabilities), 4))

    print("PR-AUC:",
          round(average_precision_score(y_test, probabilities), 4))

    print("\n========== Classification Report ==========")

    print(classification_report(
        y_test,
        predictions,
        target_names=["Legitimate", "Phishing"]
    ))

    # Confusion Matrix
    cm = confusion_matrix(y_test, predictions)

    print("\n========== Confusion Matrix ==========")
    print(cm)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Legitimate", "Phishing"]
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title("PhishGuardAI Confusion Matrix")
    plt.tight_layout()

    plt.savefig("ml/confusion_matrix.png")

    print("\nConfusion matrix saved:")
    print("ml/confusion_matrix.png")

    plt.show()

    print("\n========== Evaluation Completed ==========\n")


if __name__ == "__main__":
    evaluate_model()