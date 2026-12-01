
import joblib
import pandas as pd
import shap

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "ml" / "saved_models" / "best_model.pkl"
DATASET_PATH = BASE_DIR / "dataset" / "processed" / "features.csv"


def explain_url(features):
    """
    Explain a URL prediction using SHAP and the saved Random Forest model.

    features: dictionary returned by extract_features()
    """

    # Load saved model information
    saved_data = joblib.load(MODEL_PATH)
    model = saved_data["model"]
    feature_columns = saved_data["feature_columns"]

    # Arrange features in the exact training order
    input_data = pd.DataFrame(
        [[features[column] for column in feature_columns]],
        columns=feature_columns
    )

    # Load a small background sample from training data
    background = pd.read_csv(DATASET_PATH)[feature_columns]
    background = background.sample(
        n=min(100, len(background)),
        random_state=42
    )

    # Create SHAP explainer
    explainer = shap.TreeExplainer(
        model,
        data=background,
        feature_perturbation="interventional"
    )

    shap_values = explainer.shap_values(input_data)

    # Select the phishing class (class 1)
    if isinstance(shap_values, list):
        phishing_values = shap_values[1][0]
    elif len(shap_values.shape) == 3:
        phishing_values = shap_values[0, :, 1]
    else:
        phishing_values = shap_values[0]

    # Return feature contributions
    explanations = []

    for name, value in zip(feature_columns, phishing_values):
        explanations.append({
            "feature": name,
            "shap_value": float(value),
            "impact": (
                "increases phishing prediction"
                if value > 0
                else "decreases phishing prediction"
                if value < 0
                else "no impact"
            )
        })

    explanations.sort(
        key=lambda item: abs(item["shap_value"]),
        reverse=True
    )

    return explanations
