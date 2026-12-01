import joblib
import pandas as pd

MODEL_PATH = "ml/saved_models/best_model.pkl"

# Load trained model
artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
feature_columns = artifact["feature_columns"]
threshold = artifact.get("threshold", 0.5)


def predict_url(features):

    """
    Predict whether a URL is phishing or legitimate.

    features: Dictionary containing extracted URL features.
    """

    # Convert features into DataFrame
    input_data = pd.DataFrame([features])

    # Ensure correct feature order
    input_data = input_data[feature_columns]

    # Get prediction probability
    probability = model.predict_proba(input_data)[0][1]

    # Classification
    if probability >= threshold:
        prediction = "Phishing"
    else:
        prediction = "Legitimate"

    return {
        "prediction": prediction,
        "phishing_probability": round(float(probability), 4),
        "legitimate_probability": round(float(1 - probability), 4)
    }