
from backend.app.url_analysis.feature_extractor import extract_features
from ml.shap_explainer import explain_url
import joblib
import pandas as pd

MODEL_PATH = "ml/saved_models/best_model.pkl"

# Load trained model
saved_data = joblib.load(MODEL_PATH)
model = saved_data["model"]
feature_columns = saved_data["feature_columns"]
threshold = saved_data["threshold"]

# Test URL
test_url = "http://secure-login-verify-account.example.com"

# Extract features
features = extract_features(test_url)

# Prepare model input
input_data = pd.DataFrame(
    [[features[col] for col in feature_columns]],
    columns=feature_columns
)

# Predict
probabilities = model.predict_proba(input_data)[0]
phishing_index = list(model.classes_).index(1)

phishing_probability = float(probabilities[phishing_index])
legitimate_probability = 1 - phishing_probability

prediction = (
    "Phishing"
    if phishing_probability >= threshold
    else "Legitimate"
)

print("\n========== PhishGuard AI Test ==========")
print("URL:", test_url)
print("Prediction:", prediction)
print("Phishing Probability:", round(phishing_probability, 4))
print("Legitimate Probability:", round(legitimate_probability, 4))

# SHAP explanation
print("\n========== SHAP Explanation ==========")

explanations = explain_url(features)

for item in explanations:
    print(
        item["feature"],
        "=>",
        round(item["shap_value"], 5),
        "=>",
        item["impact"]
    )

print("\nML Pipeline Test Completed!")
