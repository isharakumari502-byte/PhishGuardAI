
from backend.app.url_analysis.feature_extractor import extract_features
from ml.shap_explainer import explain_url

test_url = "http://secure-login-verify-account.example.com"

features = extract_features(test_url)

print("\nExtracted Features:")
print(features)

print("\nSHAP Explanation:")

results = explain_url(features)

for item in results:
    print(
        item["feature"],
        "=>",
        round(item["shap_value"], 5),
        "=>",
        item["impact"]
    )
