from ml.predict import predict_url

sample_features = {
    "url_length": 47,
    "dot_count": 2,
    "hyphen_count": 1,
    "subdomain_count": 1,
    "has_https": 1,
    "has_ip": 0,
    "suspicious_keyword_count": 0
}

result = predict_url(sample_features)

print("\n========== PhishGuardAI Prediction ==========")

print("Prediction:", result["prediction"])

print("Phishing Probability:",
      result["phishing_probability"])

print("Legitimate Probability:",
      result["legitimate_probability"])