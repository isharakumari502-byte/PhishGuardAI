from urllib.parse import urlparse
import re


def extract_features(url):

    parsed = urlparse(url)

    features = {

        "url_length": len(url),

        "dot_count": url.count("."),

        "hyphen_count": url.count("-"),

        "subdomain_count": max(
            0, len(parsed.netloc.split(".")) - 2
        ),

        "has_https": int(parsed.scheme == "https"),

        "has_ip": int(
            bool(
                re.match(
                    r"^\d{1,3}(\.\d{1,3}){3}$",
                    parsed.hostname or ""
                )
            )
        ),

        "suspicious_keyword_count": sum(
            keyword in url.lower()
            for keyword in [
                "login",
                "verify",
                "account",
                "secure",
                "update"
            ]
        )

    }

    return features