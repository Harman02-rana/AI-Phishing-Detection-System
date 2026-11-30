"""Lexical URL feature extraction. Does not visit or open submitted URLs."""
from __future__ import annotations
import ipaddress
import math
import re
from collections import Counter
from urllib.parse import urlsplit, unquote

SUSPICIOUS_WORDS = (
    "login", "verify", "account", "secure", "update", "password",
    "bank", "signin", "confirm", "wallet", "payment", "webscr",
    "credential", "recover", "support",
)

def _entropy(value: str) -> float:
    if not value:
        return 0.0
    counts = Counter(value)
    n = len(value)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())

def _normalise_for_parse(url: str) -> str:
    url = str(url).strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "http://" + url
    return url

def extract_url_features(raw_url: str) -> dict[str, float]:
    """Extract explainable lexical/structural features from a URL string."""
    raw = str(raw_url).strip()
    candidate = _normalise_for_parse(raw)
    try:
        parts = urlsplit(candidate)
        host = (parts.hostname or "").lower()
        path, query, fragment = parts.path or "", parts.query or "", parts.fragment or ""
        port = parts.port
    except ValueError:
        host, path, query, fragment, port = "", "", "", "", None

    try:
        ipaddress.ip_address(host)
        is_ip = 1
    except ValueError:
        is_ip = 0

    decoded = unquote(raw)
    lowered = decoded.lower()
    labels = [x for x in host.split(".") if x]
    tld = labels[-1] if len(labels) > 1 else ""
    total_chars = max(len(raw), 1)
    digit_count = sum(ch.isdigit() for ch in raw)
    alpha_count = sum(ch.isalpha() for ch in raw)
    non_ascii_count = sum(ord(ch) > 127 for ch in raw)

    return {
        "url_length": len(raw),
        "hostname_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "fragment_length": len(fragment),
        "count_dots": raw.count("."),
        "count_hyphens": raw.count("-"),
        "count_underscores": raw.count("_"),
        "count_slashes": raw.count("/"),
        "count_question": raw.count("?"),
        "count_equal": raw.count("="),
        "count_at": raw.count("@"),
        "count_ampersand": raw.count("&"),
        "count_percent": raw.count("%"),
        "count_digits": digit_count,
        "digit_ratio": digit_count / total_chars,
        "alpha_ratio": alpha_count / total_chars,
        "non_ascii_count": non_ascii_count,
        "has_https": int(parts.scheme.lower() == "https"),
        "has_ip_host": is_ip,
        "has_port": int(port is not None),
        "subdomain_count": max(len(labels) - 2, 0),
        "tld_length": len(tld),
        "host_entropy": _entropy(host),
        "url_entropy": _entropy(raw),
        "has_punycode": int("xn--" in host),
        "has_at_symbol": int("@" in raw),
        "has_double_slash_path": int("//" in path),
        "has_encoded_chars": int("%" in raw),
        "suspicious_keyword_count": sum(word in lowered for word in SUSPICIOUS_WORDS),
        "has_suspicious_keyword": int(any(word in lowered for word in SUSPICIOUS_WORDS)),
    }
