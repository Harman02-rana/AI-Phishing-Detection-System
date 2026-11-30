
import re
import unicodedata
from urllib.parse import unquote, urlsplit, urlunsplit


def normalize_url(url):
    """
    Normalize a URL to expose common obfuscation techniques.
    Keeps the original URL unchanged outside this function.
    """

    if not isinstance(url, str):
        return ""

    # Remove leading and trailing spaces
    url = url.strip()

    # Normalize Unicode characters
    url = unicodedata.normalize("NFKC", url)

    # Remove invisible and control characters
    url = "".join(
        char for char in url
        if unicodedata.category(char) not in ("Cf", "Cc")
    )

    # Decode percent-encoded characters once
    url = unquote(url)

    # Remove whitespace accidentally inserted inside URL
    url = re.sub(r"\s+", "", url)

    # Parse URL
    try:
        parts = urlsplit(url)

        # Normalize hostname using IDNA
        hostname = parts.hostname

        if hostname:
            hostname = hostname.encode("idna").decode("ascii").lower()

            # Preserve port if present
            if parts.port:
                hostname = f"{hostname}:{parts.port}"

            # Rebuild URL
            url = urlunsplit((
                parts.scheme.lower(),
                hostname,
                parts.path,
                parts.query,
                parts.fragment
            ))

    except (ValueError, UnicodeError):
        pass

    return url
