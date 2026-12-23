"""URL validation helpers.

Model tool arguments and Firecrawl results are untrusted: never fetch
local/private/internal addresses, and never allow schemes other than
http/https through direct HTTP paths.
"""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlparse

_ALLOWED_SCHEMES = {"http", "https"}
_BLOCKED_HOST_PATTERNS = re.compile(
    r"^(localhost|.*\.local|.*\.internal)$", re.IGNORECASE
)


def is_safe_public_url(url: str) -> bool:
    """Return True when ``url`` is an http(s) URL to a public host.

    Blocks: non-http(s) schemes, missing hosts, loopback/private/link-local
    IP literals, and obvious internal hostnames.
    """
    if not url or len(url) > 2048:
        return False
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        return False
    host = parsed.hostname
    if not host:
        return False
    if _BLOCKED_HOST_PATTERNS.match(host):
        return False
    # Reject IP literals that are not public.
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        # Hostname (not an IP literal); allow — Firecrawl performs the fetch.
        return True
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    ):
        return False
    # Also cover IPv4-mapped IPv6 and similar.
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None and (mapped.is_private or mapped.is_loopback):
        return False
    return True


def normalize_url(url: str) -> str:
    """Trim and strip fragments for deduplication purposes."""
    url = (url or "").strip()
    if "#" in url:
        url = url.split("#", 1)[0]
    return url