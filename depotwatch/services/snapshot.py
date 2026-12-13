"""Photo haute définition demandée à la caméra au moment de confirmer (lecture seule).

Exemple Axis (VAPIX) : http://utilisateur:motdepasse@camera/axis-cgi/jpg/image.cgi?resolution=3840x2160
Les identifiants de l'URL servent à l'authentification Digest (puis Basic) et ne sont jamais journalisés.
"""

from __future__ import annotations

import logging
import re
from urllib.parse import urlsplit, urlunsplit

import cv2
import httpx
import numpy as np

log = logging.getLogger(__name__)


def redact(url: str) -> str:
    """Masque les identifiants d'une URL (y compris un « @ » dans le mot de passe), pour les journaux."""
    try:
        parts = urlsplit(url)
        if parts.username is None and parts.password is None:
            return url
        host = parts.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        netloc = "***@" + host + (f":{parts.port}" if parts.port else "")
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except ValueError:
        return re.sub(r"//.*@", "//***@", url)


MAX_BYTES = 15 * 1024 * 1024  # une photo 4K JPEG fait quelques Mo


def fetch_snapshot(url: str, timeout: float = 2.0) -> np.ndarray | None:
    parts = urlsplit(url)
    auth = None
    if parts.username:
        netloc = parts.hostname + (f":{parts.port}" if parts.port else "")
        url_clean = urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
        auth = (parts.username, parts.password or "")
    else:
        url_clean = url
    try:
        with httpx.Client(timeout=timeout) as client:
            content = _get_capped(client, url_clean, httpx.DigestAuth(*auth) if auth else None)
            if content is None and auth:
                content = _get_capped(client, url_clean, httpx.BasicAuth(*auth))
        if content is None:
            raise ValueError("réponse refusée ou trop volumineuse")
        img = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("réponse non décodable")
        return img
    except Exception as exc:  # noqa: BLE001 — la photo HD est un bonus : jamais bloquante
        log.warning("photo HD indisponible (%s) : %s", redact(url), type(exc).__name__)
        return None


def _get_capped(client: httpx.Client, url: str, auth, max_bytes: int = MAX_BYTES) -> bytes | None:
    """GET en flux, abandonné au-delà de `max_bytes` (équipement défaillant ou usurpé)."""
    with client.stream("GET", url, auth=auth) as r:
        if r.status_code == 401:
            return None
        r.raise_for_status()
        chunks, size = [], 0
        for chunk in r.iter_bytes():
            size += len(chunk)
            if size > max_bytes:
                return None
            chunks.append(chunk)
    return b"".join(chunks)
