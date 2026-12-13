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
    return re.sub(r"//[^/@]+@", "//***@", url)


def fetch_snapshot(url: str, timeout: float = 5.0) -> np.ndarray | None:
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
            r = client.get(url_clean, auth=httpx.DigestAuth(*auth) if auth else None)
            if r.status_code == 401 and auth:
                r = client.get(url_clean, auth=httpx.BasicAuth(*auth))
            r.raise_for_status()
        img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("réponse non décodable")
        return img
    except Exception as exc:  # noqa: BLE001 — la photo HD est un bonus : jamais bloquante
        log.warning("photo HD indisponible (%s) : %s", redact(url), exc)
        return None
