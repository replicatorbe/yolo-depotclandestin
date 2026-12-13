"""Caméra de lecture de plaques (CAMMRA LPR sur Axis) : collecte, appariement avec un dépôt, calage.

DÉSACTIVÉ par défaut. Ne l'activer qu'après validation du délégué à la protection des données de la
Commune. Lecture seule : uniquement des requêtes GET vers l'application de la caméra.

- `CammraClient` interroge l'historique (`search.cgi`, environ 2 jours sur la caméra) et récupère les images.
- `PlateCollector` enregistre les nouvelles lectures (sans doublon, avec rattrapage) et efface celles qui
  ne sont liées à aucun dépôt au-delà de la durée de conservation.
- `candidates` classe les lectures compatibles avec le départ (et l'arrivée) du véhicule d'un dépôt.
- `calibrate_offset` déduit le délai et le sens habituels des départs de véhicules et des lectures.
La plaque n'apparaît jamais dans les résumés, notifications ou journaux : seulement dans la fiche du dépôt.
"""

from __future__ import annotations

import html
import logging
import math
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx
import numpy as np

from depotwatch.config import PlatesConfig
from depotwatch.services.snapshot import redact

log = logging.getLogger(__name__)
APP = "/local/fflprapp/"
EVENT = re.compile(r"<event>(.*?)</event>", re.S)
SAFE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")  # identifiant de passage utilisé dans des noms de fichiers
MAX_PAGES = 500
MAX_IMAGE_BYTES = 5 * 1024 * 1024


@dataclass(slots=True)
class PlateRead:
    source: str
    car_id: str
    ts: datetime
    text: str
    country: str | None
    direction: int | None
    confidence: float | None
    plate_image: str | None  # chemin sur la caméra (collecte) ou chemin local (après enregistrement)
    vehicle_image: str | None
    id: int | None = None

    @property
    def plate_path(self) -> str | None:
        return self.plate_image

    @property
    def vehicle_path(self) -> str | None:
        return self.vehicle_image


def _tag(xml: str, name: str) -> str | None:
    m = re.search(rf"<{name}>(.*?)</{name}>", xml, re.S)
    return html.unescape(m.group(1).strip()) if m else None


def _to_int(v: str | None) -> int | None:
    try:
        return int(v) if v not in (None, "") else None
    except ValueError:
        return None


def _to_float(v: str | None) -> float | None:
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


class CammraClient:
    def __init__(
        self, url: str, timeout: float = 10.0, page: int = 100, source: str = "anpr", max_bytes: int = MAX_IMAGE_BYTES
    ):
        parts = urlsplit(url)
        auth = (parts.username, parts.password or "") if parts.username else None
        netloc = parts.hostname + (f":{parts.port}" if parts.port else "")
        self.base = urlunsplit((parts.scheme or "http", netloc, "", "", "")) + APP
        self.timeout, self.page, self.source, self.max_bytes = timeout, page, source, max_bytes
        self._url = url
        # une seule connexion et un seul DigestAuth : le défi d'authentification est réutilisé
        self._digest = httpx.DigestAuth(*auth) if auth else None
        self._basic = httpx.BasicAuth(*auth) if auth else None
        self._client = httpx.Client(timeout=timeout)

    def __repr__(self) -> str:
        return f"CammraClient({redact(self._url)})"

    def _get(self, path: str, params: dict | None = None) -> bytes:
        """GET en flux, abandonné au-delà de `max_bytes` (caméra défaillante ou usurpée)."""
        for auth in (self._digest, self._basic) if self._digest else (None,):
            with self._client.stream("GET", self.base + path, params=params, auth=auth) as r:
                if r.status_code == 401 and auth is self._digest and self._basic is not None:
                    continue
                r.raise_for_status()
                chunks, size = [], 0
                for chunk in r.iter_bytes():
                    size += len(chunk)
                    if size > self.max_bytes:
                        raise ValueError("réponse trop volumineuse")
                    chunks.append(chunk)
                return b"".join(chunks)
        raise ValueError("authentification refusée")

    def close(self) -> None:
        self._client.close()

    def fetch(self, since: datetime, until: datetime) -> list[PlateRead]:
        out: list[PlateRead] = []
        seen: set[str] = set()
        offset = 0
        for _ in range(MAX_PAGES):  # borne : une caméra qui ignore « offset » ne doit pas boucler sans fin
            params = {
                "timestampfrom": int(since.timestamp() * 1e6),
                "timestampto": int(until.timestamp() * 1e6),
                "text": "",
                "roi_id": "",
                "car_direction": "",
                "country": "",
                "limit": self.page,
                "offset": offset,
            }
            events = EVENT.findall(self._get("search.cgi", params).decode("utf-8", "replace"))
            new = 0
            for e in events:
                ts = _to_int(_tag(e, "TS"))
                car = _tag(e, "CAR_ID")
                text = _tag(e, "LPR_UTF8") or _tag(e, "LPR")
                if ts is None or not car or not text or not SAFE_ID.fullmatch(car) or car in seen:
                    continue  # identifiant inattendu (sert dans des noms de fichiers) ou déjà vu
                seen.add(car)
                new += 1
                out.append(
                    PlateRead(
                        self.source,
                        car,
                        datetime.fromtimestamp(ts / 1e6).astimezone(),
                        text,
                        _tag(e, "COUNTRY"),
                        _to_int(_tag(e, "DIRECTION")),
                        _to_float(_tag(e, "THRESHOLD")),
                        _tag(e, "LP_BMP"),
                        _tag(e, "ROI_BMP"),
                    )
                )
            if not events or not new:  # page vide, ou rien de nouveau (caméra qui ignore « offset »)
                break
            offset += len(events)
        seen, unique = set(), []
        for r in sorted(out, key=lambda r: r.ts):
            if r.car_id not in seen:
                seen.add(r.car_id)
                unique.append(r)
        return unique

    def image(self, path: str | None) -> bytes | None:
        if not path:
            return None
        try:
            name = re.search(r"name=([^&]+)", path)
            return self._get("tools.cgi", {"action": "getImage", "name": name.group(1) if name else path})
        except Exception as exc:  # noqa: BLE001 — une image manquante ne bloque pas la collecte
            log.debug("image de plaque indisponible : %s", exc)
            return None


class PlateCollector:
    def __init__(self, client: CammraClient, repo, store, cfg: PlatesConfig):
        self.client, self.repo, self.store, self.cfg = client, repo, store, cfg
        self._stop = threading.Event()
        self.last_error: str | None = None
        self.error_since: datetime | None = None
        self._last_purge: datetime | None = None

    def poll(self, now: datetime | None = None) -> int:
        now = now or datetime.now().astimezone()
        last = self.repo.last_plate_ts(self.client.source)
        since = (last + timedelta(microseconds=1)) if last else now - timedelta(hours=2)
        since = max(since, now - timedelta(hours=48))  # la caméra ne garde qu'environ 2 jours
        n = 0
        for r in self.client.fetch(since, now):
            folder = self.store.root / "plates" / r.ts.strftime("%Y-%m-%d")
            folder.mkdir(parents=True, exist_ok=True)
            saved = {}
            for kind, remote in (("lp", r.plate_image), ("veh", r.vehicle_image)):
                data = self.client.image(remote)
                if data:
                    p = folder / f"{r.car_id}_{kind}.jpg"
                    p.write_bytes(data)
                    saved[kind] = self.store.rel(p)
            r.plate_image, r.vehicle_image = saved.get("lp"), saved.get("veh")
            if self.repo.add_plate(r) is not None:
                n += 1
        self.last_error = None
        self.error_since = None
        return n

    def purge(self, now: datetime | None = None) -> int:
        now = now or datetime.now().astimezone()
        gone = self.repo.purge_plates(now - timedelta(hours=self.cfg.retention_hours))
        for r in gone:
            for rel in (r.plate_image, r.vehicle_image):
                if rel:
                    (self.store.root / rel).unlink(missing_ok=True)
        self.repo.purge_departures(now - timedelta(days=14))
        return len(gone)

    def run_forever(self) -> None:
        log.info("lecture de plaques : collecte activée (%s)", redact(self.cfg.url or ""))
        while not self._stop.is_set():
            try:
                n = self.poll()
                if n:
                    log.debug("lecture de plaques : %d nouvelle(s) lecture(s)", n)
                now = datetime.now().astimezone()
                if self._last_purge is None or (now - self._last_purge).total_seconds() >= 3600:
                    self.purge(now)  # une fois par heure suffit (conservation en heures)
                    self._last_purge = now
            except Exception as exc:  # noqa: BLE001 — on réessaie au prochain cycle
                self.last_error = type(exc).__name__
                self.error_since = self.error_since or datetime.now().astimezone()
                log.warning("lecture de plaques indisponible : %s", type(exc).__name__)
            self._stop.wait(self.cfg.poll_interval_s)

    def stop(self) -> None:
        self._stop.set()
        self.client.close()


def build_collector(cfg: PlatesConfig, repo, store) -> PlateCollector | None:
    """None si la fonction est désactivée : aucune requête n'est alors faite vers la caméra de plaques."""
    if not cfg.enabled or not cfg.url:
        return None
    return PlateCollector(CammraClient(cfg.url, cfg.timeout_s), repo, store, cfg)


@dataclass(slots=True)
class Candidate:
    read: PlateRead
    score: float
    delta_s: float
    window: str  # « départ » | « arrivée »


def candidates(
    reads: list[PlateRead], departure: datetime, arrival: datetime | None, cfg: PlatesConfig
) -> list[Candidate]:
    out: list[Candidate] = []
    texts_at_arrival: set[str] = set()
    if arrival is not None and cfg.arrival_offset_s is not None:
        for r in reads:
            d = (r.ts - arrival).total_seconds()
            if abs(d - cfg.arrival_offset_s) <= cfg.tolerance_s:
                texts_at_arrival.add(r.text)
                out.append(Candidate(r, 0.0, d, "arrivée"))
    for r in reads:
        d = (r.ts - departure).total_seconds()
        if abs(d - cfg.offset_s) > cfg.tolerance_s:
            continue
        score = math.exp(-abs(d - cfg.offset_s) / cfg.tolerance_s) * (r.confidence or 0.5)
        if cfg.direction is not None and r.direction is not None and r.direction != cfg.direction:
            score *= 0.3
        if r.text in texts_at_arrival:
            score *= 1.5
        out.append(Candidate(r, score, d, "départ"))
    for c in out:  # une lecture d'arrivée hérite du meilleur score de la même plaque au départ
        if c.window == "arrivée":
            c.score = max((x.score for x in out if x.window == "départ" and x.read.text == c.read.text), default=0.1)
    return sorted(out, key=lambda c: (-c.score, c.window != "départ"))


def plates_summary(cands: list[Candidate]) -> str:
    """Résumé SANS plaque (journaux, notifications) : la plaque n'est visible que dans la fiche."""
    dep = [c for c in cands if c.window == "départ"]
    if not dep:
        return "véhicule probable : aucune plaque lue dans la fenêtre attendue"
    best = dep[0]
    conf = f", confiance {best.read.confidence:.2f}" if best.read.confidence is not None else ""
    return (
        f"véhicule probable : {len(dep)} candidat{'s' if len(dep) > 1 else ''} "
        f"(meilleur lu {best.delta_s:.0f} s après le départ{conf}) — voir la fiche"
    )


def calibrate_offset(
    departures: list[datetime],
    reads: list[PlateRead],
    lo: float = -60,
    hi: float = 120,
    bin_s: float = 2,
    min_matches: int = 20,
) -> dict:
    """Délai habituel lecture − départ (pic de l'histogramme des écarts), dispersion et sens dominant."""
    deltas, dirs = [], []
    times = np.array([r.ts.timestamp() for r in reads]) if reads else np.array([])
    for d in departures:
        if not len(times):
            break
        dt = times - d.timestamp()
        for i in np.nonzero((dt >= lo) & (dt <= hi))[0]:
            deltas.append(float(dt[i]))
            dirs.append(reads[i].direction)
    if len(deltas) < min_matches:
        return {"offset_s": None, "tolerance_s": None, "direction": None, "matches": len(deltas)}
    edges = np.arange(lo, hi + bin_s, bin_s)
    hist, _ = np.histogram(deltas, bins=edges)
    k = int(hist.argmax())
    peak = (edges[k] + edges[k + 1]) / 2
    near = [(x, d) for x, d in zip(deltas, dirs, strict=True) if abs(x - peak) <= 3 * bin_s]
    if len(near) < min_matches:
        return {"offset_s": None, "tolerance_s": None, "direction": None, "matches": len(near)}
    vals = np.array([x for x, _ in near])
    dvals = [d for _, d in near if d is not None]
    direction = max(set(dvals), key=dvals.count) if dvals else None
    return {
        "offset_s": float(np.median(vals)),
        "tolerance_s": float(max(6.0, 3 * vals.std())),
        "direction": direction,
        "matches": len(near),
    }


def copy_to_deposit(store, folder: Path, cands: list[Candidate]) -> None:
    """Copie les images des candidats dans le dossier du dépôt (conservation de la preuve)."""
    for c in cands:
        for rel in (c.read.plate_image, c.read.vehicle_image):
            if rel and (store.root / rel).is_file():
                (folder / Path(rel).name).write_bytes((store.root / rel).read_bytes())
