"""Supervision : ne jamais être aveugle sans le savoir.

Surveille ce qui rend le système aveugle ou fragile (caméra injoignable, image dégradée, disque presque plein,
lecture de plaques indisponible, contrôle croisé en échec). Chaque problème donne un seul événement à son
apparition (après un seuil) et un seul à son retour (après un rétablissement stable), avec la durée.
Dialogue aussi avec le chien de garde de systemd (sd_notify).
"""

from __future__ import annotations

import logging
import os
import shutil
import socket
from dataclasses import dataclass
from datetime import datetime, timedelta

from depotwatch.config import MonitoringConfig

log = logging.getLogger(__name__)


def sd_notify(message: str) -> bool:
    """Envoie un message au gestionnaire systemd (READY=1, WATCHDOG=1…) ; sans effet hors systemd."""
    addr = os.environ.get("NOTIFY_SOCKET")
    if not addr:
        return False
    if addr.startswith("@"):
        addr = "\0" + addr[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.connect(addr)
            s.sendall(message.encode())
        return True
    except OSError:
        return False


def _disk_free_pct(path: str) -> float:
    u = shutil.disk_usage(path)
    return 100.0 * u.free / u.total if u.total else 100.0


def human(seconds: float) -> str:
    m = int(seconds // 60)
    return f"{m // 60} h {m % 60:02d}" if m >= 60 else f"{m} min"


@dataclass(slots=True)
class Problem:
    key: str
    label: str
    since: datetime
    reported: bool = False
    clear_since: datetime | None = None


@dataclass(slots=True)
class SystemEvent:
    kind: str  # « problème » | « rétabli »
    key: str
    label: str


class Supervisor:
    def __init__(
        self,
        cfg: MonitoringConfig,
        cameras: dict,
        data_dir,
        started_at: datetime,
        plates=None,
        repo=None,
        disk_free_pct=_disk_free_pct,
    ):
        self.cfg, self.cameras, self.data_dir = cfg, cameras, str(data_dir)
        self.started_at, self.plates, self.repo = started_at, plates, repo
        self._disk = disk_free_pct
        self._problems: dict[str, Problem] = {}

    # -- état observé -------------------------------------------------------------------------
    def _observe(self, now: datetime) -> dict[str, tuple[str, datetime, float]]:
        """Problèmes constatés maintenant : clé → (libellé, depuis, seuil avant signalement)."""
        out: dict[str, tuple[str, datetime, float]] = {}
        for cid, cam in self.cameras.items():
            name = getattr(cam.cfg, "name", cid)
            last = cam.last_frame_at or self.started_at
            if (now - last).total_seconds() > 0:
                out[f"camera:{cid}:offline"] = (
                    f"caméra {name} injoignable (aucune image)",
                    last,
                    self.cfg.offline_after_s,
                )
            if getattr(cam.state, "value", cam.state) == "degraded":
                out[f"camera:{cid}:degraded"] = (f"caméra {name} : image dégradée (buée, éblouissement…)", now, 0)
        try:
            free = self._disk(self.data_dir)
            if free < self.cfg.disk_min_free_pct:
                out["disk"] = (f"disque presque plein ({free:.0f} % libre)", now, 0)
        except OSError:
            pass
        if self.plates is not None and getattr(self.plates, "last_error", None):
            since = getattr(self.plates, "error_since", None) or now
            out["plates"] = ("lecture de plaques indisponible", since, self.cfg.plates_error_after_s)
        if self.repo is not None:
            for run in self.repo.crosscheck_runs(limit=5):
                if run.get("error") and run["day"] == (now.date() - timedelta(days=1)).isoformat():
                    out[f"crosscheck:{run['camera_id']}"] = (
                        f"contrôle croisé du {run['day']} en échec ({run['error']})",
                        now,
                        0,
                    )
        return out

    def check(self, now: datetime | None = None) -> list[SystemEvent]:
        now = now or datetime.now().astimezone()
        observed = self._observe(now)
        events: list[SystemEvent] = []
        for key, (label, since, threshold) in observed.items():
            if key.endswith(":offline"):  # « hors ligne » seulement au-delà du seuil depuis la dernière image
                if (now - since).total_seconds() < threshold:
                    observed[key] = None  # type: ignore[assignment]
                    continue
            p = self._problems.get(key)
            if p is None:
                p = self._problems[key] = Problem(key, label, since)
            p.clear_since = None
            p.label = label
            if not p.reported and (now - p.since).total_seconds() >= threshold:
                p.reported = True
                events.append(SystemEvent("problème", key, label))
        for key, p in list(self._problems.items()):
            if observed.get(key):
                continue
            p.clear_since = p.clear_since or now
            if (now - p.clear_since).total_seconds() >= self.cfg.recover_after_s or not p.reported:
                del self._problems[key]
                if p.reported:
                    dur = human((p.clear_since - p.since).total_seconds())
                    events.append(SystemEvent("rétabli", key, f"{p.label.split(' (')[0]} : rétabli après {dur}"))
        for e in events:
            (log.warning if e.kind == "problème" else log.info)("supervision : %s", e.label)
        return events

    def problems(self) -> list[dict]:
        return [
            {"key": p.key, "label": p.label, "since": p.since.isoformat()}
            for p in self._problems.values()
            if p.reported
        ]
