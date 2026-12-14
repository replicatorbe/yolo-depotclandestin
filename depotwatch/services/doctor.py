"""Diagnostic d'une installation (spec 021) : à lancer sur le serveur avant de démarrer le service.

Chaque vérification rend OK, ATTENTION ou ÉCHEC avec un détail lisible. Aucune adresse n'est affichée avec
ses identifiants, aucun secret ni aucune plaque. Les sondes (réseau, modules, outils) sont injectables pour
les tests.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import socket
import sqlite3
import stat
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from depotwatch.config import AppConfig

OK, WARN, ECHEC = "OK", "ATTENTION", "ÉCHEC"
DEFAULT_PORTS = {"rtsp": 554, "rtsps": 322, "http": 80, "https": 443}
MIN_CPUS, MIN_RAM_GB = 4, 4


@dataclass(slots=True)
class Check:
    name: str
    status: str
    detail: str = ""


def _tcp(host: str, port: int, timeout: float = 3.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@dataclass(slots=True)
class Probes:
    tcp: Callable[[str, int], bool] = _tcp
    has_module: Callable[[str], bool] = _has_module
    which: Callable[[str], str | None] = shutil.which
    home: Path | None = None  # dossier personnel du compte du service (cache des modèles de plaque)
    extra: list[Check] = field(default_factory=list)


def host_port(url: str | None) -> tuple[str, int] | None:
    """Hôte et port d'une adresse (sans les identifiants), ou None."""
    if not url:
        return None
    try:
        u = urlsplit(url)
        port = u.port or DEFAULT_PORTS.get(u.scheme.lower())
    except ValueError:
        return None
    return (u.hostname, port) if u.hostname and port else None


def unc_host(path: str | None) -> str | None:
    if path and path.startswith(("\\\\", "//")):
        return path.replace("/", "\\").lstrip("\\").split("\\", 1)[0] or None
    return None


def _reach(probes: Probes, name: str, hp: tuple[str, int] | None, what: str) -> Check:
    if hp is None:
        return Check(name, ECHEC, f"adresse {what} illisible dans la configuration")
    host, port = hp
    if probes.tcp(host, port):
        return Check(name, OK, f"{host}:{port} joignable")
    return Check(name, ECHEC, f"{host}:{port} injoignable (réseau, pare-feu, route ?)")


# -- vérifications -------------------------------------------------------------------------------


def _data(cfg: AppConfig) -> list[Check]:
    d = cfg.data_dir
    out = []
    if not d.is_dir():
        out.append(Check("données", ECHEC, f"{d} absent"))
        return out
    if not os.access(d, os.W_OK):
        out.append(Check("données", ECHEC, f"{d} non accessible en écriture pour ce compte"))
    elif stat.S_IMODE(d.stat().st_mode) & 0o007:
        out.append(Check("données", WARN, f"{d} lisible par tous les comptes (chmod 750 conseillé)"))
    else:
        out.append(Check("données", OK, str(d)))
    db = cfg.db_path
    if not db.exists():
        out.append(Check("base", WARN, "absente : une base vide sera créée au démarrage (historique non migré ?)"))
        return out
    try:
        con = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            res = con.execute("PRAGMA quick_check").fetchone()[0]
            n = con.execute("SELECT COUNT(*) FROM deposits").fetchone()[0]
        finally:
            con.close()
    except sqlite3.DatabaseError as e:
        out.append(Check("base", ECHEC, f"illisible : {e}"))
        return out
    if res != "ok":
        out.append(Check("base", ECHEC, f"intégrité : {res}"))
    else:
        out.append(Check("base", OK, f"{n} dépôt(s) en historique"))
    return out


def _models(cfg: AppConfig) -> list[Check]:
    out = []
    for f in ("model", "object_model", "judge_model"):
        value = getattr(cfg.detector, f)
        if not value:
            continue
        name = f"modèle {f}"
        p = Path(value).expanduser()
        if f == "model" and len(p.parts) == 1 and not p.exists():
            out.append(Check(name, WARN, f"{value} absent : il sera téléchargé au démarrage (Internet requis)"))
        elif not p.is_file():
            out.append(Check(name, ECHEC, f"fichier introuvable : {value}"))
        elif not p.is_absolute():
            out.append(
                Check(
                    name,
                    WARN,
                    f"chemin relatif ({value}) : dépend du dossier de lancement, "
                    "chemin absolu conseillé (/opt/depotwatch/models/…)",
                )
            )
        else:
            out.append(Check(name, OK, p.name))
    return out


def _extras(cfg: AppConfig, probes: Probes) -> list[Check]:
    out = []
    needs_smb = cfg.hd_plate.enabled or (cfg.crosscheck.enabled and cfg.crosscheck.source == "milestone")
    if needs_smb:
        ok = probes.has_module("smbprotocol")
        out.append(
            Check(
                "extra milestone",
                OK if ok else ECHEC,
                "smbprotocol installé" if ok else "smbprotocol absent : pip install '.[milestone]'",
            )
        )
    if cfg.hd_plate.enabled:
        missing = [m for m in ("fast_alpr", "onnxruntime") if not probes.has_module(m)]
        out.append(
            Check(
                "extra alpr",
                ECHEC if missing else OK,
                f"absent : {', '.join(missing)} (pip install '.[alpr]')" if missing else "fast-alpr installé",
            )
        )
        home = probes.home or Path.home()
        det = home / ".cache" / "open-image-models" / cfg.hd_plate.detector_model
        ocr = home / ".cache" / "fast-plate-ocr" / cfg.hd_plate.ocr_model
        if det.is_dir() and ocr.is_dir():
            out.append(Check("modèles de plaque", OK, f"en cache dans {home / '.cache'}"))
        else:
            out.append(
                Check(
                    "modèles de plaque",
                    WARN,
                    f"absents de {home / '.cache'} : téléchargés à la première lecture (Internet requis)",
                )
            )
    return out


def _network(cfg: AppConfig, probes: Probes) -> list[Check]:
    out = [_reach(probes, f"caméra {c.id}", host_port(c.url), "de la caméra") for c in cfg.cameras]
    if cfg.plates.enabled:
        out.append(_reach(probes, "caméra de plaques", host_port(cfg.plates.url), "de la caméra de plaques"))
    ms = cfg.crosscheck.milestone
    if (cfg.crosscheck.enabled and cfg.crosscheck.source == "milestone") or cfg.hd_plate.enabled:
        host = unc_host(ms.root)
        if host:
            out.append(_reach(probes, "Milestone (SMB)", (host, 445), "du stockage Milestone"))
        elif ms.root:
            ok = Path(ms.root).is_dir()
            out.append(Check("Milestone", OK if ok else ECHEC, "dossier local" + ("" if ok else " introuvable")))
        else:
            out.append(Check("Milestone", ECHEC, "crosscheck.milestone.root non renseigné"))
    em = cfg.notifications.email
    if em.enabled:
        out.append(_reach(probes, "SMTP", (em.host, em.port) if em.host else None, "du serveur SMTP"))
    tcp = cfg.notifications.tcp
    if tcp.enabled:
        out.append(_reach(probes, "événement VMS (TCP)", (tcp.host, tcp.port) if tcp.host else None, "du VMS"))
    return out


def _system(cfg: AppConfig, probes: Probes) -> list[Check]:
    out = []
    ff = probes.which("ffmpeg")
    out.append(Check("ffmpeg", OK if ff else ECHEC, ff or "introuvable : apt install ffmpeg"))
    try:
        from zoneinfo import ZoneInfo

        ZoneInfo(cfg.timezone)
        out.append(Check("fuseau", OK, cfg.timezone))
    except Exception:  # noqa: BLE001 - ZoneInfoNotFoundError, ValueError…
        out.append(Check("fuseau", ECHEC, f"fuseau inconnu : {cfg.timezone} (paquet tzdata ?)"))
    if cfg.data_dir.is_dir():
        du = shutil.disk_usage(cfg.data_dir)
        free = 100 * du.free / du.total
        st = OK if free >= cfg.monitoring.disk_min_free_pct else ECHEC
        out.append(Check("disque", st, f"{free:.0f} % libre ({du.free / 1e9:.0f} Go)"))
    cpus = os.cpu_count() or 0
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        ram = 0
    weak = cpus < MIN_CPUS or (ram and ram < MIN_RAM_GB)
    out.append(
        Check(
            "ressources",
            WARN if weak else OK,
            f"{cpus} cœur(s), {ram:.1f} Go" + (f" (conseillé : {MIN_CPUS} cœurs, {MIN_RAM_GB} Go)" if weak else ""),
        )
    )
    return out


def _web(cfg: AppConfig) -> Check:
    w = cfg.web
    https = bool(w.public_url and w.public_url.lower().startswith("https://"))
    if w.is_local:
        detail = "locale (127.0.0.1)" + (
            " derrière reverse proxy HTTPS" if https else " : accessible depuis ce serveur seulement"
        )
        return Check("interface web", OK, detail)
    if not https:
        return Check(
            "interface web",
            WARN,
            f"ouverte sur {w.host}:{w.port} sans HTTPS (identifiants en clair) : "
            "reverse proxy HTTPS conseillé (deploy/debian/nginx-depotwatch.conf)",
        )
    return Check("interface web", OK, f"ouverte, identifiants requis, adresse publique {w.public_url}")


def run_checks(cfg: AppConfig, probes: Probes | None = None) -> list[Check]:
    probes = probes or Probes()
    checks = [*_data(cfg), *_models(cfg), *_extras(cfg, probes), *_system(cfg, probes), *_network(cfg, probes)]
    checks.append(_web(cfg))
    return checks + probes.extra


def format_checks(checks: list[Check]) -> str:
    width = max((len(c.name) for c in checks), default=0)
    lines = [f"[{c.status:^9}] {c.name:<{width}}  {c.detail}" for c in checks]
    n = {s: sum(c.status == s for c in checks) for s in (OK, WARN, ECHEC)}
    lines.append(f"\n{n[OK]} OK, {n[WARN]} attention, {n[ECHEC]} échec(s)")
    return "\n".join(lines)
