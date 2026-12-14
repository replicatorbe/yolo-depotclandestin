"""Migration vers un serveur (spec 021) : paquet d'export, import vérifié, sauvegarde.

Paquet (`.tar.gz`, créé en 0600) :
- `manifest.json` : empreintes SHA-256 et tailles de chaque fichier, compteurs, options ;
- `data/depotwatch.sqlite3` : copie cohérente par l'API de sauvegarde SQLite (WAL compris) ;
- `data/evidence/…` (preuves), `data/prospection/…` (sur demande) ;
- `models/<nom>` : modèles cités par la configuration ; `alpr-cache/…` : modèles de lecture de plaque ;
- `config/config.yaml` converti pour le serveur ; `config/.env` seulement sur demande explicite.

L'import refuse tout paquet corrompu, tout chemin hors destination ou lien, et ne remplace jamais une base
existante sans `force` (l'ancienne est alors conservée à côté). Le manifeste interne garantit l'intégrité,
pas l'origine : l'empreinte du paquet entier, affichée à l'export, est à vérifier à l'import (`--sha256`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import tarfile
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath

from depotwatch.config import AppConfig

VERSION = 1
DB_NAME = "depotwatch.sqlite3"
MODEL_FIELDS = ("model", "object_model", "judge_model")
ALPR_CACHES = ("open-image-models", "fast-plate-ocr")
COUNTED = (
    "deposits",
    "plates",
    "deposit_plates",
    "hd_plates",
    "plate_calibration",
    "plate_feedback",
    "plate_access",
    "exports",
    "crosscheck_runs",
)


class BundleError(Exception):
    """Paquet refusé (altéré, dangereux) ou import impossible sans écraser des données."""


@dataclass(slots=True)
class BundleInfo:
    path: Path
    counts: dict[str, int]
    files: int
    warnings: list[str] = field(default_factory=list)


# -- outils --------------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ro_uri(path: Path) -> str:
    return Path(path).resolve().as_uri() + "?mode=ro"


def snapshot_db(src: Path, dst: Path) -> None:
    """Copie cohérente d'une base en service (API de sauvegarde : pages du WAL comprises)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(_ro_uri(src), uri=True) as s, sqlite3.connect(dst) as d:
        s.backup(d)
    d.close()
    s.close()


def db_counts(db: Path) -> dict[str, int]:
    out = {}
    con = sqlite3.connect(_ro_uri(db), uri=True)
    try:
        for table in COUNTED:
            try:
                out[table] = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            except sqlite3.OperationalError:  # table absente (base ancienne)
                out[table] = 0
    finally:
        con.close()
    return out


def _resolve_model(value: str | None) -> Path | None:
    """Chemin réel d'un modèle cité par la configuration (relatif : depuis le dossier courant)."""
    if not value:
        return None
    p = Path(value).expanduser()
    return p.resolve() if p.is_file() else None


_LINE = re.compile(r"^(?P<indent>\s*)(?P<key>[A-Za-z_]+):(?P<sp>\s*)(?P<val>[^\s#]+)(?P<rest>.*)$")


def convert_config(text: str, data_dir: str, models_dir: str, bundled: set[str]) -> str:
    """Configuration du Mac → serveur : `data_dir` et chemins des modèles fournis dans le paquet.

    Réécriture ligne à ligne (commentaires et mise en forme conservés) ; un modèle absent du paquet
    (ex. `yolo26n.pt`, téléchargé au démarrage) garde sa valeur.
    """
    out = []
    for line in text.splitlines(keepends=True):
        m = _LINE.match(line.rstrip("\n"))
        if m:
            key, val = m["key"], m["val"].strip("'\"")
            new = None
            if key == "data_dir" and not m["indent"]:
                new = data_dir
            elif key in MODEL_FIELDS and Path(val).name in bundled:
                new = f"{models_dir.rstrip('/')}/{Path(val).name}"
            if new is not None:
                nl = "\n" if line.endswith("\n") else ""
                line = f"{m['indent']}{key}:{m['sp']}{new}{m['rest']}{nl}"
        out.append(line)
    return "".join(out)


def _add_tree(tf: tarfile.TarFile, src: Path, arc: str, files: dict) -> None:
    if not src.is_dir():
        return
    for p in sorted(src.rglob("*")):
        if p.is_file() and not p.is_symlink():
            _add_file(tf, p, f"{arc}/{p.relative_to(src).as_posix()}", files)


def _add_file(tf: tarfile.TarFile, src: Path, arc: str, files: dict) -> None:
    files[arc] = {"sha256": _sha256(src), "size": src.stat().st_size}
    tf.add(src, arcname=arc, recursive=False, filter=_clean_member)


def _add_bytes(tf: tarfile.TarFile, data: bytes, arc: str, files: dict | None, mode: int = 0o640) -> None:
    import io

    ti = tarfile.TarInfo(arc)
    ti.size, ti.mode, ti.mtime = len(data), mode, int(datetime.now().timestamp())
    tf.addfile(ti, io.BytesIO(data))
    if files is not None:
        files[arc] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def _clean_member(ti: tarfile.TarInfo) -> tarfile.TarInfo:
    ti.uid = ti.gid = 0
    ti.uname = ti.gname = ""
    ti.mode &= 0o750
    return ti


def write_private(path: Path, data: bytes) -> None:
    """Écrit un fichier lisible par ce seul compte (données personnelles : constat, archive)."""
    with _private_file(Path(path)) as f:
        f.write(data)


def _private_file(path: Path):
    """Fichier créé directement en 0600 (jamais lisible par d'autres, même brièvement)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    return os.fdopen(fd, "wb")


def _write_bundle(path: Path, build) -> int:
    files: dict[str, dict] = {}
    with _private_file(path) as raw, tarfile.open(fileobj=raw, mode="w:gz") as tf:
        meta = build(tf, files)
        manifest = {"version": VERSION, **meta, "files": files}
        _add_bytes(tf, json.dumps(manifest, indent=1, ensure_ascii=False).encode(), "manifest.json", None)
    return len(files)


# -- export --------------------------------------------------------------------------------------


def build_bundle(
    cfg: AppConfig,
    cfg_path: Path,
    out: Path,
    *,
    server_data_dir: str = "/var/lib/depotwatch",
    server_models_dir: str = "/opt/depotwatch/models",
    with_secrets: bool = False,
    with_prospection: bool = False,
    alpr_cache: Path | None = None,
    now: datetime | None = None,
) -> BundleInfo:
    """Paquet de migration (voir le module). `out` : fichier `.tar.gz` ou dossier de destination."""
    now = now or datetime.now()
    out = Path(out)
    if out.suffix != ".gz":
        out = out / f"depotwatch-migration-{now:%Y%m%d-%H%M%S}.tar.gz"
    cfg_path = Path(cfg_path)
    alpr_cache = Path(alpr_cache) if alpr_cache else Path.home() / ".cache"
    warnings: list[str] = []
    models = {}
    for f in MODEL_FIELDS:
        value = getattr(cfg.detector, f)
        p = _resolve_model(value)
        if p:
            models[p.name] = p
        elif value:
            warnings.append(f"modèle {f} introuvable ici ({Path(value).name}) : non inclus")

    with tempfile.TemporaryDirectory() as tmp:
        snap = Path(tmp) / DB_NAME
        if cfg.db_path.is_file():
            snapshot_db(cfg.db_path, snap)
            counts = db_counts(snap)
        else:
            counts = {}
            warnings.append("aucune base à exporter")

        def build(tf, files):
            if snap.is_file():
                _add_file(tf, snap, f"data/{DB_NAME}", files)
            _add_tree(tf, cfg.evidence_dir, "data/evidence", files)
            if with_prospection:
                _add_tree(tf, cfg.data_dir / "prospection", "data/prospection", files)
            for name, p in sorted(models.items()):
                _add_file(tf, p, f"models/{name}", files)
            for cache in ALPR_CACHES:
                _add_tree(tf, alpr_cache / cache, f"alpr-cache/{cache}", files)
            text = convert_config(cfg_path.read_text(encoding="utf-8"), server_data_dir, server_models_dir, set(models))
            _add_bytes(tf, text.encode("utf-8"), "config/config.yaml", files)
            env = cfg_path.parent / ".env"
            if with_secrets and env.is_file():
                _add_bytes(tf, env.read_bytes(), "config/.env", files, mode=0o600)
            elif with_secrets:
                warnings.append(".env introuvable : secrets non inclus")
            return {
                "kind": "migration",
                "created": now.isoformat(timespec="seconds"),
                "counts": counts,
                "options": {"secrets": with_secrets and env.is_file(), "prospection": with_prospection},
            }

        n = _write_bundle(out, build)
    return BundleInfo(out, counts, n, warnings)


# -- vérification et import ----------------------------------------------------------------------


def _safe_name(name: str) -> bool:
    p = PurePosixPath(name)
    return bool(name) and not p.is_absolute() and ".." not in p.parts and "\\" not in name


def bundle_sha256(path: Path) -> str:
    """Empreinte du paquet entier, affichée à l'export : la comparer à l'import en garantit l'origine
    (le manifeste interne ne protège que contre la corruption, pas contre une modification volontaire)."""
    return _sha256(Path(path))


def verify_bundle(path: Path, expected_sha256: str | None = None) -> dict:
    """Manifeste d'un paquet après contrôle complet (membres sûrs, empreintes, rien en plus, rien en moins)."""
    if expected_sha256 and bundle_sha256(path) != expected_sha256.strip().lower():
        raise BundleError("empreinte du paquet différente de celle affichée à l'export : paquet modifié")
    try:
        tf = tarfile.open(path, "r:gz")
    except (tarfile.TarError, OSError) as e:
        raise BundleError(f"paquet illisible : {e}") from e
    with tf:
        members = tf.getmembers()
        for m in members:
            if not _safe_name(m.name):
                raise BundleError(f"chemin refusé dans le paquet : {m.name!r}")
            if not (m.isfile() or m.isdir()):
                raise BundleError(f"lien ou fichier spécial refusé : {m.name!r}")
        try:
            manifest = json.loads(tf.extractfile("manifest.json").read())
        except (KeyError, AttributeError, ValueError) as e:
            raise BundleError("manifeste absent ou illisible") from e
        if manifest.get("version") != VERSION:
            raise BundleError(f"version de paquet non prise en charge : {manifest.get('version')}")
        expected = manifest.get("files") or {}
        for name in expected:
            if not _safe_name(name):
                raise BundleError(f"chemin refusé dans le manifeste : {name!r}")
        seen = set()
        for m in members:
            if not m.isfile() or m.name == "manifest.json":
                continue
            if m.name not in expected:
                raise BundleError(f"fichier non déclaré dans le manifeste : {m.name}")
            h = hashlib.sha256()
            f = tf.extractfile(m)
            while chunk := f.read(1 << 20):
                h.update(chunk)
            if h.hexdigest() != expected[m.name]["sha256"]:
                raise BundleError(f"empreinte incorrecte : {m.name} (paquet altéré ou incomplet)")
            seen.add(m.name)
        missing = set(expected) - seen
        if missing:
            raise BundleError(f"fichiers manquants : {', '.join(sorted(missing)[:5])}")
    return manifest


def _place(src: Path, dst: Path, mode: int = 0o640) -> None:
    """Copie sans jamais suivre de lien : l'import tourne en root dans des dossiers que le compte du service
    peut modifier (un lien posé là redirigerait l'écriture ailleurs)."""
    for parent in (dst.parent, *dst.parent.parents):
        if parent.is_symlink():
            raise BundleError(f"destination refusée (lien symbolique) : {parent}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        raise BundleError(f"destination refusée (lien symbolique) : {dst}")
    fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, mode)
    os.fchmod(fd, mode)  # fichier déjà présent : droits remis aussi
    with os.fdopen(fd, "wb") as out, src.open("rb") as f:
        shutil.copyfileobj(f, out)


def import_bundle(
    path: Path,
    *,
    data_dir: Path,
    models_dir: Path,
    conf_dir: Path,
    cache_dir: Path,
    force: bool = False,
    now: datetime | None = None,
    expected_sha256: str | None = None,
) -> dict:
    """Installe un paquet vérifié : données, modèles, caches de plaque, configuration (sans rien écraser)."""
    manifest = verify_bundle(path, expected_sha256)
    now = now or datetime.now()
    data_dir, models_dir, conf_dir, cache_dir = map(Path, (data_dir, models_dir, conf_dir, cache_dir))
    db_dst = data_dir / DB_NAME
    names = set(manifest["files"])
    if f"data/{DB_NAME}" in names and db_dst.exists() and not force:
        raise BundleError(f"une base existe déjà ({db_dst}) : rien n'a été modifié (--force pour la remplacer)")
    warnings: list[str] = []
    with tempfile.TemporaryDirectory() as tmp, tarfile.open(path, "r:gz") as tf:
        root = Path(tmp)
        for m in tf.getmembers():
            if m.isfile():
                target = root / m.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(m) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        db_src = root / "data" / DB_NAME
        if db_src.is_file():
            con = sqlite3.connect(db_src)
            try:
                ok = con.execute("PRAGMA integrity_check").fetchone()[0]
            finally:
                con.close()
            if ok != "ok":
                raise BundleError("base du paquet endommagée (integrity_check)")
            if db_dst.exists():
                kept = db_dst.with_name(f"{DB_NAME}.avant-migration-{now:%Y%m%d-%H%M%S}")
                db_dst.rename(kept)
                for suffix in ("-wal", "-shm"):
                    side = db_dst.with_name(DB_NAME + suffix)
                    if side.exists():
                        side.rename(kept.with_name(kept.name + suffix))
                warnings.append(f"ancienne base conservée : {kept.name}")
            _place(db_src, db_dst)
        for name in sorted(names):
            src = root / name
            parts = PurePosixPath(name).parts
            if parts[0] == "data" and parts[1:] != (DB_NAME,):
                _place(src, data_dir.joinpath(*parts[1:]))
            elif parts[0] == "models":
                _place(src, models_dir.joinpath(*parts[1:]), 0o644)
            elif parts[0] == "alpr-cache":
                _place(src, cache_dir.joinpath(*parts[1:]))
            elif parts[0] == "config":
                dst = conf_dir.joinpath(*parts[1:])
                mode = 0o600 if dst.name == ".env" else 0o640
                if dst.exists() and not force:
                    dst = dst.with_name(dst.name + ".migration")
                    warnings.append(f"{dst.name} : configuration existante conservée, version migrée à côté")
                _place(src, dst, mode)
    counts = db_counts(db_dst) if db_dst.is_file() else {}
    return {"counts": counts, "files": len(names), "warnings": warnings, "options": manifest.get("options", {})}


# -- sauvegarde ----------------------------------------------------------------------------------


def backup(cfg: AppConfig, out_dir: Path, keep: int = 14, now: datetime | None = None) -> Path:
    """Sauvegarde base + preuves (sans modèles ni secrets) ; ne garde que les `keep` dernières."""
    now = now or datetime.now()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)
    out = out_dir / f"depotwatch-backup-{now:%Y%m%d-%H%M%S}.tar.gz"
    with tempfile.TemporaryDirectory() as tmp:
        snap = Path(tmp) / DB_NAME
        if cfg.db_path.is_file():
            snapshot_db(cfg.db_path, snap)

        def build(tf, files):
            if snap.is_file():
                _add_file(tf, snap, f"data/{DB_NAME}", files)
            _add_tree(tf, cfg.evidence_dir, "data/evidence", files)
            counts = db_counts(snap) if snap.is_file() else {}
            return {"kind": "backup", "created": now.isoformat(timespec="seconds"), "counts": counts}

        _write_bundle(out, build)
    olds = sorted(out_dir.glob("depotwatch-backup-*.tar.gz"))
    for old in olds[: max(0, len(olds) - keep)]:
        old.unlink()
    return out
