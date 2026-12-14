"""Spec 021 : migration du Mac vers Debian (paquet export / import, secrets, intégrité) et sauvegarde."""

import io
import json
import os
import sqlite3
import stat
import tarfile
from datetime import datetime, timedelta

import pytest

from depotwatch.config import load_config
from depotwatch.models.domain import Deposit, DepositStatus
from depotwatch.models.repository import DepositRepository
from depotwatch.services.migration import (
    BundleError,
    backup,
    build_bundle,
    convert_config,
    import_bundle,
    verify_bundle,
)
from depotwatch.services.plates import PlateRead

T0 = datetime(2026, 12, 14, 11, 41).astimezone()
FOLDER = "cam1/2026-12-14/114109"

CONFIG = """\
data_dir: {data}              # base + preuves
timezone: Europe/Brussels
detector:
  model: yolo26n.pt           # téléchargé
  object_model: {models}/objets.pt   # spec 003
  judge_model: {models}/juge.pt
cameras:
  - id: cam1
    name: Essai
    url: "rtsp://${{CAM_USER}}:${{CAM_PASSWORD}}@192.0.2.10/flux"
    zones:
      - {{kind: watch, points: [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]]}}
"""


@pytest.fixture
def mac(tmp_path):
    """Installation « Mac » fictive : configuration, .env, base avec historique, preuves, modèles, cache ALPR."""
    root = tmp_path / "mac"
    data, models, conf = root / "data", root / "models", root / "config"
    for d in (data, models, conf):
        d.mkdir(parents=True)
    (models / "objets.pt").write_bytes(b"modele-objets")
    (models / "juge.pt").write_bytes(b"modele-juge")
    (conf / "config.yaml").write_text(CONFIG.format(data=data, models=models))
    (conf / ".env").write_text("CAM_USER=essai\nCAM_PASSWORD=secret-fictif-123\n")
    repo = DepositRepository(data / "depotwatch.sqlite3")
    dep = repo.add(
        Deposit("cam1", DepositStatus.TRUE_POSITIVE, T0, T0 + timedelta(minutes=5), [0.5, 0.3, 0.6, 0.4], 0.007,
                T0, before_path=f"{FOLDER}/avant.jpg", note="essai")
    )  # fmt: skip
    pid = repo.add_plate(PlateRead("anpr", "x", T0, "1ABC123", "BEL", 3, 0.8, None, None))
    repo.link_plates(dep.id, [(pid, 1, 1.0, 9.0, "départ", {})])
    repo.save_hd_plate(dep.id, {"status": "ok", "pattern": "1ABC123", "level": "lue-hd"}, T0)
    ev = data / "evidence" / FOLDER
    ev.mkdir(parents=True)
    (ev / "avant.jpg").write_bytes(b"jpeg-fictif")
    (data / "prospection" / "x").mkdir(parents=True)
    (data / "prospection" / "x" / "v.jpg").write_bytes(b"vignette")
    cache = root / "cache"
    (cache / "open-image-models" / "det").mkdir(parents=True)
    (cache / "open-image-models" / "det" / "m.onnx").write_bytes(b"onnx-det")
    (cache / "fast-plate-ocr" / "ocr").mkdir(parents=True)
    (cache / "fast-plate-ocr" / "ocr" / "m.onnx").write_bytes(b"onnx-ocr")
    os.environ.pop("CAM_USER", None)
    os.environ.pop("CAM_PASSWORD", None)
    cfg = load_config(conf / "config.yaml")
    return {"root": root, "cfg": cfg, "cfg_path": conf / "config.yaml", "cache": cache, "dep": dep}


def _export(mac, tmp_path, **kw):
    return build_bundle(
        mac["cfg"], mac["cfg_path"], tmp_path / "out", alpr_cache=mac["cache"],
        server_data_dir="/srv/dw/data", server_models_dir="/srv/dw/models", **kw,
    )  # fmt: skip


def _names(path):
    with tarfile.open(path) as tf:
        return set(tf.getnames())


def _targets(tmp_path):
    srv = tmp_path / "srv"
    return {
        "data_dir": srv / "data",
        "models_dir": srv / "models",
        "conf_dir": srv / "conf",
        "cache_dir": srv / "cache",
    }


def test_round_trip_keeps_history_and_files(mac, tmp_path):
    info = _export(mac, tmp_path)
    assert info.counts["deposits"] == 1 and info.counts["hd_plates"] == 1 and info.counts["plates"] == 1
    t = _targets(tmp_path)
    res = import_bundle(info.path, **t)
    db = sqlite3.connect(t["data_dir"] / "depotwatch.sqlite3")
    assert db.execute("SELECT COUNT(*) FROM deposits").fetchone()[0] == 1
    assert db.execute("SELECT COUNT(*) FROM deposit_plates").fetchone()[0] == 1
    assert db.execute("SELECT COUNT(*) FROM hd_plates").fetchone()[0] == 1
    assert (t["data_dir"] / "evidence" / FOLDER / "avant.jpg").read_bytes() == b"jpeg-fictif"
    assert (t["models_dir"] / "objets.pt").read_bytes() == b"modele-objets"
    assert (t["models_dir"] / "juge.pt").is_file()
    assert (t["cache_dir"] / "open-image-models" / "det" / "m.onnx").is_file()
    assert (t["cache_dir"] / "fast-plate-ocr" / "ocr" / "m.onnx").is_file()
    assert res["counts"]["deposits"] == 1
    # configuration convertie, chargeable avec un .env fourni à part
    conf = t["conf_dir"] / "config.yaml"
    text = conf.read_text()
    assert "data_dir: /srv/dw/data" in text
    assert "object_model: /srv/dw/models/objets.pt" in text and "judge_model: /srv/dw/models/juge.pt" in text
    assert "# spec 003" in text  # commentaires conservés
    (t["conf_dir"] / ".env").write_text("CAM_USER=a\nCAM_PASSWORD=b\n")
    os.environ.pop("CAM_USER", None)
    os.environ.pop("CAM_PASSWORD", None)
    assert load_config(conf).detector.judge_model == "/srv/dw/models/juge.pt"


def test_prospection_only_on_request(mac, tmp_path):
    assert not any("prospection" in n for n in _names(_export(mac, tmp_path).path))
    info = _export(mac, tmp_path, with_prospection=True)
    assert any(n.endswith("prospection/x/v.jpg") for n in _names(info.path))


def test_secrets_only_on_request_and_bundle_private(mac, tmp_path):
    info = _export(mac, tmp_path)
    assert not any(n.endswith(".env") for n in _names(info.path))
    assert stat.S_IMODE(info.path.stat().st_mode) == 0o600
    with tarfile.open(info.path) as tf:
        for m in tf.getmembers():
            if m.isfile():
                assert b"secret-fictif-123" not in tf.extractfile(m).read()
    info2 = _export(mac, tmp_path, with_secrets=True)
    assert any(n.endswith("config/.env") for n in _names(info2.path))
    t = _targets(tmp_path)
    import_bundle(info2.path, **t)
    env = t["conf_dir"] / ".env"
    assert env.is_file() and stat.S_IMODE(env.stat().st_mode) == 0o600


def test_db_snapshot_includes_wal_content(mac, tmp_path):
    """Une écriture encore dans le WAL (connexion ouverte) doit figurer dans le paquet."""
    live = sqlite3.connect(mac["cfg"].db_path)
    live.execute("PRAGMA journal_mode=WAL")
    live.execute("UPDATE deposits SET note='modifié après coup'")
    live.commit()
    info = _export(mac, tmp_path)
    live.close()
    t = _targets(tmp_path)
    import_bundle(info.path, **t)
    db = sqlite3.connect(t["data_dir"] / "depotwatch.sqlite3")
    assert db.execute("SELECT note FROM deposits").fetchone()[0] == "modifié après coup"


def test_tampered_bundle_refused(mac, tmp_path):
    info = _export(mac, tmp_path)
    bad = tmp_path / "altere.tar.gz"
    with tarfile.open(info.path) as src, tarfile.open(bad, "w:gz") as dst:
        for m in src.getmembers():
            f = src.extractfile(m) if m.isfile() else None
            data = f.read() if f else None
            if m.name.endswith("avant.jpg"):
                data = b"remplace"
                m.size = len(data)
            dst.addfile(m, io.BytesIO(data) if data is not None else None)
    with pytest.raises(BundleError, match="empreinte"):
        verify_bundle(bad)
    t = _targets(tmp_path)
    with pytest.raises(BundleError):
        import_bundle(bad, **t)
    assert not (t["data_dir"] / "depotwatch.sqlite3").exists()


@pytest.mark.parametrize("evil", ["../hors.txt", "/etc/hors.txt", "data/../../hors.txt"])
def test_path_traversal_refused(tmp_path, evil):
    bad = tmp_path / "piege.tar.gz"
    payload = b"x"
    manifest = json.dumps({"version": 1, "files": {evil: {"sha256": "0", "size": 1}}}).encode()
    with tarfile.open(bad, "w:gz") as tf:
        for name, data in (("manifest.json", manifest), (evil, payload)):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    with pytest.raises(BundleError):
        import_bundle(bad, **_targets(tmp_path))
    assert not (tmp_path / "hors.txt").exists()


def test_symlink_member_refused(tmp_path):
    bad = tmp_path / "lien.tar.gz"
    manifest = json.dumps({"version": 1, "files": {}}).encode()
    with tarfile.open(bad, "w:gz") as tf:
        ti = tarfile.TarInfo("manifest.json")
        ti.size = len(manifest)
        tf.addfile(ti, io.BytesIO(manifest))
        ln = tarfile.TarInfo("data/evidence/lien")
        ln.type, ln.linkname = tarfile.SYMTYPE, "/etc/passwd"
        tf.addfile(ln)
    with pytest.raises(BundleError):
        verify_bundle(bad)


def test_existing_db_protected_unless_force(mac, tmp_path):
    info = _export(mac, tmp_path)
    t = _targets(tmp_path)
    t["data_dir"].mkdir(parents=True)
    (t["data_dir"] / "depotwatch.sqlite3").write_bytes(b"base-existante")
    with pytest.raises(BundleError, match="existe"):
        import_bundle(info.path, **t)
    assert (t["data_dir"] / "depotwatch.sqlite3").read_bytes() == b"base-existante"
    import_bundle(info.path, force=True, **t)
    kept = list(t["data_dir"].glob("depotwatch.sqlite3.avant-migration-*"))
    assert len(kept) == 1 and kept[0].read_bytes() == b"base-existante"


def test_existing_config_not_overwritten(mac, tmp_path):
    info = _export(mac, tmp_path)
    t = _targets(tmp_path)
    t["conf_dir"].mkdir(parents=True)
    (t["conf_dir"] / "config.yaml").write_text("modifiée sur le serveur\n")
    res = import_bundle(info.path, **t)
    assert (t["conf_dir"] / "config.yaml").read_text() == "modifiée sur le serveur\n"
    assert (t["conf_dir"] / "config.yaml.migration").is_file()
    assert any("config.yaml.migration" in w for w in res["warnings"])


def test_convert_config_keeps_bare_model_names_and_comments():
    text = (
        "data_dir: ./data   # local\n"
        "detector:\n"
        "  model: yolo26n.pt    # téléchargé\n"
        "  object_model: models/depots-v2.pt   # spec 003\n"
        "  judge_model: null\n"
    )
    out = convert_config(text, "/var/lib/depotwatch", "/opt/depotwatch/models", {"depots-v2.pt"})
    assert "data_dir: /var/lib/depotwatch   # local" in out
    assert "model: /opt/depotwatch/models/yolo26n.pt" not in out  # absent du paquet : nom laissé tel quel
    assert "  model: yolo26n.pt    # téléchargé" in out
    assert "  object_model: /opt/depotwatch/models/depots-v2.pt   # spec 003" in out
    assert "  judge_model: null" in out


def test_backup_rotation(mac, tmp_path):
    out = tmp_path / "sauvegardes"
    paths = [backup(mac["cfg"], out, keep=2, now=T0 + timedelta(days=i)) for i in range(4)]
    left = sorted(out.glob("depotwatch-backup-*.tar.gz"))
    assert left == sorted(paths[-2:])
    names = _names(left[-1])
    assert "data/depotwatch.sqlite3" in names and f"data/evidence/{FOLDER}/avant.jpg" in names
    assert not any(n.endswith(".pt") or ".env" in n for n in names)
    verify_bundle(left[-1])
    assert stat.S_IMODE(left[-1].stat().st_mode) == 0o600
