"""Spec 021 : diagnostic d'installation (doctor) — modèles, extras, réseau, exposition web, sans secret."""

import os

import pytest

from depotwatch.config import AppConfig
from depotwatch.services.doctor import ECHEC, OK, WARN, Probes, format_checks, run_checks

SECRET = "mot-de-passe-fictif-42"


def _cfg(tmp_path, **over):
    models = tmp_path / "models"
    models.mkdir(exist_ok=True)
    (models / "juge.pt").write_bytes(b"x")
    raw = {
        "data_dir": str(tmp_path / "data"),
        "detector": {"model": "yolo26n.pt", "judge_model": str(models / "juge.pt")},
        "cameras": [
            {
                "id": "cam1",
                "name": "Essai",
                "url": f"rtsp://essai:{SECRET}@192.0.2.10/flux",
                "zones": [{"kind": "watch", "points": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]]}],
            }
        ],
    }
    for k, v in over.items():
        raw[k] = v
    (tmp_path / "data").mkdir(exist_ok=True)
    return AppConfig.model_validate(raw)


def _probes(reachable=(), modules=("smbprotocol", "fast_alpr", "onnxruntime"), tools=("ffmpeg",), home=None):
    return Probes(
        tcp=lambda host, port: (host, port) in reachable,
        has_module=lambda name: name in modules,
        which=lambda name: f"/usr/bin/{name}" if name in tools else None,
        home=home,
    )


def _by(checks, name):
    found = [c for c in checks if c.name.startswith(name)]
    assert found, f"aucune vérification « {name} » dans {[c.name for c in checks]}"
    return found


def test_all_good(tmp_path):
    checks = run_checks(_cfg(tmp_path), _probes(reachable={("192.0.2.10", 554)}))
    assert not [c for c in checks if c.status == ECHEC], format_checks(checks)
    assert _by(checks, "caméra cam1")[0].status == OK


def test_missing_model_is_failure(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.detector.object_model = str(tmp_path / "models" / "absent.pt")
    c = _by(run_checks(cfg, _probes(reachable={("192.0.2.10", 554)})), "modèle object_model")[0]
    assert c.status == ECHEC and "absent.pt" in c.detail


def test_relative_model_path_warned(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _cfg(tmp_path)
    cfg.detector.judge_model = "models/juge.pt"
    c = _by(run_checks(cfg, _probes()), "modèle judge_model")[0]
    assert c.status == WARN and "relatif" in c.detail


def test_bare_detector_name_needs_download(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    c = _by(run_checks(_cfg(tmp_path), _probes()), "modèle model")[0]
    assert c.status == WARN and "téléchargé" in c.detail


def test_missing_extras_when_features_enabled(tmp_path):
    cfg = _cfg(
        tmp_path,
        hd_plate={"enabled": True},
        crosscheck={"enabled": True, "source": "milestone", "milestone": {"root": r"\\192.0.2.20\E$\Media"}},
    )
    checks = run_checks(cfg, _probes(modules=()))
    assert _by(checks, "extra milestone")[0].status == ECHEC
    assert _by(checks, "extra alpr")[0].status == ECHEC
    assert _by(checks, "Milestone")[0].status == ECHEC  # 192.0.2.20:445 injoignable


def test_extras_not_required_when_disabled(tmp_path):
    checks = run_checks(_cfg(tmp_path), _probes(modules=()))
    assert not [c for c in checks if c.name.startswith("extra")]


def test_alpr_models_cache(tmp_path):
    cfg = _cfg(tmp_path, hd_plate={"enabled": True})
    home = tmp_path / "home"
    c = _by(run_checks(cfg, _probes(home=home)), "modèles de plaque")[0]
    assert c.status == WARN and "Internet" in c.detail
    (home / ".cache" / "open-image-models" / cfg.hd_plate.detector_model).mkdir(parents=True)
    (home / ".cache" / "fast-plate-ocr" / cfg.hd_plate.ocr_model).mkdir(parents=True)
    assert _by(run_checks(cfg, _probes(home=home)), "modèles de plaque")[0].status == OK


def test_unreachable_camera_and_no_ffmpeg(tmp_path):
    checks = run_checks(_cfg(tmp_path), _probes(reachable=(), tools=()))
    assert _by(checks, "caméra cam1")[0].status == ECHEC
    assert _by(checks, "ffmpeg")[0].status == ECHEC


def test_no_secret_in_output(tmp_path):
    os.environ["DW_TEST_SMTP"] = SECRET
    cfg = _cfg(
        tmp_path,
        plates={"enabled": True, "url": f"http://anpr:{SECRET}@192.0.2.11"},
        notifications={"email": {"enabled": True, "host": "192.0.2.30", "password": SECRET, "sender": "a@b.c"}},
        web={"host": "0.0.0.0", "username": "agent", "password": SECRET},
    )
    text = format_checks(run_checks(cfg, _probes()))
    assert SECRET not in text
    assert "192.0.2.11:80" in text and "192.0.2.30:587" in text


def test_exposed_web_without_https_warned(tmp_path):
    cfg = _cfg(tmp_path, web={"host": "0.0.0.0", "username": "agent", "password": "x"})
    assert _by(run_checks(cfg, _probes()), "interface web")[0].status == WARN
    cfg = _cfg(
        tmp_path,
        web={"host": "127.0.0.1", "public_url": "https://depotwatch.example.org", "username": "a", "password": "b"},
    )
    assert _by(run_checks(cfg, _probes()), "interface web")[0].status == OK


def test_data_dir_readable_by_others_warned(tmp_path):
    cfg = _cfg(tmp_path)
    os.chmod(cfg.data_dir, 0o755)
    assert _by(run_checks(cfg, _probes()), "données")[0].status == WARN
    os.chmod(cfg.data_dir, 0o750)
    assert _by(run_checks(cfg, _probes()), "données")[0].status == OK


def test_corrupt_db_is_failure(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.db_path.write_bytes(b"pas une base sqlite" * 100)
    assert _by(run_checks(cfg, _probes()), "base")[0].status == ECHEC


@pytest.mark.parametrize("tz,ok", [("Europe/Brussels", True), ("Mars/Olympus", False)])
def test_timezone(tmp_path, tz, ok):
    cfg = _cfg(tmp_path, timezone=tz)
    c = _by(run_checks(cfg, _probes()), "fuseau")[0]
    assert (c.status == OK) is ok
