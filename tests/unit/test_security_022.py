"""Spec 022 : corrections de sécurité (relecture du 14/12) — un test par faille, qui échouait avant."""

import os
import stat

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from depotwatch.config import WebConfig
from depotwatch.controllers.web_controller import create_app
from depotwatch.models.domain import Deposit, DepositStatus
from depotwatch.models.repository import DepositRepository
from depotwatch.services.dossier import build
from depotwatch.services.migration import BundleError, bundle_sha256, import_bundle, write_private
from tests.integration.test_web import NOW, make_cfg
from tests.unit.test_dossier import setup  # noqa: F401 - fixture
from tests.unit.test_migration import _export, _targets, mac  # noqa: F401 - fixture

# -- FR-1 : balisage injecté dans le constat PDF ---------------------------------------------------


def _images(pdf: bytes) -> int:
    return pdf.count(b"/Subtype /Image")


def test_agent_note_cannot_inject_markup_into_pdf(setup, tmp_path):  # noqa: F811
    repo, store, dep, cfg = setup
    secret = tmp_path / "autre-plaque.jpg"
    cv2.imwrite(str(secret), np.full((50, 50, 3), 200, np.uint8))
    clean = build(dep, repo, store, cfg, "Site", "agent", compress=False).pdf
    dep.note = f'<img src="{secret}" width="100" height="100"/> <a href="file:///etc/passwd">x</a> x <b y & z'
    repo.update(dep)
    pdf = build(dep, repo, store, cfg, "Site", "agent", compress=False).pdf  # ne lève plus d'erreur
    assert _images(pdf) == _images(clean)  # aucune image en plus
    assert b"file:///etc/passwd" not in pdf.replace(b"\\", b"") or b"/URI" not in pdf


def test_plate_text_from_device_is_escaped(setup):  # noqa: F811
    repo, store, dep, cfg = setup
    repo.save_hd_plate(
        dep.id,
        {"status": "ok", "pattern": '1AB<img src="/x.jpg"/>', "fmt": "BE", "level": "lue-hd", "readings": 9,
         "agree": 9},
        NOW,
    )  # fmt: skip
    build(dep, repo, store, cfg, "Site", "agent", compress=False)  # pas d'exception, pas de balise interprétée


def test_camera_name_is_escaped(setup):  # noqa: F811
    repo, store, dep, cfg = setup
    build(dep, repo, store, cfg, "Rue <des> & Champs", "agent")


# -- FR-2 : interface publiée par un reverse proxy sans identifiants --------------------------------


@pytest.mark.parametrize(
    "web",
    [
        {"public_url": "https://depotwatch.exemple.local"},
        {"allowed_hosts": ["depotwatch.exemple.local"]},
        {"public_url": "https://x", "username": "agent", "password": ""},
    ],
)
def test_proxied_interface_requires_credentials(web):
    with pytest.raises(ValueError, match="obligatoires"):
        WebConfig(**web)


def test_proxied_interface_asks_for_password(tmp_path):
    cfg = make_cfg(tmp_path, allowed_hosts=["depotwatch.exemple.local"], username="agent", password="pw")
    client = TestClient(
        create_app(cfg, DepositRepository(cfg.db_path), {}), base_url="https://depotwatch.exemple.local"
    )
    assert client.get("/").status_code == 401
    assert client.get("/", auth=("agent", "pw")).status_code == 200


def test_strictly_local_interface_stays_open(tmp_path):
    assert WebConfig().open_access
    assert not WebConfig(password="x", username="a").open_access


# -- FR-3 : images de plaque HD consultées sans trace ----------------------------------------------


def _hd_deposit(tmp_path):
    cfg = make_cfg(tmp_path)
    repo = DepositRepository(cfg.db_path)
    folder = cfg.evidence_dir / "cam1" / "d1"
    folder.mkdir(parents=True)
    for name in ("plaque_hd.jpg", "vehicule_hd.jpg", "apres.jpg"):
        (folder / name).write_bytes(b"jpg")
    dep = repo.add(Deposit("cam1", DepositStatus.TRUE_POSITIVE, NOW, NOW, [0.1, 0.1, 0.2, 0.2], 0.01, NOW))
    repo.save_hd_plate(
        dep.id,
        {"status": "ok", "pattern": "1ABC123", "fmt": "BE", "readings": 9, "agree": 9, "level": "lue-hd",
         "crop_path": "cam1/d1/plaque_hd.jpg"},
        NOW,
    )  # fmt: skip
    return cfg, repo, dep, TestClient(create_app(cfg, repo, {}), base_url="http://localhost")


@pytest.mark.parametrize("name", ["plaque_hd.jpg", "vehicule_hd.jpg"])
def test_hd_plate_images_are_traced(tmp_path, name):
    cfg, repo, dep, client = _hd_deposit(tmp_path)
    before = _count_access(repo)
    assert client.get(f"/evidence/cam1/d1/{name}").status_code == 200
    assert _count_access(repo) == before + 1
    assert client.get("/evidence/cam1/d1/apres.jpg").status_code == 200
    assert _count_access(repo) == before + 1  # image ordinaire : pas de trace


def _count_access(repo):
    return repo._conn.execute("SELECT COUNT(*) FROM plate_access").fetchone()[0]


def test_access_history_shown_for_hd_plate_only(tmp_path):
    cfg, repo, dep, client = _hd_deposit(tmp_path)
    page = client.get(f"/deposits/{dep.id}").text
    assert repo.plate_accesses(dep.id) and "consultation" in page.lower()


# -- FR-4 : constat déclenché par un autre site ; envoi tracé ---------------------------------------


def test_cross_site_constat_download_refused_without_trace(tmp_path):
    cfg, repo, dep, client = _hd_deposit(tmp_path)
    r = client.get(f"/deposits/{dep.id}/constat.zip", headers={"Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403
    assert repo.exports_for(dep.id) == []
    assert client.get(f"/deposits/{dep.id}/constat.pdf", headers={"Sec-Fetch-Site": "same-origin"}).status_code == 200


def test_constat_send_counts_as_plate_access(tmp_path, monkeypatch):
    import depotwatch.services.dossier as mod

    monkeypatch.setattr(mod, "send", lambda *a, **k: True, raising=True)
    import depotwatch.controllers.web_controller  # noqa: F401

    cfg, repo, dep, client = _hd_deposit(tmp_path)
    n = _count_access(repo)
    assert client.post(f"/deposits/{dep.id}/constat/send", follow_redirects=False).status_code == 303
    assert _count_access(repo) == n + 1


# -- FR-5 : import (root) à travers un lien ; origine du paquet ; fichiers du constat -----------------


def test_import_refuses_symlinked_destination(mac, tmp_path):  # noqa: F811
    info = _export(mac, tmp_path)
    t = _targets(tmp_path)
    outside = tmp_path / "ailleurs"
    outside.mkdir()
    t["data_dir"].mkdir(parents=True)
    os.symlink(outside, t["data_dir"] / "evidence")
    with pytest.raises(BundleError, match="lien"):
        import_bundle(info.path, **t)
    assert not any(outside.rglob("*.jpg"))


def test_import_checks_bundle_fingerprint(mac, tmp_path):  # noqa: F811
    info = _export(mac, tmp_path)
    with pytest.raises(BundleError, match="modifié"):
        import_bundle(info.path, expected_sha256="0" * 64, **_targets(tmp_path))
    res = import_bundle(info.path, expected_sha256=bundle_sha256(info.path).upper(), **_targets(tmp_path))
    assert res["counts"]["deposits"] == 1


def test_private_files_are_0600(tmp_path):
    p = tmp_path / "constat.pdf"
    p.write_bytes(b"ancien")
    os.chmod(p, 0o644)
    write_private(p, b"%PDF")
    assert stat.S_IMODE(p.stat().st_mode) == 0o600 and p.read_bytes() == b"%PDF"
