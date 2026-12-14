"""Spec 016 : catalogue Milestone, datation des blocs par la liste, prospection multi-sites."""

import io
import struct
from datetime import UTC, date, datetime, timedelta

import yaml

from depotwatch.crosscheck.sources import MilestoneFrames
from depotwatch.models.repository import DepositRepository
from depotwatch.services.detector import NullDetector
from depotwatch.sites.catalog import camera_yaml, parse_catalog
from depotwatch.sites.prospect import prospect_camera
from tests.unit.test_crosscheck import OBJ, T0, write_day

SETTINGS_HW = (
    '&lt;properties&gt;&lt;settings hwid="hardware"&gt;&lt;setting typeid="x"&gt;&lt;name&gt;'
    "DetectedModelName&lt;/name&gt;&lt;value&gt;{model}&lt;/value&gt;&lt;/setting&gt;&lt;/settings&gt;&lt;/properties&gt;"
)


def dataset() -> bytes:
    hw = lambda i, name, uri, model: (  # noqa: E731
        f"<Hardware><IDHardware>h{i}</IDHardware><Name>{name}</Name><URI>{uri}</URI><LoginID>root</LoginID>"
        f"<EncryptedPassword>SECRET-CHIFFRE</EncryptedPassword><Enabled>true</Enabled>"
        f"<Settings>{SETTINGS_HW.format(model=model)}</Settings></Hardware>"
    )
    dev = lambda i, h, name, idx, enabled="true", kind="Camera": (  # noqa: E731
        f"<Devices><IDDevice>d{i}</IDDevice><IDHardware>{h}</IDHardware><Name>{name}</Name>"
        f"<DeviceType>{kind}</DeviceType><Enabled>{enabled}</Enabled><DeviceIndex>{idx}</DeviceIndex></Devices>"
    )
    trk = lambda d, t, default: (  # noqa: E731
        f"<DeviceTrack><IDDevice>{d}</IDDevice><IDTrack>{t}</IDTrack>"
        f"<DefaultPlayback>{default}</DefaultPlayback></DeviceTrack>"
    )
    body = "".join(
        [
            hw(1, "Parking", "http://192.0.2.10/", "AXIS Q6010-E Network Camera"),
            hw(2, "Plaques", "http://192.0.2.11/", "AXIS Q1700-LE License Plate Camera"),
            dev(1, "h1", "Parking - vue 1", 0),
            dev(2, "h1", "Parking - vue 2", 1),
            dev(3, "h2", "Plaques - Caméra 1", 0),
            dev(4, "h1", "Parking - Micro", 0, kind="Microphone"),
            trk("d1", "edge-1", "false"),
            trk("d1", "t1", "true"),
            trk("d2", "t2", "true"),
            trk("d3", "t3", "true"),
        ]
    )
    return f'<?xml version="1.0" encoding="utf-8"?><ConfigurationDataset>{body}</ConfigurationDataset>'.encode()


def test_catalog_lists_cameras_without_secrets():
    cams = parse_catalog(io.BytesIO(dataset()))
    assert [c.name for c in cams] == ["Parking - vue 1", "Parking - vue 2", "Plaques - Caméra 1"]
    c1 = cams[0]
    assert (c1.device_id, c1.track_id, c1.host, c1.index, c1.lpr) == ("d1", "t1", "192.0.2.10", 0, False)
    assert cams[1].index == 1 and cams[2].lpr
    assert "SECRET" not in repr(cams)


def test_catalog_real_envelope_with_namespace():
    """Le vrai fichier enveloppe le DataSet dans <Cache> avec un espace de noms : fiches au niveau 3."""
    raw = (
        dataset()
        .decode()
        .replace(
            "<ConfigurationDataset>",
            '<Cache productVersion="25.2"><ConfigurationDataSet xmlns="http://example.invalid/x">',
        )
        .replace("</ConfigurationDataset>", "</ConfigurationDataSet></Cache>")
    )
    cams = parse_catalog(io.BytesIO(raw.encode()))
    assert len(cams) == 3 and cams[0].track_id == "t1" and cams[0].model.startswith("AXIS Q6010")


def test_camera_yaml_is_valid_config_without_secret():
    from depotwatch.config import CameraConfig

    cam = parse_catalog(io.BytesIO(dataset()))[1]
    text = camera_yaml(cam, "parking2")
    data = yaml.safe_load(text)
    CameraConfig.model_validate(data["cameras"][0])
    assert "${PARKING2_USER}" in text and "camera=2" in text and "SECRET" not in text
    assert data["crosscheck"]["milestone"]["devices"]["parking2"] == {"device": "d2", "track": "auto"}


CONFIG_XML = """<bank><column><name>11111111-1111-1111-1111-111111111111</name><size>148</size></column>
<column><name>3c3c3c3c-aaaa-4bbb-8ccc-dddddddddddd</name><begin_time>1</begin_time><size>1899469615</size></column>
<column><name>22222222-2222-2222-2222-222222222222</name><size>846543</size></column></bank>"""


class FakeFS:
    """Stockage factice : blocs datés par la liste (comme en SMB), en-tête lu seulement pour les blocs retenus."""

    def __init__(self, blocks):
        self.blocks, self.opened = blocks, []

    def listdir(self, path):
        return ["dev_LOCAL_2026-12-13_09-00-00"] if path == "root" else list(self.blocks)

    def list_blocks(self, folder):
        return [(n, ts) for n, (ts, _) in self.blocks.items()]

    def read_head(self, path, n):
        name = path.split("/")[-1]
        if name == "config.xml":
            return CONFIG_XML.encode()
        self.opened.append(name)
        ts, payload = self.blocks[name]
        ft = int((ts.astimezone(UTC) - datetime(1601, 1, 1, tzinfo=UTC)).total_seconds() * 1e7)
        return (struct.pack("<q", ft) + payload)[:n]

    def join(self, *parts):
        return "/".join(parts)


def test_blocks_dated_by_listing_only_selected_are_opened(monkeypatch):
    import numpy as np

    from depotwatch.crosscheck import sources

    blocks = {f"block{i}.blk": (T0 + timedelta(seconds=22 * i + 3), b"x") for i in range(200)}  # ~73 min
    fs = FakeFS(blocks)
    monkeypatch.setattr(sources, "first_frame", lambda data: np.zeros((10, 10, 3), np.uint8))
    frames = list(MilestoneFrames("root", "dev", "trk", step_s=600, fs=fs).frames(T0, T0 + timedelta(hours=2)))
    assert len(frames) == 8 and len(fs.opened) == 8  # un bloc toutes les 10 min, rien d'autre n'est ouvert
    assert abs((frames[1][0] - frames[0][0]).total_seconds() - 600) < 30


def test_video_track_is_detected_from_table_config(monkeypatch):
    import numpy as np

    from depotwatch.crosscheck import sources

    seen = []
    fs = FakeFS({"block0.blk": (T0, b"x")})
    fs.list_blocks = lambda folder: seen.append(folder) or [("block0.blk", T0)]
    monkeypatch.setattr(sources, "first_frame", lambda data: np.zeros((4, 4, 3), np.uint8))
    frames = list(
        MilestoneFrames("root", "dev", "auto", step_s=600, fs=fs).frames(T0 - timedelta(1), T0 + timedelta(1))
    )
    assert len(frames) == 1 and seen[0].endswith("/3c3c3c3c-aaaa-4bbb-8ccc-dddddddddddd")  # la plus volumineuse


def test_head_read_retries_with_more_bytes(monkeypatch):
    import numpy as np

    from depotwatch.crosscheck import sources

    sizes = []

    def fake_first(data):
        sizes.append(len(data))
        return np.zeros((4, 4, 3), np.uint8) if len(data) > 1_500_000 else None

    monkeypatch.setattr(sources, "first_frame", fake_first)
    blocks = {"block0.blk": (T0, b"x" * 2_000_000)}
    frames = list(
        MilestoneFrames("root", "dev", "trk", step_s=600, fs=FakeFS(blocks)).frames(
            T0 - timedelta(1), T0 + timedelta(1)
        )
    )
    assert len(frames) == 1 and len(sizes) == 2 and sizes[0] < sizes[1]


def test_truncated_keyframe_is_detected():
    import numpy as np

    from depotwatch.crosscheck.sources import truncated

    rng = np.random.default_rng(0)
    full = rng.integers(0, 255, (200, 300, 3), dtype=np.uint8)
    cut = full.copy()
    cut[120:] = cut[119]  # stries : la dernière ligne décodée prolongée jusqu'en bas
    fog = np.full((200, 300, 3), 128, np.uint8)
    assert truncated(cut) and not truncated(full) and not truncated(fog)


def cam_entry():
    from depotwatch.sites.catalog import CatalogCamera

    return CatalogCamera("d1", "t1", "Parking - vue 1", "Parking", "http://192.0.2.10/", "AXIS", 0, True, False)


def test_prospect_finds_and_ranks_and_resumes(tmp_path):
    from depotwatch.crosscheck.sources import FolderFrames

    write_day(tmp_path / "f", obj_at_min=120, minutes=480, step_min=10)
    write_day(tmp_path / "calm", obj_at_min=10_000, minutes=480, step_min=10)
    repo = DepositRepository(tmp_path / "db.sqlite3")
    day = date(2026, 12, 13)
    r1 = prospect_camera(cam_entry(), [day], FolderFrames(tmp_path / "f"), NullDetector(), None, repo, tmp_path / "p")
    calm = cam_entry()
    calm.device_id, calm.name = "d2", "Calme"
    prospect_camera(calm, [day], FolderFrames(tmp_path / "calm"), NullDetector(), None, repo, tmp_path / "p")
    assert r1.frames == 48 and r1.proposals == 1
    rank = repo.prospect_ranking()
    assert [r["device_id"] for r in rank] == ["d1", "d2"] and rank[0]["proposals"] == 1
    finds = repo.prospect_findings_for("d1")
    assert len(finds) == 1 and (tmp_path / "p").joinpath(finds[0]["thumb_path"]).is_file()
    again = prospect_camera(
        cam_entry(), [day], FolderFrames(tmp_path / "f"), NullDetector(), None, repo, tmp_path / "p"
    )
    assert again.frames == 0 and again.skipped_days == 1
    repo.close()
    assert OBJ


def test_prospection_page(tmp_path):
    from fastapi.testclient import TestClient

    from depotwatch.controllers.web_controller import create_app
    from tests.integration.test_web import make_cfg

    cfg = make_cfg(tmp_path)
    repo = DepositRepository(cfg.db_path)
    repo.add_prospect_day("d1", "Parking - vue 1", "2026-12-13", 140, 3, None)
    (cfg.data_dir / "prospection" / "d1").mkdir(parents=True)
    import cv2
    import numpy as np

    cv2.imwrite(str(cfg.data_dir / "prospection" / "d1" / "a.jpg"), np.zeros((10, 10, 3), np.uint8))
    repo.add_prospect_finding("d1", T0, [0.1, 0.1, 0.2, 0.2], "d1/a.jpg")
    client = TestClient(base_url="http://localhost", app=create_app(cfg, repo, {}))
    page = client.get("/prospection").text
    assert "Parking - vue 1" in page and "/prospection/thumb/" in page
    fid = repo.prospect_findings_for("d1")[0]["id"]
    assert client.get(f"/prospection/thumb/{fid}").status_code == 200
    assert client.get("/prospection/thumb/999").status_code == 404
    assert client.get("/api/prospection").json()["ranking"][0]["proposals"] == 3
    repo.close()


def test_smb_reconnects_after_network_error(monkeypatch):
    import types

    from depotwatch.crosscheck import sources

    calls = {"open": 0, "reset": 0, "register": 0}

    class File:
        def __init__(self):
            self.data = b"abcdef"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n):
            d, self.data = self.data[:n], self.data[n:]
            return d

    from smbprotocol.exceptions import SMBAuthenticationError

    def open_file(path, mode="rb", username=None, password=None):
        calls["open"] += 1
        assert (username, password) == ("u", "p")  # jamais de session anonyme après une coupure
        if calls["open"] == 1:
            raise OSError(49, "Can't assign requested address")
        if calls["open"] == 2:
            raise SMBAuthenticationError("session perdue")
        return File()

    fake = types.SimpleNamespace(
        register_session=lambda *a, **k: calls.__setitem__("register", calls["register"] + 1),
        reset_connection_cache=lambda: calls.__setitem__("reset", calls["reset"] + 1),
        open_file=open_file,
    )
    monkeypatch.setitem(__import__("sys").modules, "smbclient", fake)
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    fs = sources.SmbFS("srv", "u", "p")
    assert fs.read_head("x", 4) == b"abcd"
    assert calls == {"open": 3, "reset": 2, "register": 3}


def test_prospect_rattrape_les_jours_en_erreur(monkeypatch, tmp_path):
    import types

    """Coupure VPN pendant la nuit : une passe de rattrapage reprend les seules caméras en erreur."""
    import depotwatch.__main__ as main_mod
    import depotwatch.app as app_mod
    import depotwatch.sites.catalog as catalog_mod
    import depotwatch.sites.prospect as prospect_mod
    from depotwatch.sites.catalog import CatalogCamera
    from depotwatch.sites.prospect import ProspectResult

    cams = [CatalogCamera(f"dev{i}", "t", f"Cam {i}", "hw", "http://h/", "m", 0, True, False) for i in range(2)]
    cfg = types.SimpleNamespace(
        crosscheck=types.SimpleNamespace(
            milestone=types.SimpleNamespace(root=str(tmp_path), username=None, password=None)
        ),
        cameras=[],
        data_dir=tmp_path,
    )

    class FakeApp:
        def __init__(self, *a, **k):
            self.detector = None
            self.repo = types.SimpleNamespace(prospect_ranking=lambda: [], close=lambda: None)

        def _judge_scorer(self):
            return None

    calls = []

    def fake_prospect(cam, *a, **k):
        calls.append(cam.device_id)
        failed = cam.device_id == "dev1" and calls.count("dev1") == 1
        return ProspectResult(frames=10, proposals=0, errors=1 if failed else 0)

    monkeypatch.setattr(main_mod, "load_config", lambda p: cfg)
    monkeypatch.setattr(catalog_mod, "load_catalog", lambda m: cams)
    monkeypatch.setattr(app_mod, "Application", FakeApp)
    monkeypatch.setattr(prospect_mod, "prospect_camera", fake_prospect)
    monkeypatch.setattr(main_mod.time, "sleep", lambda s: None)
    assert main_mod.main(["prospect", "--days", "1", "--retry-wait", "0"]) == 0
    assert sorted(calls) == ["dev0", "dev1", "dev1"]


# -- spec 023 : lecture du bloc suivant pendant le décodage du bloc courant ----------------------------


class SlowFS(FakeFS):
    """Lecture lente (réseau) : compte les lectures simultanées."""

    def __init__(self, blocks, delay=0.05):
        super().__init__(blocks)
        import threading

        self.delay, self.active, self.peak, self._lock = delay, 0, 0, threading.Lock()

    def read_head(self, path, n):
        import time

        if path.endswith("config.xml"):
            return super().read_head(path, n)
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(self.delay)
        try:
            return super().read_head(path, n)
        finally:
            with self._lock:
                self.active -= 1


def _slow_decode(delay):
    import time

    import numpy as np

    def decode(data):
        time.sleep(delay)
        return np.zeros((4, 4, 3), np.uint8)

    return decode


def test_next_block_is_read_while_current_is_decoded(monkeypatch):
    import time

    from depotwatch.crosscheck import sources

    blocks = {f"block{i}.blk": (T0 + timedelta(seconds=22 * i + 3), b"x") for i in range(200)}
    monkeypatch.setattr(sources, "first_frame", _slow_decode(0.05))
    fs = SlowFS(blocks)
    t = time.perf_counter()
    frames = list(MilestoneFrames("root", "dev", "trk", step_s=600, fs=fs).frames(T0, T0 + timedelta(hours=2)))
    elapsed = time.perf_counter() - t
    assert len(frames) == 8 and len(set(fs.opened)) == 8  # mêmes blocs qu'en lecture séquentielle
    assert [f[0] for f in frames] == sorted(f[0] for f in frames)  # ordre conservé
    assert elapsed < 8 * 0.1 * 0.8  # lecture et décodage se recouvrent (séquentiel : 8 × 0,1 s)
    assert fs.peak <= 2  # le serveur refuse au-delà de 3 lectures simultanées


def test_failed_block_falls_back_to_the_next_one(monkeypatch):
    import numpy as np

    from depotwatch.crosscheck import sources

    blocks = {f"block{i}.blk": (T0 + timedelta(seconds=22 * i + 3), bytes([i])) for i in range(200)}
    bad = {blocks["block0.blk"][1]}
    monkeypatch.setattr(sources, "first_frame", lambda data: None if data[:1] in bad else np.zeros((4, 4, 3), np.uint8))
    frames = list(
        MilestoneFrames("root", "dev", "trk", step_s=600, fs=FakeFS(blocks)).frames(T0, T0 + timedelta(hours=2))
    )
    # bloc 0 illisible : le bloc 1 (22 s plus tard) est pris, comme en lecture séquentielle
    assert frames[0][0] == T0 + timedelta(seconds=25)
