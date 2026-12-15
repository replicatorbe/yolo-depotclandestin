"""Spec 025 : images clés tronquées (bas de l'image fait de la dernière ligne décodée, répétée)."""

from datetime import timedelta

import cv2
import numpy as np

from depotwatch.crosscheck.sources import FolderFrames, truncated
from tests.unit.test_crosscheck import DAY, T0, camera_cfg, write_day

RNG = np.random.default_rng(25)


def soft_scene(h=432, w=768, noise=1.5):
    """Scène peu contrastée (asphalte, herbe) : peu de variation de gauche à droite, bruit du capteur."""
    x = np.linspace(0, 6 * np.pi, w)
    row = 110 + 6 * np.sin(x) + 3 * np.sin(5.3 * x)
    img = np.repeat(row[None, :], h, axis=0) + np.linspace(0, 30, h)[:, None]
    img = img + RNG.normal(0, noise, (h, w))
    return np.clip(np.dstack([img] * 3), 0, 255).astype(np.uint8)


def cut_at(img, frac):
    out = img.copy()
    r = int(img.shape[0] * frac)
    out[r:] = out[r - 1]  # ffmpeg prolonge la dernière ligne décodée jusqu'en bas
    return out


def jpeg(img, q=75):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


def test_soft_streaks_are_truncated_even_after_jpeg():
    cut = jpeg(cut_at(soft_scene(noise=0.6), 0.55))
    g = cv2.cvtColor(cut, cv2.COLOR_BGR2GRAY).astype(np.float32)[int(cut.shape[0] * 0.9) :]
    assert float(np.mean(np.abs(np.diff(g, axis=1)))) < 1.0  # stries douces, comme sur l'image 4K réelle
    assert truncated(cut)


def test_jpeg_retouched_bottom_rows_do_not_hide_the_streaks():
    """Cas réel (12/12, 11 h 16) : les dernières lignes diffèrent un peu (0,1 à 0,6) à cause de la compression."""
    cut = cut_at(soft_scene(), 0.55).astype(np.float32)
    h = cut.shape[0]
    for k, d in enumerate((0.6, 0.15, 0.2, 0.2, 0.25, 0.35, 0.3, 0.2)):
        cut[h - 8 + k :] += d if k % 2 else -d
    assert truncated(cut)  # en flottants : les petits écarts du bord sont conservés tels quels


def test_cut_near_the_bottom_is_truncated():
    assert truncated(cut_at(soft_scene(), 0.96))


def test_downscaled_truncated_frame_is_still_detected():
    small = cv2.resize(cut_at(soft_scene(864, 1536), 0.55), (640, 360), interpolation=cv2.INTER_AREA)
    assert truncated(small)


def test_normal_frames_are_not_truncated():
    assert not truncated(soft_scene())
    assert not truncated(jpeg(soft_scene()))
    assert not truncated(RNG.integers(0, 255, (200, 300, 3), dtype=np.uint8))


def test_uniform_dark_or_foggy_frames_are_not_truncated():
    assert not truncated(np.full((200, 300, 3), 128, np.uint8))  # brouillard
    assert not truncated(np.zeros((200, 300, 3), np.uint8))  # nuit noire
    fog = np.clip(128 + RNG.normal(0, 1.0, (200, 300)), 0, 255).astype(np.uint8)
    assert not truncated(np.dstack([fog] * 3))
    assert not truncated(jpeg(soft_scene(), 40))  # scène douce très compressée : lignes proches, pas des stries


def test_plain_overlay_band_is_not_truncated():
    img = soft_scene()
    img[-int(img.shape[0] * 0.06) :] = 0  # bandeau noir d'incrustation (date, nom)
    assert not truncated(img)


def test_crosscheck_never_analyses_truncated_frames(tmp_path):
    """Défense en profondeur : même d'une source locale, une image tronquée n'est ni analysée ni « avant »."""
    from depotwatch.config import CrosscheckConfig
    from depotwatch.crosscheck.runner import run_crosscheck
    from depotwatch.models.repository import DepositRepository
    from depotwatch.services.detector import NullDetector
    from depotwatch.services.evidence import EvidenceStore

    folder = tmp_path / "f"
    write_day(folder)
    damaged = 0
    for m in (116, 118):  # les images juste avant l'apparition de l'objet sont abîmées
        p = folder / f"{(T0 + timedelta(minutes=m)):%Y-%m-%d_%H-%M-%S}.jpg"
        cv2.imwrite(str(p), cut_at(cv2.imread(str(p)), 0.5))
        damaged += 1
    repo = DepositRepository(tmp_path / "db.sqlite3")
    store = EvidenceStore(tmp_path / "ev")
    cfg = CrosscheckConfig(enabled=True, source="folder", folder=str(folder), step_s=120)
    res = run_crosscheck(DAY, camera_cfg(), FolderFrames(folder), repo, store, NullDetector(), None, cfg)
    assert res.damaged == damaged and res.missed == 1
    before = cv2.imread(str(store.root / repo.list()[0].before_path))
    assert not truncated(before)
    repo.close()
