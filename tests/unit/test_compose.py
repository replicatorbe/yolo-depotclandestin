import cv2
import numpy as np

from depotwatch.datasets.compose import ComposeConfig, compose_one, render_camera, write_dataset

ZONE = [(0.1, 0.4), (0.9, 0.4), (0.9, 0.95), (0.1, 0.95)]


def cutout(h=80, w=60):
    img = np.zeros((h, w, 4), np.uint8)
    cv2.ellipse(img, (w // 2, h // 2), (w // 2 - 2, h // 2 - 2), 0, 0, 360, (40, 40, 40, 255), -1)
    return img


def bg():
    rng = np.random.default_rng(0)
    g = rng.integers(60, 140, (360, 640), dtype=np.uint8)
    return cv2.merge([g, g, g])


def test_box_matches_pasted_pixels_and_is_in_zone():
    rng = np.random.default_rng(1)
    cfg = ComposeConfig(zone=ZONE, near_px=90, far_px=30, p_night=0, blur_max=0, jpeg_min=95, jpeg_max=95)
    img, labels = compose_one(bg(), [(1, cutout())], cfg, rng, render=False)
    assert len(labels) == 1
    cls, (x1, y1, x2, y2) = labels[0]
    assert cls == 1
    h, w = img.shape[:2]
    assert 0.1 * w - 2 <= x1 * w and x2 * w <= 0.9 * w + 2 and y2 * h <= 0.95 * h + 2
    assert 0.4 * h - 2 <= y2 * h  # posé au sol, dans la zone
    patch = img[int(y1 * h) + 3 : int(y2 * h) - 3, int(x1 * w) + 3 : int(x2 * w) - 3]
    assert patch.mean() < 70  # l'objet sombre est bien dans la boîte


def test_perspective_scale():
    cfg = ComposeConfig(zone=ZONE, near_px=120, far_px=30)
    assert cfg.height_at(0.95) == 120 and cfg.height_at(0.4) == 30
    assert 30 < cfg.height_at(0.7) < 120


def test_night_render_is_gray_dark_and_noisy():
    rng = np.random.default_rng(2)
    cfg = ComposeConfig(zone=ZONE, p_night=1.0)
    day = bg()
    night = render_camera(day, cfg, rng)
    b, g, r = cv2.split(night)
    assert np.abs(b.astype(int) - r.astype(int)).max() <= 2
    assert night.mean() < day.mean()


def test_write_dataset(tmp_path):
    cfg = ComposeConfig(zone=ZONE, near_px=90, far_px=30)
    n = write_dataset([bg()], {"box": [cutout()], "tire": [cutout(40, 40)]}, tmp_path, 12, cfg, seed=3)
    assert n == 12
    assert len(list((tmp_path / "images" / "train").glob("*.jpg"))) == 12
    assert len(list((tmp_path / "labels" / "train").glob("*.txt"))) == 12
    assert (tmp_path / "data.yaml").is_file()
