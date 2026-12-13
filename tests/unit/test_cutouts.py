import cv2
import numpy as np

from depotwatch.datasets.cutouts import cutout, from_yolo
from depotwatch.models.domain import BBox


class DiskSegmenter:
    """Segmenteur factice : seuil sur l'intensité dans la boîte."""

    def mask(self, image, box):
        m = np.zeros(image.shape[:2], bool)
        g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        m[box.y1 : box.y2, box.x1 : box.x2] = g[box.y1 : box.y2, box.x1 : box.x2] < 100
        return m


def scene():
    img = np.full((200, 300, 3), 220, np.uint8)
    cv2.circle(img, (150, 100), 40, (30, 30, 30), -1)
    return img


def test_cutout_rgba_from_box():
    rgba = cutout(scene(), BBox(105, 55, 196, 146), DiskSegmenter(), min_px=40)
    assert rgba is not None and rgba.shape[2] == 4
    assert 0.6 < (rgba[:, :, 3] > 0).mean() < 0.95


def test_cutout_rejects_border_small_and_empty():
    seg = DiskSegmenter()
    assert cutout(scene(), BBox(0, 55, 90, 146), seg) is None  # touche le bord
    assert cutout(scene(), BBox(140, 90, 160, 110), seg, min_px=40) is None  # trop petit
    assert cutout(np.full((200, 300, 3), 220, np.uint8), BBox(105, 55, 196, 146), seg) is None  # vide


def test_from_yolo_writes_per_class(tmp_path):
    imgs, labs = tmp_path / "images", tmp_path / "labels"
    imgs.mkdir()
    labs.mkdir()
    cv2.imwrite(str(imgs / "a.jpg"), scene())
    (labs / "a.txt").write_text("6 0.5 0.5 0.3 0.45\n7 0.5 0.5 0.3 0.45\n")  # pneu, conteneur (ignoré)
    names = ["appliance", "box", "furniture", "garbage_bag", "mattress", "plastic_bag", "tire", "waste_container"]
    n = from_yolo(imgs, labs, names, tmp_path / "out", DiskSegmenter(), max_per_class=10)
    assert n == {"tire": 1}
    assert len(list((tmp_path / "out" / "tire").glob("*.png"))) == 1
