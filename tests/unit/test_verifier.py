from datetime import timedelta

import numpy as np

from depotwatch.models.domain import BBox
from depotwatch.services.verifier import (
    Probe,
    SceneHistory,
    crop_for,
    edge_ratio,
    similarity,
    texture_similarity,
    verify_candidate,
)
from tests.conftest import T0, background, with_rect

BOX = BBox(100, 220, 160, 280)


def gray(img):
    return img[:, :, 0].astype(np.float32)


def test_history_keeps_interval_and_depth():
    h = SceneHistory(interval_s=10, depth_s=60)
    g = gray(background())
    for i in range(0, 200, 2):
        h.maybe_add(g, T0 + timedelta(seconds=i))
    assert 6 <= len(h) <= 7
    assert all(s.ts >= T0 + timedelta(seconds=190 - 60) for s in h.snapshots)
    assert h.before(T0 + timedelta(seconds=170)) and all(
        s.ts <= T0 + timedelta(seconds=170) for s in h.before(T0 + timedelta(seconds=170))
    )


def test_similarity_same_region_despite_brightness():
    a = gray(background())
    assert similarity(a, np.clip(a * 1.2 + 15, 0, 255), BOX) > 0.9


def test_similarity_low_when_object_added():
    a = gray(background())
    b = gray(with_rect(background(), (BOX.x1, BOX.y1, BOX.x2, BOX.y2), 230))
    assert similarity(a, b, BOX) < 0.5


def test_similarity_uniform_patches():
    flat = np.full((360, 640), 20, np.float32)
    assert similarity(flat, flat + 2, BOX) > 0.9
    assert similarity(flat, flat + 120, BOX) > 0.9  # éclairage différent, contenu identique
    obj = flat.copy()
    obj[BOX.y1 : BOX.y2, BOX.x1 : BOX.x2] = 140
    assert similarity(obj, flat, BOX) < 0.1


def test_similarity_object_added_to_existing_pile():
    pile = gray(with_rect(background(), (BOX.x1, BOX.y1, BOX.x2, BOX.y2), 40))
    more = pile.copy()
    more[BOX.y1 : BOX.y2, BOX.x1 : (BOX.x1 + BOX.x2) // 2] = 200  # objet clair posé sur le tas
    assert similarity(more, pile, BOX) < 0.6


def test_edge_ratio_object_vs_ghost():
    bg = gray(background())
    obj = gray(with_rect(background(), (BOX.x1, BOX.y1, BOX.x2, BOX.y2), 230))
    assert edge_ratio(obj, bg, BOX) > 1.5  # objet présent maintenant
    assert edge_ratio(bg, obj, BOX) < 1 / 1.5  # objet seulement dans la référence : fantôme


def test_verify_rejects_ghost(verification):
    bg = gray(background())
    ref = gray(with_rect(background(), (BOX.x1, BOX.y1, BOX.x2, BOX.y2), 230))
    v = verify_candidate(bg, ref, BOX, [], verification)
    assert not v.ok and v.reason == "ghost"


def test_verify_rejects_region_already_there(verification):
    bg = gray(background())
    ref = gray(with_rect(background(), (BOX.x1, BOX.y1, BOX.x2, BOX.y2), 120))
    h = SceneHistory(10, 600)
    h.maybe_add(bg, T0)
    v = verify_candidate(bg, ref, BOX, h.before(T0 + timedelta(seconds=60)), verification)
    assert not v.ok and v.reason == "already_there"


def test_verify_accepts_real_object(verification):
    bg = gray(background())
    obj = gray(with_rect(background(), (BOX.x1, BOX.y1, BOX.x2, BOX.y2), 230))
    h = SceneHistory(10, 600)
    h.maybe_add(bg, T0)
    v = verify_candidate(obj, bg, BOX, h.snapshots, verification)
    assert v.ok and v.reason == "new"
    assert "nouveau" in v.summary()


# --- 004 : ombre / éclairage et stabilité ---------------------------------------------------


def shadowed(img, box, factor=0.6):
    out = img.copy()
    out[box.y1 : box.y2, box.x1 : box.x2] *= factor
    return out


def test_texture_similarity_shadow_vs_object():
    bg = gray(background())
    assert texture_similarity(shadowed(bg, BOX), bg, BOX) > 0.9
    obj = gray(with_rect(background(), (BOX.x1, BOX.y1, BOX.x2, BOX.y2), 230))
    assert texture_similarity(obj, bg, BOX) is None  # objet uni : pas de conclusion par la texture
    noisy_obj = gray(background(seed=7))  # autre texture
    assert texture_similarity(noisy_obj, bg, BOX) < 0.3


def test_verify_rejects_shadow(verification):
    bg = gray(background())
    v = verify_candidate(shadowed(bg, BOX), bg, BOX, [], verification)
    assert not v.ok and v.reason == "lighting"


def test_verify_rejects_unstable_candidate(verification):
    bg = gray(background())
    first = gray(with_rect(background(), (BOX.x1, BOX.y1, BOX.x2, BOX.y2), 230))
    now = gray(with_rect(background(), (BOX.x1, BOX.y1, BOX.x2, BOX.y2), 30))
    probe = Probe(BOX, crop_for(first, BOX))
    assert not verify_candidate(now, bg, BOX, [], verification, probe).ok
    assert verify_candidate(now, bg, BOX, [], verification, probe).reason == "unstable"
    stable = Probe(BOX, crop_for(now, BOX))
    assert verify_candidate(now, bg, BOX, [], verification, stable).ok


def test_similarity_robust_to_jpeg_smoothing():
    """Une image et sa version JPEG du tampon (grain lissé) doivent être jugées identiques."""
    import cv2

    img = with_rect(background(), (BOX.x1, BOX.y1, BOX.x2, BOX.y2), 230)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 72])
    jpg = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    assert similarity(gray(img), gray(jpg), BOX) > 0.9
