import numpy as np

from depotwatch.models.domain import BBox
from depotwatch.services.scene_monitor import SceneMonitor
from tests.conftest import H, W, background, with_rect


def make(zones, rules):
    return SceneMonitor(zones, rules, W, H)


def test_object_in_zone_is_detected(zones, rules):
    mon = make(zones, rules)
    bg = background()
    mon.set_reference(mon.preprocess(bg))
    res = mon.detect_changes(mon.preprocess(with_rect(bg, (100, 220, 160, 280), 230)))
    assert not res.global_change
    assert len(res.blobs) == 1
    b = res.blobs[0]
    assert abs(b.x1 - 100) <= 6 and abs(b.y2 - 280) <= 6


def test_object_outside_zone_or_in_exclusion_is_ignored(zones, rules):
    mon = make(zones, rules)
    bg = background()
    mon.set_reference(mon.preprocess(bg))
    above_zone = with_rect(bg, (100, 20, 160, 80), 230)
    in_exclusion = with_rect(bg, (500, 160, 560, 200), 230)
    assert mon.detect_changes(mon.preprocess(above_zone)).blobs == []
    assert mon.detect_changes(mon.preprocess(in_exclusion)).blobs == []


def test_small_noise_is_filtered(zones, rules):
    mon = make(zones, rules)
    bg = background()
    mon.set_reference(mon.preprocess(bg))
    tiny = with_rect(bg, (100, 220, 104, 224), 255)
    assert mon.detect_changes(mon.preprocess(tiny)).blobs == []


def test_global_lighting_change_is_flagged(zones, rules):
    mon = make(zones, rules)
    bg = background()
    mon.set_reference(mon.preprocess(bg))
    brighter = np.clip(bg.astype(np.int16) + 60, 0, 255).astype(np.uint8)
    res = mon.detect_changes(mon.preprocess(brighter))
    assert res.global_change
    assert res.blobs == []


def test_ignore_boxes_mask_vehicles(zones, rules):
    mon = make(zones, rules)
    bg = background()
    mon.set_reference(mon.preprocess(bg))
    frame = mon.preprocess(with_rect(bg, (100, 200, 260, 300), 20))
    assert mon.detect_changes(frame, ignore=[BBox(90, 190, 270, 310)]).blobs == []


def test_protected_regions_are_not_absorbed(zones, rules):
    mon = make(zones, rules)
    bg = background()
    mon.set_reference(mon.preprocess(bg))
    obj = mon.preprocess(with_rect(bg, (100, 220, 160, 280), 230))
    for _ in range(500):
        mon.blend_reference(obj, 0.05, protect=[BBox(94, 214, 166, 286)])
    assert len(mon.detect_changes(obj).blobs) == 1


def test_unprotected_regions_are_absorbed(zones, rules):
    mon = make(zones, rules)
    bg = background()
    mon.set_reference(mon.preprocess(bg))
    obj = mon.preprocess(with_rect(bg, (100, 220, 160, 280), 230))
    for _ in range(300):
        mon.blend_reference(obj, 0.05, selective=False)  # réapprentissage : adopté tout de suite
    assert mon.detect_changes(obj).blobs == []


def test_unprotected_regions_are_absorbed_slowly(zones, rules):
    """Spec 028 : une région nettement différente se fond lentement (pas en quelques secondes), mais finit
    par se fondre si elle n'est jamais devenue candidate (tache d'éclairage, flaque)."""
    mon = make(zones, rules)
    bg = background()
    mon.set_reference(mon.preprocess(bg))
    obj = mon.preprocess(with_rect(bg, (100, 220, 160, 280), 230))
    for _ in range(300):
        mon.blend_reference(obj, 0.05)
    assert len(mon.detect_changes(obj).blobs) == 1
    for _ in range(3000):
        mon.blend_reference(obj, 0.05)
    assert mon.detect_changes(obj).blobs == []
