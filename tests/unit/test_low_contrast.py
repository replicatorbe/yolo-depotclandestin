"""Spec 028 : objets peu contrastés ou petits (couleur, référence sélective, hystérésis de surface)."""

import numpy as np

from depotwatch.services.scene_monitor import SceneMonitor
from tests.conftest import H, W, background, with_rect
from tests.unit.test_deposit_engine import Sim

BIG = (100, 220, 124, 244)  # 576 px : au-dessus du minimum (409 px)
SMALL = (104, 224, 121, 241)  # 289 px : entre la moitié du minimum et le minimum
TINY = (104, 224, 116, 236)  # 144 px : sous la moitié du minimum


def gray_scene(level: int = 110, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = np.clip(level + rng.normal(0, 6, (H, W)), 0, 255).astype(np.uint8)
    return np.dstack([g, g, g])


def colored(img: np.ndarray, box, bgr) -> np.ndarray:
    out = img.copy()
    x1, y1, x2, y2 = box
    out[y1:y2, x1:x2] = bgr
    return out


BLUE_SAME_LUMA = (220, 100, 62)  # gris ≈ 102 sur un sol à 110 : invisible en niveaux de gris


# -- E2 : couleur ---------------------------------------------------------------------------------------
def test_colored_object_of_same_brightness_is_detected(zones, rules):
    mon = SceneMonitor(zones, rules, W, H)
    bg = gray_scene()
    mon.set_reference(mon.preprocess(bg))
    res = mon.detect_changes(mon.preprocess(colored(bg, (100, 220, 140, 260), BLUE_SAME_LUMA)))
    assert len(res.blobs) == 1


def test_chroma_can_be_disabled(zones, rules):
    mon = SceneMonitor(zones, rules.model_copy(update={"chroma_gain": 0}), W, H)
    bg = gray_scene()
    mon.set_reference(mon.preprocess(bg))
    assert mon.detect_changes(mon.preprocess(colored(bg, (100, 220, 140, 260), BLUE_SAME_LUMA))).blobs == []


def test_gray_frames_behave_as_before(zones, rules):
    mon = SceneMonitor(zones, rules, W, H)
    bg = background()
    mon.set_reference(mon.preprocess(bg[..., 0]))  # image à un seul canal (vision de nuit)
    assert len(mon.detect_changes(mon.preprocess(with_rect(bg, BIG, 230)[..., 0])).blobs) == 1


# -- E1 : référence sélective ---------------------------------------------------------------------------
def _remaining_after_blending(rules, zones, frames=300):
    mon = SceneMonitor(zones, rules, W, H)
    bg = background()
    mon.set_reference(mon.preprocess(bg))
    cur = mon.preprocess(with_rect(bg, TINY, 230))  # trop petit pour être candidat
    for _ in range(frames):  # 2 min 30 à 2 images/s
        mon.blend_reference(cur, rules.background_alpha)
    x1, y1, x2, y2 = TINY
    return int(np.count_nonzero(mon.foreground(cur)[y1:y2, x1:x2]))


def test_small_object_is_not_absorbed_into_the_reference(zones, rules):
    assert _remaining_after_blending(rules, zones) > 0.8 * 144


def test_without_slowdown_small_object_is_absorbed(zones, rules):
    assert _remaining_after_blending(rules.model_copy(update={"suspect_slowdown": 1}), zones) == 0


def test_slow_uniform_lighting_change_is_still_followed(zones, rules):
    mon = SceneMonitor(zones, rules, W, H)
    bg = background().astype(np.float32)
    mon.set_reference(mon.preprocess(bg.astype(np.uint8)))
    for k in range(300):  # +60 niveaux en 2 min 30 (lever du jour, nuage qui passe)
        cur = mon.preprocess(np.clip(bg + 0.2 * k, 0, 255).astype(np.uint8))
        mon.blend_reference(cur, rules.background_alpha)
    res = mon.detect_changes(cur)
    assert res.blobs == [] and not res.global_change


# -- E3 : hystérésis de surface -------------------------------------------------------------------------
def test_weak_blobs_listed_separately(zones, rules):
    mon = SceneMonitor(zones, rules, W, H)
    bg = background()
    mon.set_reference(mon.preprocess(bg))
    res = mon.detect_changes(mon.preprocess(with_rect(bg, SMALL, 230)))
    assert res.blobs == [] and len(res.weak_blobs) == 1
    res = mon.detect_changes(mon.preprocess(with_rect(bg, BIG, 230)))
    assert len(res.blobs) == 1 and len(res.weak_blobs) == 1


def _shrinking(zones, rules):
    bg = background()
    sim = Sim(zones, rules).run(bg, 10)
    sim.run(with_rect(bg, BIG, 230), 10)  # le candidat naît
    sim.run(with_rect(bg, SMALL, 230), 90)  # puis sa tache passe sous le minimum (lumière, ombre)
    return sim


def test_candidate_kept_when_its_blob_drops_below_minimum(zones, rules):
    assert len(_shrinking(zones, rules).confirmed) == 1


def test_without_hysteresis_candidate_expires(zones, rules):
    assert _shrinking(zones, rules.model_copy(update={"keep_area_factor": 1.0})).confirmed == []


def test_small_object_alone_never_creates_a_candidate(zones, rules):
    bg = background()
    sim = Sim(zones, rules).run(bg, 10)
    sim.run(with_rect(bg, SMALL, 230), 120)
    assert sim.confirmed == [] and sim.engine.candidates == []
