from datetime import timedelta

import numpy as np

from depotwatch.models.domain import BBox
from depotwatch.services.deposit_engine import DepositEngine, SceneState
from depotwatch.services.scene_monitor import SceneMonitor
from tests.conftest import T0, H, W, background, car, person, times, with_rect

OBJ = (100, 220, 160, 280)
PERSON_BOX = (90, 120, 150, 300)


class Sim:
    """Petit simulateur : rejoue des images et des détections dans le moteur."""

    def __init__(self, zones, rules, verification=None):
        self.monitor = SceneMonitor(zones, rules, W, H)
        self.engine = DepositEngine(self.monitor, rules, verification)
        self.t = T0
        self.confirmed = []
        self.removed = []
        self.rejected = []
        self.quality_events = []
        self.states = []

    def run(self, frame, seconds, detections=()):
        gray = self.monitor.preprocess(frame)
        for ts in times(self.t, seconds):
            res = self.engine.step(gray, ts, list(detections))
            self.states.append(res.state)
            for ev in res.confirmed:
                self.confirmed.append(ev)
                self.engine.add_active(len(self.confirmed), ev.candidate.bbox, gray)
            self.removed += res.removed
            self.rejected += res.rejected
            if res.quality_event:
                self.quality_events.append(res.quality_event)
        self.t += timedelta(seconds=seconds)
        return self


def test_warmup_then_calm(zones, rules):
    sim = Sim(zones, rules).run(background(), 5)
    assert sim.states[0] == SceneState.WARMING_UP
    assert sim.states[-1] == SceneState.CALM


def test_deposit_left_behind_is_confirmed_once(zones, rules):
    bg, dirty = background(), with_rect(background(), OBJ, 230)
    sim = Sim(zones, rules).run(bg, 10)
    sim.run(with_rect(dirty, PERSON_BOX, 40), 10, [person(PERSON_BOX)])  # dépose
    sim.run(dirty, 90)  # repart, l'objet reste
    assert len(sim.confirmed) == 1
    ev = sim.confirmed[0]
    assert ev.visit is not None and ev.visit.has_person
    assert ev.candidate.bbox.iou(BBox(*OBJ)) > 0.6
    sim.run(dirty, 60)
    assert len(sim.confirmed) == 1  # pas de doublon


def test_person_passing_without_leaving_anything(zones, rules):
    bg = background()
    sim = Sim(zones, rules).run(bg, 10)
    sim.run(with_rect(bg, PERSON_BOX, 40), 10, [person(PERSON_BOX)])
    sim.run(bg, 120)
    assert sim.confirmed == []


def test_object_taken_back_before_static_delay(zones, rules):
    bg, dirty = background(), with_rect(background(), OBJ, 230)
    sim = Sim(zones, rules).run(bg, 10)
    sim.run(dirty, 30)  # présent 30 s < 60 s
    sim.run(bg, 60)
    assert sim.confirmed == []


def test_no_decision_while_person_stays(zones, rules):
    dirty = with_rect(background(), OBJ, 230)
    sim = Sim(zones, rules).run(background(), 10)
    sim.run(with_rect(dirty, PERSON_BOX, 40), 120, [person(PERSON_BOX)])
    assert sim.confirmed == []
    assert sim.states[-1] == SceneState.OCCUPIED
    sim.run(dirty, 80)
    assert len(sim.confirmed) == 1


def test_lighting_change_does_not_alert(zones, rules):
    bg = background()
    brighter = np.clip(bg.astype(np.int16) + 70, 0, 255).astype(np.uint8)
    sim = Sim(zones, rules).run(bg, 10)
    sim.run(brighter, 120)
    assert sim.confirmed == []


def test_parked_vehicle_is_not_a_deposit(zones, rules):
    bg = background()
    car_box = (150, 170, 400, 330)
    parked = with_rect(bg, car_box, 25)
    sim = Sim(zones, rules).run(bg, 10)
    sim.run(parked, 150, [car(car_box)])
    assert sim.confirmed == []


def test_removed_deposit_is_reported(zones, rules):
    bg, dirty = background(), with_rect(background(), OBJ, 230)
    sim = Sim(zones, rules).run(bg, 10)
    sim.run(dirty, 80)
    assert len(sim.confirmed) == 1
    sim.run(bg, 30)
    assert sim.removed == [1]
    sim.run(bg, 30)
    assert len(sim.confirmed) == 1  # la région est revenue dans la référence


def test_second_deposit_elsewhere_creates_new_alert(zones, rules):
    bg = background()
    one = with_rect(bg, OBJ, 230)
    two = with_rect(one, (300, 250, 360, 320), 15)
    sim = Sim(zones, rules).run(bg, 10)
    sim.run(one, 80)
    sim.run(two, 80)
    assert len(sim.confirmed) == 2


def test_no_decision_while_unloading_vehicle_stays(zones, rules):
    """Cas réel : la personne qui décharge n'est pas vue en continu (cachée par le véhicule)."""
    bg = background()
    car_box = (300, 170, 560, 330)
    with_car = with_rect(bg, car_box, 25)
    dirty_with_car = with_rect(with_car, OBJ, 230)
    sim = Sim(zones, rules).run(bg, 10)
    sim.run(with_car, 5, [car(car_box)])
    sim.run(with_rect(dirty_with_car, PERSON_BOX, 40), 5, [car(car_box), person(PERSON_BOX)])
    sim.run(dirty_with_car, 120, [car(car_box)])  # personne invisible, véhicule toujours là
    assert sim.confirmed == []
    assert sim.states[-1] == SceneState.OCCUPIED
    sim.run(with_rect(bg, OBJ, 230), 80)  # le véhicule repart, l'objet reste
    assert len(sim.confirmed) == 1


# --- 002 : réapprentissage stable et vérification avant confirmation ----------------------

STICK = (60, 200, 70, 260)


def headlights(bg):
    """Phares : toute l'image éclaircie, un piquet très éclairé."""
    lit = np.clip(bg.astype(np.int16) + 80, 0, 255).astype(np.uint8)
    return with_rect(lit, STICK, 250)


def test_headlights_do_not_create_a_ghost_deposit(zones, rules, verification):
    bg = background()
    sim = Sim(zones, rules, verification).run(bg, 30)
    sim.run(headlights(bg), 1)  # phares
    sim.run(with_rect(bg, STICK, 250), 1)  # seul le piquet est encore éclairé
    sim.run(bg, 150)
    assert sim.confirmed == []
    assert SceneState.RELEARNING in sim.states


def test_headlights_without_verification_relearn_alone_suffices(zones, rules):
    bg = background()
    sim = Sim(zones, rules, None).run(bg, 30)
    sim.run(headlights(bg), 1)
    sim.run(with_rect(bg, STICK, 250), 1)
    sim.run(bg, 150)
    assert sim.confirmed == []


def test_deposit_still_detected_after_relearning(zones, rules, verification):
    bg, dirty = background(), with_rect(background(), OBJ, 230)
    sim = Sim(zones, rules, verification).run(bg, 30)
    sim.run(headlights(bg), 2)
    sim.run(bg, 20)
    assert sim.states[-1] == SceneState.CALM
    sim.run(dirty, 90)
    assert len(sim.confirmed) == 1


def test_stream_gap_triggers_relearning(zones, rules, verification):
    bg = background()
    changed = bg.copy()
    for x in (80, 200, 320):  # changement partiel (aube) sous le seuil global
        changed = with_rect(changed, (x, 200, x + 40, 240), 200)
    sim = Sim(zones, rules, verification).run(bg, 30)
    sim.t += timedelta(minutes=10)  # coupure du flux
    sim.run(changed, 1)
    assert sim.states[-1] == SceneState.RELEARNING
    sim.run(changed, 150)
    assert sim.confirmed == []


def test_relearning_keeps_active_deposits(zones, rules, verification):
    bg, dirty = background(), with_rect(background(), OBJ, 230)
    sim = Sim(zones, rules, verification).run(bg, 30)
    sim.run(dirty, 90)
    assert len(sim.confirmed) == 1
    sim.run(headlights(dirty), 2)
    sim.run(dirty, 60)
    assert len(sim.confirmed) == 1 and sim.removed == []
    assert 1 in sim.engine.active


def test_ghost_from_reference_is_rejected_and_absorbed(zones, rules, verification):
    bg, dirty = background(), with_rect(background(), OBJ, 230)
    sim = Sim(zones, rules, verification).run(dirty, 30)  # la référence contient l'objet
    sim.run(bg, 100)  # l'objet n'est plus là : fantôme
    assert sim.confirmed == []
    assert any(r.reason == "ghost" for r in sim.rejected)
    sim.run(bg, 100)
    assert sim.confirmed == []
    assert len(sim.rejected) == 1  # absorbé : pas de rejet répété


def test_ghost_confirmed_without_verification_documents_the_cause(zones, rules):
    bg, dirty = background(), with_rect(background(), OBJ, 230)
    sim = Sim(zones, rules, None).run(dirty, 30)
    sim.run(bg, 100)
    assert len(sim.confirmed) == 1  # comportement d'origine : fausse alerte


def test_region_matching_history_is_rejected(zones, rules, verification):
    bg = background()
    sim = Sim(zones, rules, verification).run(bg, 120)
    x1, y1, x2, y2 = OBJ
    sim.monitor.reference[y1:y2, x1:x2] = 140  # référence corrompue localement, sans contour net
    sim.run(bg, 100)
    assert sim.confirmed == []
    assert any(r.reason == "already_there" for r in sim.rejected)


# --- 004 : ombre, stabilité, image dégradée ------------------------------------------------


def gravel(seed=3):
    """Sol texturé comme du gravier de jour (écart-type ≈ 6 après prétraitement, mesuré sur site)."""
    rng = np.random.default_rng(seed)
    base = background()[:, :, 0].astype(np.float32)
    g = np.clip(base + rng.normal(0, 22, base.shape), 0, 255).astype(np.uint8)
    return np.dstack([g, g, g])


def test_moving_shadow_is_not_a_deposit(zones, rules, verification):
    bg = gravel()
    shadow = bg.copy()
    x1, y1, x2, y2 = OBJ
    shadow[y1:y2, x1:x2] = (shadow[y1:y2, x1:x2] * 0.55).astype(np.uint8)
    sim = Sim(zones, rules, verification).run(bg, 30)
    sim.run(shadow, 100)
    assert sim.confirmed == []
    assert any(r.reason == "lighting" for r in sim.rejected)


def test_flickering_region_is_rejected_as_unstable(zones, rules, verification):
    bg = background()
    a, b = with_rect(bg, OBJ, 230), with_rect(bg, OBJ, 25)
    sim = Sim(zones, rules, verification).run(bg, 30)
    for _ in range(10):  # le contenu change toutes les 5 s
        sim.run(a, 5).run(b, 5)
    assert sim.confirmed == []
    assert any(r.reason == "unstable" for r in sim.rejected)


def test_no_confirmation_while_image_is_degraded(zones, rules, verification):
    import cv2

    bg, dirty = background(), with_rect(background(), OBJ, 230)
    sim = Sim(zones, rules, verification).run(bg, 40)
    fog = cv2.GaussianBlur(dirty, (0, 0), 12)
    fog = cv2.addWeighted(fog, 0.3, np.full_like(fog, 128), 0.7, 0)
    sim.run(fog, 150)
    assert SceneState.DEGRADED in sim.states
    assert sim.confirmed == []
    sim.run(bg, 60)  # retour à la normale
    assert sim.states[-1] in (SceneState.CALM, SceneState.RELEARNING)
    assert any(e == "degraded" for e in sim.quality_events) and any(e == "restored" for e in sim.quality_events)
