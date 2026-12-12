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

    def __init__(self, zones, rules):
        self.monitor = SceneMonitor(zones, rules, W, H)
        self.engine = DepositEngine(self.monitor, rules)
        self.t = T0
        self.confirmed = []
        self.removed = []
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
