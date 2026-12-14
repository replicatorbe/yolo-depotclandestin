from datetime import datetime, timedelta
from pathlib import Path

import pytest

from depotwatch.config import PlatesConfig
from depotwatch.scenarios import run_scenarios
from depotwatch.services.plates import PlateRead
from depotwatch.services.vehicle_match import (
    ReadInfo,
    VehicleVisit,
    edit_distance,
    match_vehicle,
    type_group,
    verdict_summary,
)

T0 = datetime(2026, 12, 13, 14, 40).astimezone()
SCENARIOS = Path(__file__).resolve().parents[1] / "data" / "plate_scenarios.yaml"


def at(s):
    return T0 + timedelta(seconds=s)


def r(s, text, direction, car=None):
    return PlateRead("anpr", car or f"{text}-{s}", at(s), text, "BEL", direction, 0.8, None, None)


def test_reference_scenarios_have_zero_wrong_identification():
    rep = run_scenarios(SCENARIOS)
    assert rep["wrong"] == 0, rep["details"]
    assert rep["failed"] == 0, rep["details"]
    assert rep["identified_ok"] >= 3


def test_round_trip_evidence_and_verdict():
    cfg = PlatesConfig(offset_s=13, tolerance_s=20, direction=2)
    visit = VehicleVisit(at(0), at(120), "car")
    reads = [r(-12, "1AAA001", 3), r(133, "1AAA001", 2), r(129, "1BBB002", 2)]
    v = match_vehicle(visit, reads, [at(120)], cfg, {})
    assert v.level == "identifié" and v.best.read.text == "1AAA001"
    assert v.best.evidence["aller_retour"] == "✓"
    other = next(m for m in v.matches if m.read.text == "1BBB002")
    assert other.evidence["aller_retour"] == "—"


def test_inconsistent_gap_is_not_a_round_trip():
    cfg = PlatesConfig(offset_s=13, tolerance_s=20, direction=2)
    visit = VehicleVisit(at(0), at(600), "car")  # stationnement de 10 min
    reads = [r(-12, "1AAA001", 3), r(613, "1AAA001", 2)]
    assert match_vehicle(visit, reads, [at(600)], cfg, {}).best.evidence["aller_retour"] == "✓"
    short = [r(-12, "1AAA001", 3), r(613, "1AAA001", 2)]
    visit_short = VehicleVisit(at(0), at(60), "car")  # stationnement observé 1 min, lectures à 10 min
    v = match_vehicle(visit_short, short, [at(60)], cfg, {})
    assert v.level == "aucun" or v.best.evidence["aller_retour"] != "✓"


def test_type_groups_and_distance():
    assert type_group("car") == type_group("truck")  # monospace : car ou truck selon l'angle
    assert type_group("motorcycle") != type_group("car")
    assert edit_distance("1AAA001", "1AAA0O1") == 1 and edit_distance("1AAA001", "1BBB002") > 1


def test_color_neutral_without_color_and_contradiction_blocks_identification():
    cfg = PlatesConfig(offset_s=13, tolerance_s=20, direction=2)
    visit = VehicleVisit(at(0), at(120), "car", color=(60.0, 60.0, 30.0))
    reads = [r(-12, "1RRR012", 3), r(133, "1RRR012", 2)]
    infos = {reads[1].car_id: ReadInfo(None, (50.0, -40.0, -30.0))}
    v = match_vehicle(visit, reads, [at(120)], cfg, infos)
    assert v.best.evidence["couleur"] == "✗" and v.level != "identifié"
    v2 = match_vehicle(VehicleVisit(at(0), at(120), "car"), reads, [at(120)], cfg, {})
    assert v2.best.evidence["couleur"] == "—" and v2.level == "identifié"


def test_summary_has_verdict_not_plate():
    cfg = PlatesConfig(offset_s=13, tolerance_s=20, direction=2)
    v = match_vehicle(
        VehicleVisit(at(0), at(120), "car"), [r(-12, "1ZZZ999", 3), r(133, "1ZZZ999", 2)], [at(120)], cfg, {}
    )
    s = verdict_summary(v)
    assert "identifié" in s and "1ZZZ999" not in s


@pytest.mark.parametrize("level", ["identifié", "probable", "incertain", "aucun"])
def test_summary_levels(level):
    from depotwatch.services.vehicle_match import Verdict

    assert level in verdict_summary(Verdict(level, None, []))


def test_stress_random_traffic_never_wrongly_identified():
    """500 scénarios aléatoires : trafic dense, autres véhicules qui stationnent, lectures manquées ou erronées."""
    import random
    import string

    rnd = random.Random(42)
    cfg = PlatesConfig(offset_s=13, tolerance_s=20, direction=2)

    def plate():
        return "1" + "".join(rnd.choices(string.ascii_uppercase, k=3)) + "".join(rnd.choices(string.digits, k=3))

    stats = {"identifié": 0, "probable": 0, "incertain": 0, "aucun": 0}
    for _ in range(500):
        dwell = rnd.uniform(40, 900)
        visit = VehicleVisit(at(0), at(dwell), "car")
        target = plate()
        reads, departures = [], [at(dwell)]
        if rnd.random() < 0.85:  # arrivée lue
            t = target if rnd.random() < 0.9 else target[:-1] + "X"  # parfois un caractère mal lu
            reads.append(r(-rnd.uniform(5, 30), t, 3))
        if rnd.random() < 0.95:  # départ lu
            reads.append(r(dwell + rnd.uniform(8, 20), target, 2))
        for _ in range(rnd.randint(0, 12)):  # trafic de passage, une seule lecture
            reads.append(r(rnd.uniform(-200, dwell + 200), plate(), rnd.choice([2, 3])))
        for _ in range(rnd.randint(0, 2)):  # autres véhicules stationnés ailleurs, aller-retour à d'autres heures
            other, a = plate(), rnd.uniform(-600, dwell)
            b = a + rnd.uniform(60, 1200)
            reads += [r(a - 15, other, 3), r(b + 13, other, 2)]
            departures.append(at(b))
        v = match_vehicle(visit, reads, departures, cfg, {})
        stats[v.level] += 1
        if v.level == "identifié":
            assert v.best.read.text == target, (v.best.evidence, target)
    assert stats["identifié"] > 250  # l'aller-retour suffit dans la majorité des cas


def test_agent_designates_the_parked_vehicle_of_a_recorded_deposit(tmp_path):
    """Cas réel : le suivi avait lié une voiture de passage ; l'agent désigne la voiture garée, le verdict suit."""
    from depotwatch.models.domain import Deposit, DepositStatus
    from depotwatch.models.repository import DepositRepository
    from depotwatch.services.evidence import EvidenceStore
    from depotwatch.services.reidentify import candidate_vehicles, reidentify

    repo = DepositRepository(tmp_path / "db.sqlite3")
    store = EvidenceStore(tmp_path / "ev")
    cfg = PlatesConfig(offset_s=13, tolerance_s=20, direction=2)
    dep = Deposit(
        "cam1", DepositStatus.TRUE_POSITIVE, at(100), at(400), [0.5, 0.3, 0.6, 0.4], 0.007, at(400),
        visit_start=at(0), visit_end=at(150),
        verification="auteur probable : personne · véhicule : aucun (pas de véhicule lié ou pas de plaque compatible)",
        plate_verdict="aucun",
    )  # fmt: skip
    repo.add(dep)
    repo.add_departure("cam1", at(98), "droite", at(94), "car")  # voiture de passage
    repo.add_departure("cam1", at(144), "gauche", at(0), "car")  # voiture garée de l'auteur
    for read in (r(-12, "1AAA001", 3), r(157, "1AAA001", 2), r(90, "1BBB002", 2)):
        repo.add_plate(read)
    cands = candidate_vehicles(repo, dep)
    assert [c["side"] for c in cands] == ["droite", "gauche"] and all("text" not in c for c in cands)
    v = reidentify(repo, store, cfg, dep, cands[1]["id"])
    assert v.level == "identifié" and v.best.read.text == "1AAA001"
    again = repo.get(dep.id)
    assert again.plate_verdict == "identifié" and "1AAA001" not in again.verification
    assert "véhicule : aucun" not in again.verification and "désigné par un agent" in again.verification
    assert repo.deposit_plates(dep.id)[0]["read"].text == "1AAA001"
    with pytest.raises(ValueError):
        reidentify(repo, store, cfg, dep, 9999)
