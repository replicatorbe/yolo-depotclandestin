"""Spec 017 : calage par côté de sortie, mesuré sur les départs × lectures (plaques fictives)."""

import random
from datetime import datetime, timedelta

from depotwatch.services.plate_calibration import calibrate_sides
from depotwatch.services.plates import PlateRead

T0 = datetime(2026, 12, 14, 8, 0).astimezone()


def read(t, direction, text="1AAA001"):
    return PlateRead("anpr", f"c{t}", T0 + timedelta(seconds=t), text, "BEL", direction, 0.8, None, None)


def synthetic(n_left=200, n_right=200, n_bottom=10, cover=0.6, seed=1):
    rnd = random.Random(seed)
    deps, reads, t = [], [], 0.0
    for side, n, direction, offset in (("gauche", n_left, 3, -2), ("droite", n_right, 2, -8), ("bas", n_bottom, 2, -8)):
        for _ in range(n):
            t += rnd.uniform(60, 200)
            deps.append({"departure": T0 + timedelta(seconds=t), "side": side})
            if rnd.random() < cover:
                reads.append(read(t + offset + rnd.uniform(-1, 1), direction))
    for _ in range(int(t * 0.006)):  # trafic non lié, dans les deux sens
        reads.append(read(rnd.uniform(0, t), rnd.choice((2, 3))))
    return deps, reads


def test_each_side_gets_its_own_direction_offset_and_narrow_window():
    deps, reads = synthetic()
    cal = calibrate_sides(deps, reads)
    g, d = cal["gauche"], cal["droite"]
    assert g.ok and g.direction == 3 and abs(g.offset_s + 2) <= 1 and g.half_window_s <= 3
    assert d.ok and d.direction == 2 and abs(d.offset_s + 8) <= 1 and d.half_window_s <= 3
    assert 0.45 <= g.coverage <= 0.75 and g.noise < 0.05


def test_side_with_too_few_departures_is_not_calibrated():
    deps, reads = synthetic()
    b = calibrate_sides(deps, reads)["bas"]
    assert not b.ok and "départs" in b.reason


def test_no_reads_no_calibration():
    assert calibrate_sides([{"departure": T0, "side": "gauche"}], []) == {}


def test_uncorrelated_reads_are_not_a_calibration():
    rnd = random.Random(3)
    deps = [{"departure": T0 + timedelta(seconds=100 * i), "side": "gauche"} for i in range(200)]
    reads = [read(rnd.uniform(0, 20000), 3) for _ in range(150)]
    assert not calibrate_sides(deps, reads)["gauche"].ok
