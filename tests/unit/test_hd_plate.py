"""Spec 018 : vote caractère par caractère, formats belges, croisement avec la caméra de plaques (fictif)."""

from datetime import datetime

from depotwatch.services.hd_plate import (
    HdPlate,
    PlateReading,
    compatible,
    fits,
    fuse,
    normalize,
    vote,
)
from depotwatch.services.plates import PlateRead

T = datetime(2026, 12, 14, 11, 40).astimezone()


def rd(text, conf=0.99, weak=None):
    c = [conf] * len(text)
    for i, v in (weak or {}).items():
        c[i] = v
    return PlateReading(text, c)


def anpr(text):
    return PlateRead("anpr", text, T, text, "BEL", 3, 0.8, None, None)


def test_belgian_formats_and_confusions():
    assert fits("1ABC123", "BE") and fits("ABC123", "BE-ancien") and fits("123ABC", "BE-ancien-2")
    assert not fits("0ABC123", "BE")
    assert normalize("1A8C12O", "BE") == "1ABC120"  # 8→B en position lettre, O→0 en position chiffre
    assert normalize("A8C123", "BE-ancien") == "ABC123"


def test_vote_marks_unstable_character_as_unknown():
    """Cas réel n° 12 (fictif) : le 4e caractère varie d'une image à l'autre, faible confiance."""
    readings = [
        rd("1ABX123", weak={3: 0.76}),
        rd("1ABX123", weak={3: 0.87}),
        rd("1ABY123"),
        rd("1ABY123", weak={3: 0.37}),
        rd("1ABV123", weak={3: 0.61}),
    ]
    hd = vote(readings)
    assert hd.pattern == "1AB?123" and hd.fmt == "BE" and hd.uncertain == 1 and hd.frames == 5
    assert hd.display() == "1-AB?-123"


def test_vote_corrects_ocr_confusions_with_format():
    hd = vote([rd("1ABC123"), rd("1A8C123"), rd("1ABC12З".replace("З", "3")), rd("IABC123")])
    assert hd.pattern == "1ABC123" and hd.uncertain == 0


def test_too_few_or_discordant_readings_give_no_sure_character():
    assert vote([rd("1ABC123")]) is None
    assert vote([rd("1ABC123"), rd("2XYZ987"), rd("3QRS456")]) is None  # trois véhicules, une lecture chacun


def test_low_confidence_everywhere_is_unknown():
    hd = vote([rd("1ABC123", conf=0.6)] * 4)
    assert hd.pattern == "???????"


def test_old_belgian_plate():
    hd = vote([rd("ABC123")] * 4)
    assert hd.fmt == "BE-ancien" and hd.display() == "ABC-123"


def test_compatible_only_on_sure_positions():
    assert compatible("1AB?123", "1-ABX-123", "BE")
    assert not compatible("1AB?123", "1ACX123", "BE")
    assert not compatible("1AB?123", "ABX123", "BE")


def test_fuse_two_sources_identify():
    hd = HdPlate("1AB?123", "BE", 5, 5, 0.97)
    v = fuse(hd, [anpr("1ABX123"), anpr("2ZZZ999")], [anpr("1ABX123")])
    assert v.level == "identifié-2" and v.best.text == "1ABX123"


def test_fuse_partial_never_guesses_and_lists_passages():
    hd = HdPlate("1AB?123", "BE", 5, 5, 0.97)
    earlier = anpr("1ABQ123")
    v = fuse(hd, [], [earlier, anpr("1ACX123")])
    assert v.level == "partielle" and v.best is None and v.passages == [earlier]


def test_fuse_two_compatible_at_departure_is_not_identified():
    hd = HdPlate("1AB?123", "BE", 5, 5, 0.97)
    assert fuse(hd, [anpr("1ABX123"), anpr("1ABY123")], []).level == "partielle"


def test_fuse_full_hd_reading():
    hd = HdPlate("1ABC123", "BE", 6, 6, 0.98)
    assert fuse(hd, [], []).level == "lue-hd"
    assert fuse(hd, [anpr("2XYZ987")], []).level == "lue-hd"  # trafic de la rue : ne contredit rien
    assert fuse(HdPlate("1ABC123", None, 6, 6, 0.98), [], []).level == "partielle"  # format inconnu


def test_other_vehicle_readings_do_not_spoil_the_vote():
    """Cas réel : une voiture plus proche passe dans le recadrage ; ses lectures sont mises à part."""
    readings = [rd("1ABC123")] * 8 + [rd("2XYZ987")] * 3 + [rd("1ABC128", weak={6: 0.5})]
    hd = vote(readings)
    assert hd.pattern == "1ABC123" and hd.frames == 9


def test_unreadable_pattern_matches_nothing():
    hd = HdPlate("???????", "BE", 9, 9, 0.0)
    v = fuse(hd, [anpr("1ABX123")], [anpr("1ABX123")])
    assert v.level == "aucune" and not v.window_compatible and not v.passages
