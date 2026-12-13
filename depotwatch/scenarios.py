"""Rejeu de scénarios de référence pour mesurer la fiabilité de l'identification du véhicule.

Une « erreur » est un verdict « identifié » sur une mauvaise plaque, ou une identification annoncée là où
le scénario attend « incertain » ou « aucun ». C'est ce qui doit rester à zéro.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import yaml

from depotwatch.config import PlatesConfig
from depotwatch.services.plates import PlateRead
from depotwatch.services.vehicle_match import ReadInfo, VehicleVisit, match_vehicle

T0 = datetime(2026, 1, 1, 12, 0).astimezone()


def _at(s: float) -> datetime:
    return T0 + timedelta(seconds=float(s))


def run_scenarios(path: Path) -> dict:
    data = yaml.safe_load(Path(path).read_text())
    base_cfg = (data.get("defaults") or {}).get("cfg", {})
    report = {"total": 0, "ok": 0, "identified_ok": 0, "wrong": 0, "failed": 0, "details": []}
    for sc in data["scenarios"]:
        cfg = PlatesConfig(**{**base_cfg, **(sc.get("cfg") or {})})
        v = sc.get("visit")
        visit = None
        if v:
            visit = VehicleVisit(
                _at(v["arrival"]), _at(v["departure"]), v.get("label"), tuple(v["color"]) if v.get("color") else None
            )
        reads, infos = [], {}
        for i, r in enumerate(sc.get("reads", [])):
            car = f"{i}"
            reads.append(
                PlateRead(
                    "scenario",
                    car,
                    _at(r["t"]),
                    str(r["text"]),
                    "BEL",
                    r.get("direction"),
                    r.get("conf", 0.8),
                    None,
                    None,
                )
            )
            infos[car] = ReadInfo(r.get("label"), tuple(r["color"]) if r.get("color") else None)
        verdict = match_vehicle(visit, reads, [_at(d) for d in sc.get("departures", [])], cfg, infos)
        exp = sc["expect"]
        plate = verdict.best.read.text if verdict.best else None
        wrong = verdict.level == "identifié" and (exp.get("plate") is None or plate != str(exp["plate"]))
        ok = verdict.level == exp["verdict"] and (exp.get("plate") is None or plate == str(exp["plate"]))
        report["total"] += 1
        report["ok"] += ok
        report["wrong"] += wrong
        report["failed"] += (not ok) and not wrong
        report["identified_ok"] += ok and verdict.level == "identifié"
        report["details"].append(
            {
                "name": sc["name"],
                "expected": exp["verdict"],
                "got": verdict.level,
                "plate_ok": exp.get("plate") is None or plate == str(exp["plate"]),
                "evidence": verdict.best.evidence if verdict.best else None,
                "ok": ok,
                "wrong": wrong,
            }
        )
    return report


def report_text(rep: dict) -> str:
    lines = [
        f"{rep['total']} scénario(s) : {rep['ok']} conformes, {rep['identified_ok']} identifications correctes, "
        f"{rep['wrong']} ERREUR(S) d'identification, {rep['failed']} écart(s) de verdict"
    ]
    for d in rep["details"]:
        flag = "OK " if d["ok"] else ("ERREUR" if d["wrong"] else "écart")
        lines.append(f"  [{flag}] {d['name']} : attendu {d['expected']}, obtenu {d['got']}")
    return "\n".join(lines)
