"""Identification fiable de la plaque du véhicule d'un dépôt parmi plusieurs passages.

Le véhicule d'un dépôt s'arrête : sa plaque doit être lue à l'aller (juste avant son arrivée près des
bulles) puis au retour (juste après son départ). Le trafic de passage n'a pas ce comportement. À cet indice
décisif s'ajoutent l'ordre de passage, le type et (de jour) la couleur du véhicule.

Le verdict préfère l'incertitude à une fausse certitude :
- « identifié » : exactement un candidat avec un aller-retour exact, sans type, couleur ni ordre contradictoires ;
- « probable »  : un candidat seul ou nettement en tête, sans indice contradictoire ;
- « incertain » : sinon ;
- « aucun »     : pas de véhicule lié ou pas de plaque compatible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import cv2
import numpy as np

from depotwatch.config import PlatesConfig

ARRIVAL_WINDOW = (-120.0, 15.0)  # secondes autour de l'arrivée, tant que le délai d'arrivée n'est pas calé
LOOKBACK_S = 900.0  # recherche d'une même plaque lue ailleurs (aller-retour incohérent)
ORDER_WINDOW_S = 90.0
MARGIN = 1.5  # écart de score exigé pour « probable »
GROUPS = {"car": "auto", "truck": "auto", "bus": "bus", "motorcycle": "deux-roues", "bicycle": "deux-roues"}


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def type_group(label: str | None) -> str | None:
    """Une monospace est tantôt « car », tantôt « truck » selon l'angle : même groupe « auto »."""
    return GROUPS.get(label) if label else None


def color_signature(crop: np.ndarray | None) -> tuple[float, float, float] | None:
    """Couleur moyenne (Lab) du centre du véhicule ; None si l'image est en noir et blanc (infrarouge)."""
    if crop is None or crop.size == 0 or crop.ndim != 3:
        return None
    h, w = crop.shape[:2]
    c = crop[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128
    if float(np.sqrt(a**2 + b**2).mean()) < 6:
        return None
    return float(L.mean()), float(a.mean()), float(b.mean())


@dataclass(slots=True)
class VehicleVisit:
    arrival: datetime
    departure: datetime
    label: str | None = None
    color: tuple[float, float, float] | None = None
    side: str | None = None  # côté de sortie de l'image des bulles (gauche, droite, bas)


@dataclass(slots=True)
class ReadInfo:
    label: str | None = None
    color: tuple[float, float, float] | None = None


@dataclass(slots=True)
class Match:
    read: object  # PlateRead
    score: float
    evidence: dict = field(default_factory=dict)
    arrival_read: object | None = None


@dataclass(slots=True)
class Verdict:
    level: str  # identifié | probable | incertain | aucun
    best: Match | None
    matches: list[Match]
    reason: str = ""


def _arrival_window(visit: VehicleVisit, cfg: PlatesConfig) -> tuple[datetime, datetime]:
    if cfg.arrival_offset_s is not None:
        lo, hi = cfg.arrival_offset_s - cfg.tolerance_s, cfg.arrival_offset_s + cfg.tolerance_s
    else:
        lo, hi = ARRIVAL_WINDOW
    return visit.arrival + timedelta(seconds=lo), visit.arrival + timedelta(seconds=hi)


def _opposite(direction: int | None, cfg: PlatesConfig, ref: int | None) -> bool:
    """Vrai si `direction` peut être le sens d'arrivée (différent du sens de départ quand on le connaît)."""
    dep = cfg.direction if cfg.direction is not None else ref
    return direction is None or dep is None or direction != dep


def match_vehicle(
    visit: VehicleVisit | None,
    reads: list,
    departures: list,
    cfg: PlatesConfig,
    infos: dict[str, ReadInfo],
    side_cal=None,
) -> Verdict:
    """`departures` : heures de départ, ou couples (heure, côté). `side_cal` : calage du côté de sortie du
    véhicule (spec 017) ; s'il est fourni, la plaque n'est cherchée que dans sa fenêtre étroite et son sens,
    et un côté non calé ne donne jamais mieux que « incertain »."""
    if visit is None:
        return Verdict("aucun", None, [], "pas de véhicule lié au dépôt")
    sided = [d if isinstance(d, tuple) else (d, None) for d in departures]
    departures = [d for d, _ in sided]
    calibrated = side_cal is not None and side_cal.ok
    if calibrated:
        cfg = cfg.model_copy(
            update={
                "offset_s": side_cal.offset_s,
                "tolerance_s": side_cal.half_window_s,
                "direction": side_cal.direction,
            }
        )
    dep_lo = visit.departure + timedelta(seconds=cfg.offset_s - cfg.tolerance_s)
    dep_hi = visit.departure + timedelta(seconds=cfg.offset_s + cfg.tolerance_s)
    cands = [
        r
        for r in reads
        if dep_lo <= r.ts <= dep_hi and (cfg.direction is None or r.direction is None or r.direction == cfg.direction)
    ]
    if not cands:
        why = "aucune lecture de plaque au départ du véhicule"
        if calibrated:
            why += f" (ce côté est lu pour {round(side_cal.coverage * 100)} % des véhicules)"
        return Verdict("aucun", None, [], why)
    # autres véhicules sortis du même côté au même moment : leurs plaques tombent dans la même fenêtre
    competing = [
        d
        for d, sd in sided
        if d != visit.departure
        and (sd is None or visit.side is None or sd == visit.side)
        and abs((d - visit.departure).total_seconds()) <= 2 * cfg.tolerance_s
    ]
    a_lo, a_hi = _arrival_window(visit, cfg)

    # ordre de passage : rang du départ du véhicule parmi les départs voisins, rang des lectures au départ
    deps = sorted(d for d in departures if abs((d - visit.departure).total_seconds()) <= ORDER_WINDOW_S)
    if visit.departure not in deps:
        deps = sorted([*deps, visit.departure])
    order: dict[str, str] = {}
    if len(deps) >= 2:
        lo = deps[0] + timedelta(seconds=cfg.offset_s - cfg.tolerance_s)
        hi = deps[-1] + timedelta(seconds=cfg.offset_s + cfg.tolerance_s)
        window = sorted(
            (
                r
                for r in reads
                if lo <= r.ts <= hi and (cfg.direction is None or r.direction is None or r.direction == cfg.direction)
            ),
            key=lambda r: r.ts,
        )
        if len(window) == len(deps):
            rank = deps.index(visit.departure)
            for i, r in enumerate(window):
                order[r.car_id] = "✓" if i == rank else "✗"

    matches: list[Match] = []
    for c in cands:
        ev: dict = {}
        delta = (c.ts - visit.departure).total_seconds()
        ev["écart_s"] = round(delta, 1)
        # aller-retour
        same_dir_ok = [r for r in reads if r is not c and _opposite(r.direction, cfg, c.direction)]
        in_win = [r for r in same_dir_ok if a_lo <= r.ts <= a_hi]
        exact = [r for r in in_win if r.text == c.text]
        close = [r for r in in_win if edit_distance(r.text, c.text) == 1]
        elsewhere = [
            r
            for r in same_dir_ok
            if r.text == c.text
            and not (a_lo <= r.ts <= a_hi)
            and visit.arrival - timedelta(seconds=LOOKBACK_S) <= r.ts <= visit.departure + timedelta(seconds=60)
        ]
        arrival_read = None
        if exact:
            ev["aller_retour"], arrival_read = "✓", exact[0]
        elif close:
            ev["aller_retour"], arrival_read = "≈", close[0]
        elif elsewhere:
            ev["aller_retour"] = "✗"
        else:
            ev["aller_retour"] = "—"
        ev["ordre"] = order.get(c.car_id, "—")
        # type et couleur
        info = infos.get(c.car_id, ReadInfo())
        gv, gr = type_group(visit.label), type_group(info.label)
        ev["type"] = "—" if gv is None or gr is None else ("✓" if gv == gr else "✗")
        if visit.color is None or info.color is None:
            ev["couleur"] = "—"
        else:
            de = math.dist(visit.color, info.color)
            ev["couleur"] = "✓" if de < 20 else ("✗" if de > 40 else "—")
        score = math.exp(-abs(delta - cfg.offset_s) / cfg.tolerance_s)
        score += {"✓": 3.0, "≈": 2.0, "✗": -1.0}.get(ev["aller_retour"], 0.0)
        score += {"✓": 1.5, "✗": -1.0}.get(ev["ordre"], 0.0)
        score += {"✓": 0.3, "✗": -3.0}.get(ev["type"], 0.0)
        score += {"✓": 0.5, "✗": -1.5}.get(ev["couleur"], 0.0)
        score += 0.5 * (c.confidence if c.confidence is not None else 0.5)
        if arrival_read is not None:
            ev["lecture_arrivée"] = arrival_read.ts.isoformat()
        matches.append(Match(c, round(score, 3), ev, arrival_read))

    matches.sort(key=lambda m: -m.score)
    best = matches[0]
    # un indice contraire empêche « identifié » : type, couleur, ou ordre de passage (un autre véhicule a pu
    # stationner aux mêmes heures et avoir lui aussi un aller-retour cohérent)
    contradicted = best.evidence["type"] == "✗" or best.evidence["couleur"] == "✗"
    order_against = best.evidence["ordre"] == "✗"
    exact_rt = [m for m in matches if m.evidence["aller_retour"] == "✓"]
    weak = contradicted or order_against or best.evidence["aller_retour"] == "✗"
    if side_cal is not None and not calibrated:
        return Verdict("incertain", best, matches, f"côté de sortie non calé ({side_cal.reason or 'inconnu'})")
    if len(exact_rt) == 1 and exact_rt[0] is best and not contradicted and not order_against:
        return Verdict("identifié", best, matches)
    if calibrated:  # fenêtre étroite : une seule lecture, aucun autre véhicule sorti au même moment
        if len(matches) == 1 and not competing and not weak:
            return Verdict("probable", best, matches)
        why = "plusieurs lectures dans la fenêtre" if len(matches) > 1 else "autre véhicule sorti au même moment"
        return Verdict("incertain", best, matches, why if not weak else "indice contraire")
    second = matches[1].score if len(matches) > 1 else -math.inf
    if not weak and best.score - second >= MARGIN:
        return Verdict("probable", best, matches)
    return Verdict("incertain", best, matches)


def verdict_summary(v: Verdict) -> str:
    """Résumé SANS plaque (journaux, notifications)."""
    if v.level == "aucun":
        return f"véhicule : aucun ({v.reason or 'pas de véhicule lié ou pas de plaque compatible'})"
    n = len(v.matches)
    why = []
    if v.best is not None:
        e = v.best.evidence
        if e.get("aller_retour") in ("✓", "≈"):
            why.append("aller-retour cohérent" + (" (à un caractère près)" if e["aller_retour"] == "≈" else ""))
        if e.get("ordre") == "✓":
            why.append("ordre de passage")
        if e.get("type") == "✓":
            why.append("type")
        if e.get("couleur") == "✓":
            why.append("couleur")
    detail = f" ({', '.join(why)})" if why and v.level in ("identifié", "probable") else ""
    if v.level == "incertain":  # aucune plaque retenue : les lectures restent consultables, non attribuées
        return f"véhicule : incertain ({v.reason or 'indices insuffisants'}) — aucune plaque retenue"
    return f"véhicule : {v.level}{detail} — {n} candidat{'s' if n > 1 else ''}, voir la fiche"
