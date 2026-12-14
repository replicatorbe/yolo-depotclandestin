"""Calage de la caméra de plaques par côté de sortie (spec 017).

La caméra de plaques est en amont de l'image des bulles : selon le côté par lequel un véhicule quitte
l'image, il passe devant elle dans un sens donné, un nombre de secondes fixe avant ou après. Le calage
mesure, pour chaque côté, ce délai (pic net de l'histogramme lecture − départ), une demi-fenêtre étroite,
le sens, la part des véhicules effectivement lus (couverture) et la probabilité qu'une lecture étrangère
tombe par hasard dans la fenêtre (bruit).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

SIDES = ("gauche", "droite", "bas")
LO, HI = -30.0, 60.0  # plage d'écarts examinée (s)
MIN_DEPARTURES = 50
MIN_SNR = 5.0
MIN_COVERAGE = 0.2
MAX_HALF_WINDOW = 5.0
MIN_HALF_WINDOW = 1.5


@dataclass(slots=True)
class SideCalibration:
    side: str
    direction: int | None
    offset_s: float
    half_window_s: float
    coverage: float
    noise: float
    departures: int
    ok: bool
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def calibrate_sides(departures: list[dict], reads: list) -> dict[str, SideCalibration]:
    """`departures` : {"departure", "side"} ; `reads` : lectures (ts, direction). Jamais de texte de plaque."""
    if not reads:
        return {}
    times = np.array([r.ts.timestamp() for r in reads])
    dirs = np.array([r.direction if r.direction is not None else -1 for r in reads])
    span = max(times.max() - times.min(), 1.0)
    out: dict[str, SideCalibration] = {}
    for side in SIDES:
        deps = [
            d["departure"].timestamp()
            for d in departures
            if d["side"] == side and times.min() <= d["departure"].timestamp() <= times.max()
        ]
        best = None
        for direction in sorted(set(dirs.tolist()) - {-1}):
            t = times[dirs == direction]
            rate = len(t) / span  # lectures de ce sens par seconde (bruit de fond)
            deltas = np.concatenate([t[(t >= d + LO) & (t <= d + HI)] - d for d in deps]) if deps else np.array([])
            hist, edges = np.histogram(deltas, bins=np.arange(LO, HI + 1, 1.0))
            if not hist.size or hist.max() == 0:
                continue
            k = int(hist.argmax())
            background = rate * len(deps)  # attendu par case de 1 s
            snr = (hist[k] + hist[k + 1 : k + 2].sum() + hist[max(0, k - 1) : k].sum()) / max(3 * background, 1e-9)
            if best is None or snr > best[0]:
                best = (snr, direction, k, hist, edges, background, rate)
        if best is None or not deps:
            out[side] = SideCalibration(side, None, 0.0, 0.0, 0.0, 0.0, len(deps), False, "aucune donnée")
            continue
        snr, direction, k, hist, edges, background, rate = best
        excess = np.clip(hist - background, 0, None)
        # cases contiguës autour du pic nettement au-dessus du fond (≥ 25 % du pic et ≥ 3× le fond)
        thr = max(0.25 * hist[k], 3 * background)
        a = b = k
        while a > 0 and hist[a - 1] >= thr:
            a -= 1
        while b < len(hist) - 1 and hist[b + 1] >= thr:
            b += 1
        centers = edges[a : b + 1] + 0.5
        offset = float(np.average(centers, weights=np.maximum(excess[a : b + 1], 1e-9)))
        half = max(MIN_HALF_WINDOW, (b - a + 1) / 2 + 0.5)  # une demi-seconde de marge de chaque côté
        coverage = float(excess[a : b + 1].sum() / len(deps))
        noise = float(min(1.0, rate * 2 * half))
        reasons = []
        if len(deps) < MIN_DEPARTURES:
            reasons.append(f"{len(deps)} départs (< {MIN_DEPARTURES})")
        if snr < MIN_SNR:
            reasons.append(f"pic peu net (signal/bruit {snr:.1f})")
        if coverage < MIN_COVERAGE:
            reasons.append(f"couverture {coverage:.0%}")
        if half > MAX_HALF_WINDOW:
            reasons.append(f"fenêtre trop large (±{half:.1f} s)")
        out[side] = SideCalibration(
            side, int(direction), round(offset, 1), round(half, 1), round(min(coverage, 1.0), 3), round(noise, 3),
            len(deps), not reasons, " ; ".join(reasons),
        )  # fmt: skip
    return out
