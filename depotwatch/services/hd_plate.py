"""Lecture de plaque sur la vidéo HD de la caméra du dépôt (spec 018), croisée avec la caméra de plaques.

Principe : plusieurs lectures (une par image) de la plaque du véhicule garé, votées caractère par caractère.
Un caractère n'est retenu que s'il est lu de façon concordante et sûre ; sinon il est rendu « ? » — jamais
deviné. Le format belge (voté lui aussi) fixe la nature lettre/chiffre de chaque position et corrige les
confusions de l'OCR (0/O, 1/I…). La plaque n'est jamais journalisée.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime

# L : lettre, D : chiffre, N : chiffre 1-9 (premier caractère des plaques européennes belges)
FORMATS = {
    "BE": "NLLLDDD",  # 1-ABC-123 (depuis 2010)
    "BE-ancien": "LLLDDD",  # ABC-123 (1973-2010)
    "BE-ancien-2": "DDDLLL",  # 123-ABC
}
TO_LETTER = {"0": "O", "1": "I", "8": "B", "5": "S", "2": "Z", "6": "G", "4": "A", "7": "T"}
TO_DIGIT = {v: k for k, v in TO_LETTER.items()} | {"Q": "0", "D": "0", "U": "0"}
MIN_SHARE = 0.8  # part des lectures qui doivent s'accorder sur un caractère
MIN_CONF = 0.9  # confiance moyenne minimale de l'OCR sur ce caractère
MIN_READINGS = 3
MAX_UNCERTAIN = 2  # au-delà, le motif n'identifie rien


@dataclass(slots=True)
class PlateReading:
    text: str
    char_conf: list[float]
    ts: datetime | None = None
    width_px: int = 0
    plate_img: object | None = None  # vignette de la plaque (preuve), jamais journalisée
    vehicle_img: object | None = None  # véhicule recadré : l'agent voit quel véhicule a été lu


@dataclass(slots=True)
class HdPlate:
    pattern: str  # caractères sûrs, « ? » pour les incertains
    fmt: str | None  # format belge voté, None si inconnu (plaque étrangère ou lectures discordantes)
    frames: int  # lectures de la longueur retenue
    agree: int  # lectures identiques au motif sur toutes les positions sûres
    conf: float  # confiance minimale parmi les caractères sûrs

    @property
    def uncertain(self) -> int:
        return self.pattern.count("?")

    def display(self) -> str:
        """1-ABC-123 / ABC-123 / 123-ABC ; motif brut si le format est inconnu."""
        p = self.pattern
        if self.fmt == "BE":
            return f"{p[0]}-{p[1:4]}-{p[4:]}"
        if self.fmt in ("BE-ancien", "BE-ancien-2"):
            return f"{p[:3]}-{p[3:]}"
        return p


def clean(text: str) -> str:
    return re.sub(r"[^0-9A-Z]", "", (text or "").upper())


def _kind_ok(c: str, k: str) -> bool:
    return c.isalpha() if k == "L" else (c.isdigit() and (k == "D" or c != "0"))


def fits(text: str, fmt: str) -> bool:
    spec = FORMATS[fmt]
    return len(text) == len(spec) and all(_kind_ok(c, k) for c, k in zip(text, spec, strict=True))


def normalize(text: str, fmt: str | None) -> str:
    """Corrige les confusions lettre/chiffre selon le format ; texte inchangé si le format est inconnu."""
    text = clean(text)
    if fmt is None or len(text) != len(FORMATS[fmt]):
        return text
    out = []
    for c, k in zip(text, FORMATS[fmt], strict=True):
        if k == "L" and c.isdigit():
            c = TO_LETTER.get(c, c)
        elif k in "DN" and c.isalpha():
            c = TO_DIGIT.get(c, c)
        out.append(c)
    return "".join(out)


def _distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main_vehicle(
    readings: list[PlateReading], max_dist: int = 2, during: tuple[datetime, datetime] | None = None
) -> list[PlateReading]:
    """Lectures du véhicule de l'auteur : plusieurs véhicules peuvent passer dans le recadrage (voiture plus
    proche, voiture suivante). Groupes autour des textes les plus fréquents, à 2 caractères près ; on retient
    le groupe le plus lu pendant la visite (`during`), puis le plus lu en tout."""
    counts = Counter(clean(r.text) for r in readings if clean(r.text))
    groups: list[tuple[str, list[PlateReading]]] = []
    for text, _ in counts.most_common():
        for center, members in groups:
            if _distance(text, center) <= max_dist:
                members.extend(r for r in readings if clean(r.text) == text)
                break
        else:
            groups.append((text, [r for r in readings if clean(r.text) == text]))
    if not groups:
        return []

    def in_visit(m: list[PlateReading]) -> int:
        if during is None:
            return 0
        return sum(1 for r in m if r.ts is not None and during[0] <= r.ts <= during[1])

    return max((m for _, m in groups), key=lambda m: (in_visit(m), len(m)))


def vote(
    readings: list[PlateReading], min_readings: int = MIN_READINGS, during: tuple[datetime, datetime] | None = None
) -> HdPlate | None:
    rs = main_vehicle(readings, during=during)
    if not rs:
        return None
    by_len = Counter(len(clean(r.text)) for r in rs)
    n_len = by_len.most_common(1)[0][0]
    rs = [r for r in rs if len(clean(r.text)) == n_len]
    if len(rs) < 2:
        return None
    # format : celui que la majorité des lectures respecte, confusions lettre/chiffre corrigées
    # (départage : le plus de lectures qui le respectent telles quelles)
    scores = {
        f: (sum(fits(normalize(r.text, f), f) for r in rs), sum(fits(clean(r.text), f) for r in rs)) for f in FORMATS
    }
    f, (n, _) = max(scores.items(), key=lambda kv: kv[1])
    fmt = f if n * 2 > len(rs) else None
    texts = [normalize(r.text, fmt) for r in rs]
    pattern, confs = [], []
    for i in range(n_len):
        votes: dict[str, list[float]] = defaultdict(list)
        for t, r in zip(texts, rs, strict=True):
            c = r.char_conf[i] if i < len(r.char_conf) else 0.0
            if fmt is None or _kind_ok(t[i], FORMATS[fmt][i]):
                votes[t[i]].append(float(c))
        if not votes:
            pattern.append("?")
            continue
        ch, cs = max(votes.items(), key=lambda kv: (len(kv[1]), sum(kv[1])))
        share, mean = len(cs) / len(rs), sum(cs) / len(cs)
        if share >= MIN_SHARE and mean >= MIN_CONF and len(cs) >= min_readings:
            pattern.append(ch)
            confs.append(mean)
        else:
            pattern.append("?")
    p = "".join(pattern)
    agree = sum(1 for t in texts if compatible(p, t, fmt))
    return HdPlate(p, fmt, len(rs), agree, round(min(confs), 3) if confs else 0.0)


def compatible(pattern: str, text: str, fmt: str | None = None) -> bool:
    """Même longueur et mêmes caractères à toutes les positions sûres du motif."""
    t = normalize(text, fmt)
    return len(t) == len(pattern) and all(p == "?" or p == c for p, c in zip(pattern, t, strict=True))


@dataclass(slots=True)
class HdVerdict:
    level: str  # identifié-2 | lue-hd | partielle | aucune
    hd: HdPlate | None
    best: object | None = None  # lecture ANPR concordante (deux sources)
    window_compatible: list = field(default_factory=list)
    passages: list = field(default_factory=list)  # autres passages ANPR compatibles (pistes)
    reason: str = ""


def fuse(hd: HdPlate | None, window_reads: list, all_reads: list) -> HdVerdict:
    """Croise la lecture HD avec la caméra de plaques : au départ (fenêtre calée) puis sur toute la rétention."""
    if hd is None:
        return HdVerdict("aucune", None, reason="plaque non lue sur la vidéo HD")
    if hd.uncertain > MAX_UNCERTAIN:  # trop peu de caractères sûrs : toute plaque « correspondrait »
        return HdVerdict("aucune", hd, reason=f"plaque illisible ({hd.uncertain} caractères incertains)")
    # lectures « autour de la visite » : tout le trafic de la rue y passe, une autre plaque n'y contredit rien
    comp = [r for r in window_reads if compatible(hd.pattern, r.text, hd.fmt)]
    passages = [r for r in all_reads if compatible(hd.pattern, r.text, hd.fmt) and r not in comp]
    if len(comp) == 1 and hd.agree >= MIN_READINGS and hd.uncertain <= 2:
        return HdVerdict("identifié-2", hd, comp[0], comp, passages, "plaque lue par les deux caméras")
    if len(comp) > 1:
        return HdVerdict("partielle", hd, None, comp, passages, "plusieurs lectures compatibles au départ")
    if hd.uncertain == 0 and hd.fmt is not None and hd.agree >= MIN_READINGS:
        return HdVerdict("lue-hd", hd, None, [], passages, f"{hd.agree} images concordantes")
    why = f"{hd.uncertain} caractère(s) incertain(s)" if hd.uncertain else "lecture insuffisante"
    return HdVerdict("partielle", hd, None, [], passages, why)
