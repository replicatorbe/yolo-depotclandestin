"""Jeu public Mivia-IWDD-500 : vidéos de vidéosurveillance de dépôts clandestins.

Greco A., Ricciardi A. V., Sansone C., Vento B., « Benchmarking illegal waste dumping detection:
a public video dataset and a reference baseline », Image and Vision Computing 174 (2026) 106125.
https://github.com/MiviaLab/IllegalWasteDumping — licence pas encore fixée par les auteurs :
usage local d'évaluation et d'entraînement, citer l'article.

Organisation attendue : `<racine>/labels/vidNNNN.json` et `<racine>/videos/vidNNNN.mp4`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

# Clips courts filmés par d'autres caméras : zone = toute l'image sauf le haut (ciel, incrustation
# de date) ; persistance réduite ; la dernière image est prolongée (l'objet reste au sol).
MIVIA_RULES = {
    "static_seconds": 20,
    "min_area_ratio": 0.0015,  # zone = image entière : un sac lointain est petit en proportion
    "calm_seconds": 2,
    "warmup_seconds": 1,
    "warmup_ignore_actors": True,
    "visit_gap_s": 5,
    "candidate_timeout_s": 10,
    "quality_learn_s": 600,
}
MIVIA_ZONE = [{"kind": "watch", "points": [[0.0, 0.12], [1.0, 0.12], [1.0, 1.0], [0.0, 1.0]]}]


@dataclass(slots=True)
class MiviaVideo:
    video_id: str
    path: Path
    positive: bool
    onset_s: float | None
    kind: str  # static | dynamic | normal
    period: str  # day | night
    lighting: str
    duration_s: float
    fps: float
    resolution: str


def load_index(root: Path) -> list[MiviaVideo]:
    root = Path(root)
    out = []
    for js in sorted((root / "labels").glob("*.json")):
        try:
            data = json.loads(js.read_text())
            meta = data["metadata"]
        except (ValueError, KeyError) as exc:
            log.warning("annotation illisible %s : %s", js.name, exc)
            continue
        video = root / "videos" / meta.get("video_id", js.stem + ".mp4")
        if not video.is_file():
            log.warning("vidéo absente : %s", video.name)
            continue
        positive = str(data.get("label")).lower() == "true"
        event = str(meta.get("event_type", "normal"))
        out.append(
            MiviaVideo(
                video_id=video.stem,
                path=video,
                positive=positive,
                onset_s=float(data["timestamp"]) if positive else None,
                kind=event.split()[0] if positive else "normal",
                period=str(meta.get("time_of_day", "?")),
                lighting=str(meta.get("lighting", "?")),
                duration_s=float(meta.get("duration", 0)),
                fps=float(meta.get("frame_rate", 0)),
                resolution=str(meta.get("resolution", "")),
            )
        )
    return out


def to_manifest(
    videos: list[MiviaVideo],
    out: Path,
    freeze_s: float = 60,
    limit: int | None = None,
    actor_check: Callable[[Path], bool] | None = None,
) -> Path:
    """Manifeste d'évaluation (voir depotwatch.evaluation) à partir de l'index.

    `actor_check(video)` indique si la dernière image montre encore une personne ou un véhicule :
    prolonger cette image fige l'acteur, et le système ne décide jamais tant que quelqu'un est là.
    Ces clips sont classés « fin=acteur » ; le chiffre significatif est celui des « fin=libre ».
    """
    items = []
    for v in videos[:limit] if limit else videos:
        group = {"kind": v.kind, "period": v.period}
        if actor_check is not None:
            group["fin"] = "acteur" if actor_check(v.path) else "libre"
        item = {"video": str(v.path.resolve()), "group": group}
        if v.positive and v.onset_s is not None:
            item["expected"] = [{"at_s": v.onset_s}]
        items.append(item)
    manifest = {
        "defaults": {
            "zones": MIVIA_ZONE,
            "rules": MIVIA_RULES,
            "analysis_fps": 2,
            "freeze_s": freeze_s,
            "tolerance_before_s": 5,
            "tolerance_after_s": 600,
        },
        "items": items,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(manifest, allow_unicode=True, sort_keys=False))
    return out
