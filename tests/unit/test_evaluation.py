from datetime import datetime, timedelta

import yaml

from depotwatch.evaluation import Alert, Expected, load_manifest, match, run_manifest
from depotwatch.services.detector import NullDetector
from tests.conftest import background, with_rect
from tests.integration.test_replay import write_video

T = datetime(2026, 1, 1, 22, 0).astimezone()


def alert(sec, bbox=(0.1, 0.1, 0.2, 0.2)):
    return Alert(T + timedelta(seconds=sec), T + timedelta(seconds=sec + 300), list(bbox), "confirmed")


def test_match_greedy_with_tolerance_and_iou():
    exp = [Expected(T + timedelta(seconds=100), [0.1, 0.1, 0.2, 0.2]), Expected(T + timedelta(seconds=5000), None)]
    alerts = [alert(110), alert(130, (0.6, 0.6, 0.7, 0.7)), alert(9000)]
    pairs, fps, fns = match(exp, alerts, tol_before=5, tol_after=900, min_iou=0.05)
    assert len(pairs) == 1 and pairs[0][1].appeared_at == T + timedelta(seconds=110)
    assert len(fps) == 2 and len(fns) == 1


def test_alert_before_tolerance_is_not_matched():
    pairs, fps, fns = match([Expected(T + timedelta(seconds=100), None)], [alert(50)], 5, 900, 0.05)
    assert pairs == [] and len(fps) == 1 and len(fns) == 1


def test_run_manifest_on_synthetic_videos(tmp_path):
    bg = background()
    write_video(tmp_path / "depot.mp4", [(bg, 10), (with_rect(bg, (100, 220, 170, 290), 235), 50)])
    write_video(tmp_path / "vide.mp4", [(bg, 60)])
    manifest = {
        "defaults": {
            "zones": [{"kind": "watch", "points": [[0.05, 0.4], [0.95, 0.4], [0.95, 0.95], [0.05, 0.95]]}],
            "rules": {"static_seconds": 20, "calm_seconds": 2, "warmup_seconds": 2, "analysis_width": 640},
            "analysis_fps": 2,
        },
        "items": [
            {"video": "depot.mp4", "group": {"kind": "static"}, "expected": [{"at_s": 10}]},
            {"video": "vide.mp4", "group": {"kind": "none"}, "freeze_s": 30},
        ],
    }
    path = tmp_path / "bench.yaml"
    path.write_text(yaml.safe_dump(manifest))
    items = load_manifest(path)
    assert items[0].video == tmp_path / "depot.mp4" and items[1].freeze_s == 30
    report = run_manifest(path, NullDetector(), workdir=tmp_path / "work")
    g = report.totals
    assert (g.tp, g.fp, g.fn) == (1, 0, 0)
    assert g.precision == 1.0 and g.recall == 1.0
    assert report.groups["kind=static"].tp == 1
    assert g.hours > 0 and g.mean_delay_s is not None
    data = report.to_dict()
    assert data["totals"]["tp"] == 1 and len(data["items"]) == 2
    assert "rappel" in report.text()
