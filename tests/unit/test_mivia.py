import json

import yaml

from depotwatch.datasets.mivia import load_index, to_manifest
from depotwatch.evaluation import load_manifest


def make(root, vid, label, ts, kind, period, video=True):
    (root / "labels").mkdir(parents=True, exist_ok=True)
    (root / "videos").mkdir(parents=True, exist_ok=True)
    meta = {
        "video_id": f"{vid}.mp4",
        "resolution": "640x480",
        "frame_rate": 30.0,
        "duration": 9.6,
        "event_type": kind,
        "time_of_day": period,
        "lighting": "high",
    }
    (root / "labels" / f"{vid}.json").write_text(json.dumps({"label": label, "timestamp": ts, "metadata": meta}))
    if video:
        (root / "videos" / f"{vid}.mp4").write_bytes(b"x")


def test_index_reads_labels_and_skips_missing(tmp_path):
    make(tmp_path, "vid0001", "true", 3, "static dumping", "day")
    make(tmp_path, "vid0002", "false", -1, "normal", "night")
    make(tmp_path, "vid0003", "true", 2, "dynamic dumping", "day", video=False)
    vids = load_index(tmp_path)
    assert [v.video_id for v in vids] == ["vid0001", "vid0002"]
    pos, neg = vids
    assert pos.positive and pos.onset_s == 3 and pos.kind == "static" and pos.period == "day"
    assert not neg.positive and neg.onset_s is None and neg.kind == "normal"


def test_manifest_from_index(tmp_path):
    make(tmp_path, "vid0001", "true", 3, "static dumping", "day")
    make(tmp_path, "vid0002", "false", -1, "normal", "night")
    out = tmp_path / "mivia.yaml"
    to_manifest(load_index(tmp_path), out, freeze_s=45)
    data = yaml.safe_load(out.read_text())
    assert data["defaults"]["freeze_s"] == 45 and data["defaults"]["rules"]["warmup_ignore_actors"] is True
    items = load_manifest(out)
    assert items[0].expected and items[0].group == {"kind": "static", "period": "day"}
    assert items[1].expected == []
    assert (items[0].expected[0].at - items[0].start).total_seconds() == 3


def test_manifest_groups_clips_ending_with_actor(tmp_path):
    make(tmp_path, "vid0001", "true", 3, "static dumping", "day")
    make(tmp_path, "vid0002", "true", 3, "static dumping", "day")
    out = tmp_path / "m.yaml"
    to_manifest(load_index(tmp_path), out, actor_check=lambda p: p.stem == "vid0002")
    items = load_manifest(out)
    assert items[0].group["fin"] == "libre" and items[1].group["fin"] == "acteur"
