import importlib.util
from datetime import datetime
from pathlib import Path

import yaml

from depotwatch.dataset_export import DATASET_CLASSES, class_for, export_deposits, yolo_line
from depotwatch.models.domain import Deposit, DepositStatus
from depotwatch.models.repository import DepositRepository

NOW = datetime(2026, 1, 1, 22, 0).astimezone()
ROOT = Path(__file__).resolve().parents[2]


def test_classes_match_prepare_dataset_script():
    spec = importlib.util.spec_from_file_location("prep", ROOT / "scripts" / "prepare_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.target_classes() == DATASET_CLASSES


def test_class_mapping_and_yolo_line():
    assert class_for("suitcase", "garbage_bag") == "plastic_bag"
    assert class_for("tire", "garbage_bag") == "tire"
    assert class_for(None, "garbage_bag") == "garbage_bag"
    assert yolo_line(3, [0.1, 0.2, 0.3, 0.6]) == "3 0.200000 0.400000 0.200000 0.400000"


def add(repo, ev, status, label=None, img=True):
    dep = repo.add(Deposit("cam1", status, NOW, NOW, [0.1, 0.2, 0.3, 0.6], 0.01, NOW, label=label))
    if img:
        (ev / f"{dep.id}.jpg").write_bytes(b"\xff\xd8jpg")
        dep.after_path = f"{dep.id}.jpg"
        repo.update(dep)
    return dep


def test_export_positives_negatives_and_merge(tmp_path):
    ev = tmp_path / "evidence"
    ev.mkdir()
    repo = DepositRepository(tmp_path / "db.sqlite3")
    tp = add(repo, ev, DepositStatus.TRUE_POSITIVE, "suitcase")
    fp = add(repo, ev, DepositStatus.FALSE_POSITIVE)
    add(repo, ev, DepositStatus.CONFIRMED)  # non qualifié : ignoré
    add(repo, ev, DepositStatus.TRUE_POSITIVE, img=False)  # preuve purgée
    base = tmp_path / "datasets" / "depots"
    base.mkdir(parents=True)
    (base / "data.yaml").write_text(yaml.safe_dump({"path": str(base), "train": "images/train", "val": "images/val"}))

    out = tmp_path / "datasets" / "local"
    res = export_deposits(repo, ev, out, merge_with=base / "data.yaml")
    assert (res.positives, res.negatives, res.skipped) == (1, 1, 1)
    lbl = (out / "labels" / "train" / f"local_cam1_{tp.id}.txt").read_text().split()
    assert int(lbl[0]) == DATASET_CLASSES.index("plastic_bag")
    assert (out / "labels" / "train" / f"local_cam1_{fp.id}.txt").read_text() == ""
    assert (out / "images" / "train" / f"local_cam1_{fp.id}.jpg").is_file()
    combined = yaml.safe_load((tmp_path / "datasets" / "combined.yaml").read_text())
    assert len(combined["train"]) == 2 and combined["names"][3] == "garbage_bag"
    repo.close()
