from datetime import datetime, timedelta

import numpy as np

from depotwatch.datasets.timelapse import TimelapseMiner, load_frames
from depotwatch.models.domain import BBox
from tests.conftest import background, with_rect

ZONE = [(0.05, 0.4), (0.95, 0.4), (0.95, 0.95), (0.05, 0.95)]
T = datetime(2026, 12, 6, 10, 0).astimezone()
OBJ = (300, 250, 360, 300)


class NoActors:
    def detect(self, img):
        return []


class PersonAt:
    def __init__(self, frames_with_person, box):
        self.frames, self.box, self.i = frames_with_person, box, -1

    def detect(self, img):
        from depotwatch.models.domain import Detection, DetectionKind

        return [Detection("person", 0.9, BBox(*self.box), DetectionKind.PERSON)] if (img[0, 0, 1] == 1) else []


def run(frames, detector=None, **kw):
    m = TimelapseMiner(ZONE, detector or NoActors(), **kw)
    out = []
    for i, f in enumerate(frames):
        out += m.feed(T + timedelta(minutes=i), f)
    return out


def brightness(img, gain):
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def test_persistent_object_is_proposed_once_with_before():
    bg = background()
    frames = [bg] * 10 + [with_rect(bg, OBJ, 230)] * 20
    props = run(frames)
    assert len(props) == 1
    p = props[0]
    assert p.bbox.iou(BBox(*OBJ)) > 0.5
    assert p.before[OBJ[1] + 20, OBJ[0] + 20, 0] != 230 and p.after[OBJ[1] + 20, OBJ[0] + 20, 0] == 230
    assert p.ts == T + timedelta(minutes=10)


def test_transient_person_not_proposed():
    bg = background()
    person = with_rect(bg, (100, 150, 150, 330), 30)
    person[0, 0, 1] = 1  # marqueur pour le détecteur factice
    frames = [bg] * 10 + [person] * 2 + [bg] * 10
    assert run(frames, PersonAt(None, (100, 150, 150, 330))) == []


def test_object_carried_by_person_area_is_excluded_while_actor_present():
    bg = background()
    frames = [bg] * 10
    for _ in range(5):
        f = with_rect(bg, OBJ, 230)
        f[0, 0, 1] = 1
        frames.append(f)
    props = run(frames, PersonAt(None, (290, 240, 370, 310)))
    assert props == []


def test_slow_lighting_change_ignored():
    bg = background()
    frames = [brightness(bg, 1 + 0.01 * i) for i in range(40)]
    assert run(frames) == []


def test_global_change_resets_without_proposal():
    bg = background()
    night = brightness(bg, 0.3)
    frames = [bg] * 10 + [night] * 15
    assert run(frames) == []


def test_removed_object_is_not_proposed_as_new():
    bg, dirty = background(), with_rect(background(), OBJ, 230)
    frames = [dirty] * 12 + [bg] * 12  # l'objet était là depuis le début, puis il est enlevé
    assert run(frames) == []


def test_load_frames_sorted(tmp_path):
    import cv2

    for name in ("2026-12-06_10-02-00.jpg", "2026-12-06_10-01-00.jpg", "notes.txt"):
        p = tmp_path / name
        cv2.imwrite(str(p), background()) if name.endswith(".jpg") else p.write_text("x")
    frames = load_frames(tmp_path)
    assert [f[0].minute for f in frames] == [1, 2]


def test_persistent_shadow_is_not_proposed():
    from tests.unit.test_deposit_engine import gravel

    bg = gravel()
    shadow = bg.copy()
    x1, y1, x2, y2 = OBJ
    shadow[y1:y2, x1:x2] = (shadow[y1:y2, x1:x2] * 0.5).astype(np.uint8)
    assert run([bg] * 10 + [shadow] * 10) == []


class LowJudge:
    def score(self, crop):
        return 0.01


def test_judge_filter_rejects_low_scores():
    bg = background()
    frames = [bg] * 10 + [with_rect(bg, OBJ, 230)] * 20
    assert run(frames, judge=LowJudge(), judge_min=0.05) == []
