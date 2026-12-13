from depotwatch.datasets.proposals import propose_boxes
from depotwatch.models.domain import BBox
from tests.conftest import background, with_rect

OBJ = (300, 250, 360, 300)
PERSON = (100, 150, 150, 330)


def test_left_object_is_proposed_person_excluded():
    before = background()
    after = with_rect(with_rect(background(), OBJ, 230), PERSON, 30)
    boxes = propose_boxes(before, after, actors=[BBox(*PERSON)])
    assert len(boxes) == 1
    assert boxes[0].iou(BBox(*OBJ)) > 0.6


def test_nothing_changed_nothing_proposed():
    assert propose_boxes(background(), background(), actors=[]) == []


def test_top_margin_and_tiny_changes_ignored():
    after = with_rect(with_rect(background(), (300, 5, 360, 30), 230), (500, 300, 503, 303), 230)
    assert propose_boxes(background(), after, actors=[]) == []


def test_brightness_change_alone_is_not_an_object():
    import numpy as np

    brighter = np.clip(background().astype(np.int16) + 25, 0, 255).astype(np.uint8)
    assert propose_boxes(background(), brighter, actors=[]) == []
