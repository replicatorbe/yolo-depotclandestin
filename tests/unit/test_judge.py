import pytest

from depotwatch.controllers.camera_controller import decide_status
from depotwatch.models.domain import BBox, DepositStatus
from depotwatch.services.detector import classification_region


@pytest.mark.parametrize(
    ("label", "p", "expected"),
    [
        (None, 0.9, DepositStatus.CONFIRMED),  # juge confiant : dépôt même sans étiquette
        ("backpack", 0.05, DepositStatus.TO_REVIEW),  # désaccord : on demande à l'agent
        (None, 0.05, None),  # les deux disent non : écarté
        ("backpack", 0.4, DepositStatus.CONFIRMED),  # zone intermédiaire, objet reconnu
        (None, 0.4, DepositStatus.TO_REVIEW),  # zone intermédiaire, rien de reconnu
        ("waste_container", 0.05, None),  # la poubelle publique n'est pas un dépôt
    ],
)
def test_decide_with_judge(label, p, expected):
    assert decide_status(label, "review", judge_p=p, accept=0.7, reject=0.15) == expected


def test_decide_without_judge_is_unchanged():
    assert decide_status(None, "review") == DepositStatus.TO_REVIEW
    assert decide_status("tire", "review") == DepositStatus.CONFIRMED


def test_classification_region_is_shared_and_clipped():
    r = classification_region(BBox(10, 10, 50, 40), 100, 80)
    assert r == BBox(0, 0, 70, 60)
    assert classification_region(BBox(40, 30, 44, 34), 100, 80).width >= 4 + 2 * 16 - 1
