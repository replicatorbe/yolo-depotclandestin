"""Purge des preuves au-delà de la durée de conservation."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

from depotwatch.models.repository import DepositRepository
from depotwatch.services.evidence import EvidenceStore

log = logging.getLogger(__name__)


def purge(repo: DepositRepository, store: EvidenceStore, retention_days: int, now: datetime | None = None) -> int:
    now = now or datetime.now().astimezone()
    cutoff = now - timedelta(days=retention_days)
    count = 0
    for dep in repo.purgeable_before(cutoff):
        store.delete_folder_of(dep.after_path or dep.before_path)
        if dep.id is not None:
            repo.delete(dep.id)
        count += 1
    if count:
        log.info("purge : %d dépôt(s) de plus de %d jours supprimé(s)", count, retention_days)
    return count
