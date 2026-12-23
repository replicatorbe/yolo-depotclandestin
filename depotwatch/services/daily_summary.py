"""Synthèse quotidienne par courriel (spec 026).

Chaque matin, après le contrôle de nuit : les dépôts apparus depuis la synthèse précédente (en direct et
par le contrôle de nuit), le nombre de dépôts encore à qualifier, le résultat du contrôle de nuit, l'état
des caméras et les incidents de supervision. Le message prouve aussi que le système tourne.

Spec 031 : temps sans surveillance (réapprentissages de la référence) par caméra, à titre d'information.

Construction pure (dépôt de données + état des caméras → sujet et texte) : testable sans réseau.
Aucune plaque ni aucun secret : seulement des liens vers les fiches, où la consultation est tracée.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

from depotwatch.config import DailySummaryConfig
from depotwatch.services.deposit_engine import BLIND_REASONS
from depotwatch.services.detector import label_fr

NIGHT_NOTE = "contrôle croisé"  # même préfixe que la note des dépôts du contrôle de nuit (runner.NOTE)
MAX_PERIOD = timedelta(days=7)
DAYS = ("lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche")


@dataclass(slots=True)
class CameraStatus:
    camera_id: str
    name: str
    online: bool
    last_frame_at: datetime | None


@dataclass(slots=True)
class Summary:
    subject: str
    text: str
    new_deposits: int
    pending: int
    issues: int


def period_start(repo, now: datetime) -> datetime:
    """Depuis la synthèse précédente (rien n'est perdu si le service était arrêté), au plus une semaine."""
    last = repo.last_summary_at()
    if last is None:
        return now - timedelta(days=1)
    return max(last, now - MAX_PERIOD)


def summary_due(cfg: DailySummaryConfig, repo, now: datetime, retry_after: datetime | None) -> bool:
    """À l'heure prévue ou après (rattrapage le jour même), une seule fois par jour ; attente après un échec."""
    if not cfg.enabled or now.hour < cfg.hour:
        return False
    if retry_after is not None and now < retry_after:
        return False
    return not repo.summary_sent(now.date().isoformat())


def _when(d: datetime) -> str:
    return d.astimezone().strftime("%d/%m %H:%M")


def _duration(seconds: float) -> str:
    if seconds < 60:
        return f"{round(seconds)} s"
    minutes = round(seconds / 60)
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


def blind_lines(periods: list[dict], cameras: list[CameraStatus], since: datetime, now: datetime) -> list[str]:
    """Par caméra : nombre de réapprentissages, temps sans surveillance (rogné à la période), motifs, pire heure."""
    lines = []
    for c in cameras:
        mine = [p for p in periods if p["camera_id"] == c.camera_id]
        if not mine:
            lines.append(f"- {c.name} : aucun réapprentissage")
            continue
        total, by_reason, by_hour = 0.0, {}, {}
        for p in mine:
            a, b = max(p["started_at"], since), min(p["ended_at"], now)
            sec = max(0.0, (b - a).total_seconds())
            total += sec
            n, t = by_reason.get(p["reason"], (0, 0.0))
            by_reason[p["reason"]] = (n + 1, t + sec)
            t = a.astimezone()
            while t < b:  # répartition heure par heure (heure locale)
                nxt = min(b, t.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1))
                by_hour[t.hour] = by_hour.get(t.hour, 0.0) + (nxt - t).total_seconds()
                t = nxt
        n = len(mine)
        reasons = ", ".join(
            f"{BLIND_REASONS.get(k, k)} {cnt} ({_duration(sec)})"
            for k, (cnt, sec) in sorted(by_reason.items(), key=lambda kv: -kv[1][1])
        )
        plural = "s" if n > 1 else ""
        line = f"- {c.name} : {n} réapprentissage{plural}, {_duration(total)} sans surveillance — {reasons}"
        if by_hour:
            hour, sec = max(by_hour.items(), key=lambda kv: kv[1])
            line += f" — heure la plus touchée : {hour} h ({_duration(sec)})"
        lines.append(line)
    return lines


def build_summary(repo, cameras: list[CameraStatus], since: datetime, now: datetime, public_url: str | None) -> Summary:
    base = public_url.rstrip("/") if public_url else None
    lines: list[str] = []
    issues = 0

    # -- dépôts ---------------------------------------------------------------------------------
    names = {c.camera_id: c.name for c in cameras}
    new = repo.deposits_confirmed_between(since, now)
    pending = repo.pending_count()
    lines.append(f"Période : du {_when(since)} au {_when(now)}")
    lines.append("")
    lines.append(f"NOUVEAUX DÉPÔTS : {len(new)}")
    for d in new:
        origin = "contrôle de nuit" if (d.note or "").startswith(NIGHT_NOTE) else "direct"
        obj = label_fr(d.label) if d.label else "objet non reconnu"
        lines.append(
            f"- n° {d.id} — {names.get(d.camera_id, d.camera_id)} — apparu le {_when(d.appeared_at)} — {obj} — "
            f"{d.status_label} ({origin})"
        )
        if base:
            lines.append(f"  {base}/deposits/{d.id}")
    if not new:
        lines.append("- aucun")
    lines.append("")
    lines.append(f"EN ATTENTE DE QUALIFICATION (toutes dates) : {pending}")
    if pending and base:
        lines.append(f"  {base}/")
    lines.append("")

    # -- contrôle de nuit -----------------------------------------------------------------------
    day = (now.date() - timedelta(days=1)).isoformat()
    runs = {r["camera_id"]: r for r in repo.crosscheck_runs(limit=60) if r["day"] == day}
    lines.append(f"CONTRÔLE DE NUIT (journée du {now.date() - timedelta(days=1):%d/%m}) :")
    for c in cameras:
        r = runs.get(c.camera_id)
        if r is None:
            lines.append(f"- {c.name} : pas encore fait")
            issues += 1
        elif r.get("error"):
            lines.append(f"- {c.name} : échec ({r['error']}), nouvel essai la nuit prochaine")
            issues += 1
        else:
            found = (
                "aucune proposition"
                if not r["proposals"]
                else f"{r['proposals']} proposition(s), {r['matched']} déjà vue(s) en direct, "
                f"{r['missed']} manquée(s) possible(s) à vérifier"
            )
            if r.get("known") or r.get("transient"):
                found += (
                    f", écartées : {r.get('known') or 0} sur un dépôt déjà signalé, "
                    f"{r.get('transient') or 0} passagère(s)"
                )
            dur = f", {round((r.get('duration_s') or 0) / 60)} min" if r.get("duration_s") else ""
            lines.append(f"- {c.name} : {r['frames']} images, {found}{dur}")
    lines.append("")

    # -- caméras et incidents -------------------------------------------------------------------
    lines.append("CAMÉRAS :")
    for c in cameras:
        if c.online:
            lines.append(f"- {c.name} : en ligne")
        else:
            issues += 1
            seen = f" (dernière image le {_when(c.last_frame_at)})" if c.last_frame_at else ""
            lines.append(f"- {c.name} : hors ligne{seen}")
    lines.append("")
    lines.append("SURVEILLANCE INTERROMPUE (réapprentissage de la référence, pour information) :")
    lines += blind_lines(repo.blind_periods_between(since, now), cameras, since, now)
    events = repo.system_events_between(since, now)
    lines.append("")
    lines.append(f"INCIDENTS DE LA PÉRIODE : {len([e for e in events if e['kind'] == 'problème'])}")
    for e in events:
        lines.append(f"- {_when(e['at'])} {e['label']}")
    if not events:
        lines.append("- aucun incident")
    issues += sum(1 for e in events if e["kind"] == "problème")

    # -- sujet ----------------------------------------------------------------------------------
    date = f"{DAYS[now.weekday()]} {now:%d/%m}"
    if not new and not pending and not issues:
        state = "rien à signaler"
    else:
        parts = []
        if new:
            parts.append(f"{len(new)} nouveau{'x' if len(new) > 1 else ''} dépôt{'s' if len(new) > 1 else ''}")
        if pending:
            parts.append(f"{pending} en attente")
        if issues:
            parts.append(f"{issues} point{'s' if issues > 1 else ''} d'attention")
        state = ", ".join(parts)
    subject = f"[DepotWatch] Synthèse du {date} : {state}"
    header = f"Synthèse DepotWatch du {date}"
    text = "\n".join([header, "=" * len(header), "", *lines, "", "Interface : " + (base or "(non configurée)")])
    return Summary(subject, text, len(new), pending, issues)
