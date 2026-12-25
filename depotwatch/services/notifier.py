"""Notifications sortantes (webhook, courriel, TCP vers le VMS). Désactivées par défaut."""

from __future__ import annotations

import html
import logging
import socket
import threading
from collections.abc import Callable
from datetime import datetime
from email.message import EmailMessage
from email.utils import make_msgid
from pathlib import Path

import cv2
import httpx
import numpy as np

from depotwatch.config import NotificationsConfig
from depotwatch.models.domain import Deposit
from depotwatch.services.detector import label_fr
from depotwatch.services.images import read_jpeg
from depotwatch.services.mailer import send_mail
from depotwatch.views.renderer import render_alert_card

log = logging.getLogger(__name__)

ResultCallback = Callable[[int, str, bool, str | None], None]


def safe_error(exc: Exception) -> str:
    """Erreur sans URL ni jeton (les messages httpx contiennent l'URL complète du webhook)."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return f"{type(exc).__name__}" + (f" (HTTP {status})" if status else "")


def build_payload(dep: Deposit, camera_name: str, public_url: str | None) -> dict:
    url = f"{public_url.rstrip('/')}/deposits/{dep.id}" if public_url else None
    text = f"Dépôt suspect détecté — {camera_name} — {dep.appeared_at:%d/%m %H:%M} ({label_fr(dep.label)})"
    if url:
        text += f" — {url}"
    return {
        "event": "deposit.confirmed",
        "deposit_id": dep.id,
        "camera_id": dep.camera_id,
        "camera_name": camera_name,
        "appeared_at": dep.appeared_at.isoformat(),
        "confirmed_at": dep.confirmed_at.isoformat(),
        "label": dep.label,
        "url": url,
        "text": text,
    }


class Notifier:
    def __init__(
        self,
        cfg: NotificationsConfig,
        evidence_root: Path,
        public_url: str | None,
        on_result: ResultCallback | None = None,
    ):
        self.cfg = cfg
        self.evidence_root = evidence_root
        self.public_url = public_url
        self.on_result = on_result

    @property
    def enabled(self) -> bool:
        return self.cfg.webhook.enabled or self.cfg.email.enabled or self.cfg.tcp.enabled

    def notify_async(self, dep: Deposit, camera_name: str) -> None:
        if self.enabled:
            threading.Thread(target=self.notify, args=(dep, camera_name), daemon=True).start()

    def notify(self, dep: Deposit, camera_name: str) -> dict[str, bool]:
        payload = build_payload(dep, camera_name, self.public_url)
        results: dict[str, bool] = {}
        channels = (
            ("webhook", self.cfg.webhook.enabled, lambda: self._webhook(payload)),
            ("email", self.cfg.email.enabled, lambda: self._email(payload, dep)),
            ("tcp", self.cfg.tcp.enabled, lambda: self._tcp(dep)),
        )
        for name, enabled, send in channels:
            if not enabled:
                continue
            error = None
            try:
                send()
            except Exception as exc:  # noqa: BLE001 — on journalise et on continue les autres canaux
                error = safe_error(exc)
                log.warning("notification %s échouée : %s", name, error)
            results[name] = error is None
            if self.on_result and dep.id is not None:
                self.on_result(dep.id, name, error is None, error)
        return results

    def notify_camera_event(self, camera_id: str, camera_name: str, event: str, reason: str | None) -> dict[str, bool]:
        """Image dégradée / rétablie (webhook et courriel), si `camera_events` est activé."""
        if not self.cfg.camera_events:
            return {}
        what = f"image dégradée ({reason})" if event == "degraded" else "image rétablie"
        payload = {
            "event": f"camera.{event}",
            "camera_id": camera_id,
            "camera_name": camera_name,
            "reason": reason,
            "at": datetime.now().astimezone().isoformat(),
            "text": f"Caméra {camera_name} : {what} — la détection des dépôts est suspendue"
            if event == "degraded"
            else f"Caméra {camera_name} : {what} — détection rétablie",
        }
        results: dict[str, bool] = {}
        for name, enabled, send in (
            ("webhook", self.cfg.webhook.enabled, lambda: self._webhook(payload)),
            ("email", self.cfg.email.enabled, lambda: self._email_text(f"[DepotWatch] {payload['text']}", payload)),
        ):
            if not enabled:
                continue
            try:
                send()
                results[name] = True
            except Exception as exc:  # noqa: BLE001
                log.warning("notification %s échouée : %s", name, safe_error(exc))
                results[name] = False
        return results

    def notify_system_event(self, kind: str, label: str) -> dict[str, bool]:
        """Supervision : panne ou rétablissement (webhook et courriel), sans secret."""
        enabled = self.cfg.system_events if self.cfg.system_events is not None else self.enabled
        if not enabled:
            return {}
        payload = {
            "event": f"system.{kind}",
            "at": datetime.now().astimezone().isoformat(),
            "text": f"DepotWatch — {'⚠ ' if kind == 'problème' else '✓ '}{label}",
        }
        results: dict[str, bool] = {}
        for name, on, send in (
            ("webhook", self.cfg.webhook.enabled, lambda: self._webhook(payload)),
            ("email", self.cfg.email.enabled, lambda: self._email_text(f"[DepotWatch] {label}", payload)),
        ):
            if not on:
                continue
            try:
                send()
                results[name] = True
            except Exception as exc:  # noqa: BLE001
                log.warning("notification %s échouée : %s", name, safe_error(exc))
                results[name] = False
        return results

    def notify_text(
        self,
        subject: str,
        text: str,
        deposits: list[Deposit] | None = None,
        camera_names: dict[str, str] | None = None,
        max_images: int = 0,
    ) -> dict[str, bool]:
        """Message texte libre (synthèse quotidienne, spec 026) : courriel et webhook actifs.

        Spec 032 : avec `deposits`, le courriel joint l'image de synthèse des `max_images` plus récents et
        les affiche dans une version HTML ; le webhook reste en texte seul.
        """
        payload = {"event": "summary.daily", "at": datetime.now().astimezone().isoformat(), "subject": subject,
                   "text": text}  # fmt: skip
        results: dict[str, bool] = {}
        for name, on, send in (
            ("webhook", self.cfg.webhook.enabled, lambda: self._webhook(payload)),
            (
                "email",
                self.cfg.email.enabled,
                lambda: self._email_text(subject, payload, deposits, camera_names or {}, max_images),
            ),
        ):
            if not on:
                continue
            try:
                send()
                results[name] = True
            except Exception as exc:  # noqa: BLE001
                log.warning("notification %s échouée : %s", name, safe_error(exc))
                results[name] = False
        return results

    def _summary_images(self, deposits: list[Deposit], names: dict[str, str], cap: int) -> tuple[list, int]:
        """(dépôt, image JPEG) des `cap` dépôts les plus récents qui ont une image ; nombre de dépôts non illustrés."""
        if cap <= 0 or not deposits:
            return [], 0
        recent = sorted(deposits, key=lambda d: d.appeared_at)[-cap:]
        out = []
        for d in recent:
            card = self._alert_card(d, names.get(d.camera_id, d.camera_id))
            if card is not None:
                out.append((d, card))
        return out, max(0, len(deposits) - cap)

    def _email_text(
        self,
        subject: str,
        payload: dict,
        deposits: list[Deposit] | None = None,
        names: dict[str, str] | None = None,
        max_images: int = 0,
    ) -> None:
        c = self.cfg.email
        if not (c.host and c.sender and c.recipients):
            raise ValueError("email.host, email.sender et email.recipients sont requis")
        msg = EmailMessage()
        msg["Subject"], msg["From"], msg["To"] = subject, c.sender, ", ".join(c.recipients)
        images, hidden = self._summary_images(deposits or [], names or {}, max_images)
        text = payload["text"]
        if images or hidden:
            note = []
            if images:
                files = ", ".join(f"depot-{d.id}.jpg" for d, _ in images)
                note.append(
                    f"Images jointes ({files}) : l'objet apparu est dans le cadre rouge ; en bas, gros plans "
                    "avant / après."
                )
            if hidden:
                note.append(f"{hidden} autres dépôts : voir l'interface.")
            text += "\n\n" + "\n".join(note)
        msg.set_content(text + "\n\nMessage automatique DepotWatch.")
        if deposits is not None:  # synthèse : version HTML, même sans image
            from depotwatch.services.daily_summary import summary_html

            cids = {d.id: make_msgid(domain="depotwatch") for d, _ in images}
            msg.add_alternative(summary_html(text, {k: v[1:-1] for k, v in cids.items()}), subtype="html")
            for d, card in images:
                msg.get_payload()[1].add_related(card, maintype="image", subtype="jpeg", cid=cids[d.id])
            for d, card in images:
                msg.add_attachment(card, maintype="image", subtype="jpeg", filename=f"depot-{d.id}.jpg")
        send_mail(c, msg)

    def _webhook(self, payload: dict) -> None:
        url = self.cfg.webhook.url
        if not url:
            raise ValueError("webhook.url non défini")
        last: Exception | None = None
        for _ in range(3):
            try:
                r = httpx.post(url, json=payload, timeout=10)
                r.raise_for_status()
                return
            except httpx.HTTPError as exc:
                last = exc
        raise last  # type: ignore[misc]

    def _email(self, payload: dict, dep: Deposit) -> None:
        c = self.cfg.email
        if not (c.host and c.sender and c.recipients):
            raise ValueError("email.host, email.sender et email.recipients sont requis")
        msg = EmailMessage()
        msg["Subject"] = f"[DepotWatch] Dépôt suspect — {payload['camera_name']} — {dep.appeared_at:%d/%m %H:%M}"
        msg["From"] = c.sender
        msg["To"] = ", ".join(c.recipients)
        card = self._alert_card(dep, payload["camera_name"])
        lines = [payload["text"], ""]
        if card is not None:
            lines.append(
                "Image de synthèse : l'objet apparu est dans le cadre rouge ; en bas, gros plans avant / après."
            )
        else:
            lines.append("Images jointes : l'objet apparu est dans le cadre rouge (annotee.jpg).")
        if dep.verification:
            lines += ["", "Vérifications : " + dep.verification]
        lines += ["", "Message automatique DepotWatch."]
        msg.set_content("\n".join(lines))
        if card is not None:
            cid = make_msgid(domain="depotwatch")
            url = payload.get("url")
            link = f'<p><a href="{html.escape(url)}">{html.escape(url)}</a></p>' if url else ""
            checks = f"<p><b>Vérifications</b> : {html.escape(dep.verification)}</p>" if dep.verification else ""
            msg.add_alternative(
                f"<p>{html.escape(payload['text'])}</p>{link}"
                "<p>L'objet apparu est dans le <b>cadre rouge</b> ; en bas, gros plans <b>avant / après</b>.</p>"
                f'<p><img src="cid:{cid[1:-1]}" alt="Synthèse du dépôt" style="max-width:100%"></p>'
                f"{checks}<p><small>Message automatique DepotWatch.</small></p>",
                subtype="html",
            )
            msg.get_payload()[1].add_related(card, maintype="image", subtype="jpeg", cid=cid)
            msg.add_attachment(card, maintype="image", subtype="jpeg", filename="synthese.jpg")
        files = [(dep.annotated_path, "annotee.jpg"), (dep.timeline_path, "frise.jpg"), (dep.after_path, "apres.jpg")]
        if c.attach_author:
            files.append((dep.author_path, "auteur.jpg"))
        for rel, name in files:
            img = self.evidence_root / rel if rel and self.evidence_root else None
            if img is not None and img.is_file():
                msg.add_attachment(img.read_bytes(), maintype="image", subtype="jpeg", filename=name)
        send_mail(c, msg)

    def _alert_card(self, dep: Deposit, camera_name: str) -> bytes | None:
        """Image de synthèse (JPEG) ; None si l'image après manque ou si le rendu échoue (courriel simple)."""
        try:
            after = self._read(dep.after_path)
            if after is None:
                return None
            card = render_alert_card(
                after,
                self._read(dep.before_path),
                dep.bbox,
                f"Depot suspect n {dep.id} - {camera_name} - apparu le {dep.appeared_at:%d/%m/%Y a %H:%M:%S}",
                f"APRES  {dep.appeared_at:%H:%M:%S}",
                "AVANT l'apparition",
            )
            ok, buf = cv2.imencode(".jpg", card, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return buf.tobytes() if ok else None
        except Exception as exc:  # noqa: BLE001 — le courriel part quand même, sans synthèse
            log.warning("image de synthèse du courriel impossible : %s", exc)
            return None

    def _read(self, rel: str | None) -> np.ndarray | None:
        if not rel or self.evidence_root is None:
            return None
        return read_jpeg(self.evidence_root / rel)

    def _tcp(self, dep: Deposit) -> None:
        c = self.cfg.tcp
        if not c.host:
            raise ValueError("tcp.host non défini")
        message = c.message.replace("{camera_id}", dep.camera_id).replace("{deposit_id}", str(dep.id))
        with socket.create_connection((c.host, c.port), timeout=5) as sock:
            sock.sendall(message.encode("utf-8"))


def record_result(repo) -> ResultCallback:
    def _cb(deposit_id: int, channel: str, ok: bool, error: str | None) -> None:
        repo.add_notification(deposit_id, channel, ok, error, datetime.now().astimezone())

    return _cb
