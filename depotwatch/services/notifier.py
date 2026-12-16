"""Notifications sortantes (webhook, courriel, TCP vers le VMS). Désactivées par défaut."""

from __future__ import annotations

import logging
import smtplib
import socket
import threading
from collections.abc import Callable
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

import httpx

from depotwatch.config import NotificationsConfig
from depotwatch.models.domain import Deposit
from depotwatch.services.detector import label_fr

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

    def notify_text(self, subject: str, text: str) -> dict[str, bool]:
        """Message texte libre (synthèse quotidienne, spec 026) : courriel et webhook actifs, sans pièce jointe."""
        payload = {"event": "summary.daily", "at": datetime.now().astimezone().isoformat(), "subject": subject,
                   "text": text}  # fmt: skip
        results: dict[str, bool] = {}
        for name, on, send in (
            ("webhook", self.cfg.webhook.enabled, lambda: self._webhook(payload)),
            ("email", self.cfg.email.enabled, lambda: self._email_text(subject, payload)),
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

    def _email_text(self, subject: str, payload: dict) -> None:
        c = self.cfg.email
        if not (c.host and c.sender and c.recipients):
            raise ValueError("email.host, email.sender et email.recipients sont requis")
        msg = EmailMessage()
        msg["Subject"], msg["From"], msg["To"] = subject, c.sender, ", ".join(c.recipients)
        msg.set_content(payload["text"] + "\n\nMessage automatique DepotWatch.")
        with smtplib.SMTP(c.host, c.port, timeout=20) as smtp:
            if c.starttls:
                smtp.starttls()
            if c.username and c.password:
                smtp.login(c.username, c.password)
            smtp.send_message(msg)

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
        msg.set_content(payload["text"] + "\n\nMessage automatique DepotWatch.")
        if dep.after_path:
            img = self.evidence_root / dep.after_path
            if img.is_file():
                msg.add_attachment(img.read_bytes(), maintype="image", subtype="jpeg", filename="apres.jpg")
        with smtplib.SMTP(c.host, c.port, timeout=20) as smtp:
            if c.starttls:
                smtp.starttls()
            if c.username and c.password:
                smtp.login(c.username, c.password)
            smtp.send_message(msg)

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
