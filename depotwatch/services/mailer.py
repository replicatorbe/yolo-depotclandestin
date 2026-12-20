"""Envoi d'un courriel par le serveur SMTP configuré (alerte, supervision, synthèse, constat)."""

from __future__ import annotations

import smtplib
from email.message import EmailMessage

from depotwatch.config import EmailConfig

TIMEOUT_S = 20


def send_mail(cfg: EmailConfig, msg: EmailMessage) -> None:
    """Connexion, STARTTLS si configuré, identification si des identifiants sont donnés, envoi.

    Les erreurs remontent à l'appelant, qui les consigne (sans jamais afficher le mot de passe)."""
    with smtplib.SMTP(cfg.host, cfg.port, timeout=TIMEOUT_S) as smtp:
        if cfg.starttls:
            smtp.starttls()
        if cfg.username and cfg.password:
            smtp.login(cfg.username, cfg.password)
        smtp.send_message(msg)
