"""Dossier de constat d'un dépôt (spec 019) : PDF « travaux » et « police », archive des pièces, envoi.

- « travaux » (enlèvement) : où, quand, quoi, photos de l'objet. Aucune donnée personnelle.
- « police » (verbalisation) : dossier complet, plaques RETENUES seulement, références de l'enregistrement
  VMS à saisir, empreintes SHA-256 ; archive ZIP des pièces originales avec manifeste.
Les plaques ne sont jamais journalisées ni placées dans le sujet d'un courriel.
"""

from __future__ import annotations

import hashlib
import io
import logging
import smtplib
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path

from depotwatch.models.domain import DepositStatus
from depotwatch.services.detector import label_fr

log = logging.getLogger(__name__)

KINDS = ("travaux", "police")
TITLES = {"travaux": "Service travaux — enlèvement", "police": "Police — constat en vue de verbalisation"}
VMS_MARGIN_S = 120  # plage à extraire du VMS : visite ± 2 min
DISCLAIMER = (
    "Document produit par un système automatisé de détection, à partir des images de la caméra. "
    "Les enregistrements originaux du VMS font foi : la plage horaire ci-dessous permet de les extraire."
)
REPLACE = {"✓": "oui", "✗": "non", "≈": "~", "−": "-", "→": "->", "…": "...", "’": "'"}


class DossierRefused(Exception):
    """Dossier refusé (dépôt non qualifié, destinataires absents…) ; message destiné à l'agent."""


@dataclass(slots=True)
class Dossier:
    kind: str
    pdf: bytes
    sha256: str  # empreinte du PDF
    filename: str
    images: list[str] = field(default_factory=list)  # pièces intégrées (noms de fichiers)
    zip: bytes | None = None


def _txt(s: str | None) -> str:
    s = s or ""
    for a, b in REPLACE.items():
        s = s.replace(a, b)
    return s.encode("cp1252", "replace").decode("cp1252")  # polices de base du PDF (WinAnsi)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def retained_plates(dep, repo) -> list[dict]:
    """Plaques que le dossier police peut citer : uniquement celles retenues (jamais « incertain »), jamais une
    plaque rejetée par un agent."""
    out: list[dict] = []
    feedback = repo.plate_feedback(dep.id)
    if dep.plate_verdict in ("identifié", "probable", "confirmé"):
        links = [p for p in repo.deposit_plates(dep.id) if feedback.get(p["read"].id) != "wrong"]
        if dep.plate_verdict == "confirmé":
            links = [p for p in links if feedback.get(p["read"].id) == "ok"]
        else:
            links = links[:1]  # le candidat retenu seulement
        for p in links:
            agent = " — confirmée par un agent" if feedback.get(p["read"].id) == "ok" else ""
            out.append(
                {
                    "plate": p["read"].text,
                    "source": f"caméra de plaques, lue le {p['read'].ts.astimezone():%d/%m/%Y à %H:%M:%S}",
                    "level": f"{dep.plate_verdict}{agent}",
                }
            )
    hd = repo.hd_plate(dep.id)
    if hd and hd.get("pattern") and feedback.get(0) != "wrong":
        ok_agent = feedback.get(0) == "ok"
        if ok_agent or hd.get("level") in ("identifié-2", "lue-hd"):
            from depotwatch.services.hd_plate import HdPlate

            shown = HdPlate(hd["pattern"], hd["fmt"], hd["readings"], hd["agree"], 0.0).display()
            if not any(o["plate"].replace("-", "") == hd["pattern"] for o in out):
                level = {"identifié-2": "deux sources concordantes", "lue-hd": "lue sur la vidéo HD"}.get(
                    hd["level"], hd["level"]
                )
                out.append(
                    {
                        "plate": shown,
                        "source": f"vidéo HD de la caméra du dépôt ({hd['agree']} lectures concordantes sur "
                        f"{hd['readings']})",
                        "level": level + (" — confirmée par un agent" if ok_agent else " — à confirmer sur la vidéo"),
                    }
                )
    return out


def _pieces(dep, kind: str, store, include_video: bool) -> list[tuple[str, str, Path]]:
    """(titre, nom, chemin) des pièces du dossier, dans l'ordre de lecture."""
    folder = store.root / Path(dep.after_path).parent if dep.after_path else None
    want = [("Objet signalé", dep.annotated_path), ("Après le dépôt", dep.after_path)]
    if kind == "police":
        want = [
            ("Objet signalé", dep.annotated_path),
            ("Avant le dépôt", dep.before_path),
            ("Après le dépôt", dep.after_path),
            ("Frise avant le fait", dep.timeline_path),
            ("Auteur probable au contact de l'objet", dep.author_path),
        ]  # l'image « passage » est exclue : un autre usager (et sa plaque) y figure souvent au premier plan
        if folder is not None:
            want += [("Véhicule lu sur la vidéo HD", str(folder.relative_to(store.root) / "vehicule_hd.jpg")),
                     ("Plaque lue sur la vidéo HD", str(folder.relative_to(store.root) / "plaque_hd.jpg"))]  # fmt: skip
    out = []
    for title, rel in want:
        if rel and (store.root / rel).is_file():
            out.append((title, Path(rel).name, store.root / rel))
    if kind == "police" and include_video and dep.clip_path and (store.root / dep.clip_path).is_file():
        out.append(("Séquence vidéo", Path(dep.clip_path).name, store.root / dep.clip_path))
    return out


def build(dep, kind: str, repo, store, cfg, camera_name: str, user: str, compress: bool = True) -> Dossier:
    if kind not in KINDS:
        raise DossierRefused(f"dossier inconnu : {kind}")
    if kind == "police" and dep.status != DepositStatus.TRUE_POSITIVE:
        raise DossierRefused("dossier police : le dépôt doit d'abord être qualifié « vrai dépôt » par un agent")
    now = datetime.now().astimezone()
    pieces = _pieces(dep, kind, store, cfg.include_video)
    hashes = {name: _sha(path.read_bytes()) for _, name, path in pieces}
    plates = retained_plates(dep, repo) if kind == "police" else []
    pdf = _pdf(dep, kind, cfg, camera_name, user, now, pieces, hashes, plates, repo, compress)
    sha = _sha(pdf)
    filename = f"constat-{dep.id}-{kind}.pdf"
    zbytes = None
    if kind == "police":
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("dossier.pdf", pdf)
            for _, name, path in pieces:
                z.write(path, name)
            manifest = [f"{sha}  dossier.pdf"] + [f"{hashes[n]}  {n}" for _, n, _ in pieces]
            z.writestr("manifeste-sha256.txt", "\n".join(manifest) + "\n")
        zbytes = buf.getvalue()
    return Dossier(kind, pdf, sha, filename, [n for _, n, p in pieces if p.suffix.lower() == ".jpg"], zbytes)


def _pdf(dep, kind, cfg, camera_name, user, now, pieces, hashes, plates, repo, compress) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    st = getSampleStyleSheet()
    small = st["BodyText"].clone("small", fontSize=8, leading=10, textColor=colors.HexColor("#555555"))
    P = lambda s, style=st["BodyText"]: Paragraph(_txt(s), style)  # noqa: E731
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm, bottomMargin=14 * mm,
        title=_txt(f"Constat n° {dep.id} — {TITLES[kind]}"), author="DepotWatch", pageCompression=int(compress),
    )  # fmt: skip
    t_app = dep.appeared_at.astimezone()
    story = [
        P(cfg.site_name or "Constat de dépôt clandestin", st["Title"]),
        P(f"{TITLES[kind]} — dossier n° {dep.id}", st["Heading2"]),
    ]
    rows = [
        ["Lieu (caméra)", camera_name],
        ["Apparition de l'objet", f"{t_app:%d/%m/%Y à %H:%M:%S}"],
        ["Objet estimé", label_fr(dep.label) if dep.label else "non reconnu"],
        ["Statut", "vrai dépôt (qualifié par un agent)" if dep.status == DepositStatus.TRUE_POSITIVE else dep.status],
    ]
    if dep.note:
        rows.append(["Remarque de l'agent", dep.note])
    if kind == "police" and dep.visit_start:
        rows.append(["Présence sur place", f"{dep.visit_start.astimezone():%H:%M:%S} - "
                                           f"{(dep.visit_end or dep.appeared_at).astimezone():%H:%M:%S}"])  # fmt: skip
    if kind == "travaux":
        rows.append(["Action demandée", "enlèvement de l'objet"])
    table = Table([[P(a), P(b)] for a, b in rows], colWidths=[48 * mm, 130 * mm])
    table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f0f0f0"))]))  # fmt: skip
    story += [table, Spacer(1, 6 * mm)]

    if kind == "police":
        story.append(P("Véhicule et plaque", st["Heading3"]))
        if plates:
            pt = Table(
                [[P("<b>Plaque</b>"), P("<b>Source</b>"), P("<b>Niveau</b>")]]
                + [[P(f"<b>{p['plate']}</b>"), P(p["source"]), P(p["level"])] for p in plates],
                colWidths=[34 * mm, 90 * mm, 54 * mm],
            )
            pt.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.grey)]))
            story += [pt, P("Toute plaque est à confirmer sur l'enregistrement original avant verbalisation.", small)]
        else:
            story.append(P("Aucune plaque retenue (véhicule non lu, lecture incertaine ou rejetée par un agent)."))
        if dep.verification:
            story += [Spacer(1, 3 * mm), P("Vérifications automatiques", st["Heading3"]), P(dep.verification, small)]
        a = (dep.visit_start or dep.appeared_at) - timedelta(seconds=VMS_MARGIN_S)
        b = max(dep.visit_end or dep.appeared_at, dep.appeared_at) + timedelta(seconds=VMS_MARGIN_S)
        story += [
            Spacer(1, 3 * mm),
            P("Enregistrement original à extraire du VMS", st["Heading3"]),
            P(f"Caméra « {camera_name} », du {a.astimezone():%d/%m/%Y %H:%M:%S} au {b.astimezone():%H:%M:%S}."),
        ]

    story.append(P("Images", st["Heading3"]))
    for title, _name, path in pieces:
        if path.suffix.lower() != ".jpg":
            continue
        img = Image(str(path))
        w, h = img.imageWidth, img.imageHeight
        maxw, maxh = 178 * mm, 105 * mm
        k = min(maxw / w, maxh / h, 1.0 if w < 400 else 99)
        img.drawWidth, img.drawHeight = w * k, h * k
        story.append(KeepTogether([P(f"<b>{title}</b>"), img, Spacer(1, 4 * mm)]))

    story += [P("Intégrité et traçabilité", st["Heading3"]), P(DISCLAIMER, small)]
    if kind == "police" and pieces:
        ht = Table([[P(n, small), P(hashes[n], small)] for _, n, _ in pieces], colWidths=[40 * mm, 138 * mm])
        ht.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.2, colors.lightgrey)]))
        story += [P("Empreintes SHA-256 des pièces (archive jointe, manifeste-sha256.txt) :", small), ht]
    story.append(P(f"Dossier produit le {now:%d/%m/%Y à %H:%M} par {user}, depuis la fiche n° {dep.id}.", small))
    doc.build(story)
    return buf.getvalue()


def send(dossier: Dossier, dep, kind: str, cfg, mail, repo, user: str) -> bool:
    """Envoi par courriel aux destinataires du service ; chaque tentative est consignée (succès ou erreur)."""
    to = cfg.recipients.get(kind) or []
    if not to:
        raise DossierRefused(f"aucun destinataire configuré pour « {kind} » (exports.recipients.{kind})")
    if not (mail.host and mail.sender):
        raise DossierRefused("serveur de courriel non configuré (notifications.email.host et sender)")
    msg = EmailMessage()
    # sujet sans plaque ni donnée personnelle
    msg["Subject"] = f"[DepotWatch] Constat n° {dep.id} — {TITLES[kind]} — {dep.appeared_at.astimezone():%d/%m/%Y}"
    msg["From"], msg["To"] = mail.sender, ", ".join(to)
    body = [
        f"Dossier de constat n° {dep.id} ({TITLES[kind]}).",
        f"Apparition de l'objet : {dep.appeared_at.astimezone():%d/%m/%Y à %H:%M}.",
        f"Empreinte SHA-256 du dossier : {dossier.sha256}",
    ]
    zip_ok = dossier.zip is not None and len(dossier.zip) <= cfg.max_attachment_mb * 1024 * 1024
    if dossier.zip is not None and not zip_ok:
        body.append("Archive des pièces trop volumineuse pour le courriel : disponible sur la fiche.")
    msg.set_content("\n".join(body) + "\n\nMessage envoyé depuis DepotWatch par " + user + ".")
    msg.add_attachment(dossier.pdf, maintype="application", subtype="pdf", filename=dossier.filename)
    if zip_ok:
        msg.add_attachment(dossier.zip, maintype="application", subtype="zip",
                           filename=dossier.filename.replace(".pdf", ".zip"))  # fmt: skip
    now = datetime.now().astimezone()
    try:
        with smtplib.SMTP(mail.host, mail.port, timeout=20) as smtp:
            if mail.starttls:
                smtp.starttls()
            if mail.username and mail.password:
                smtp.login(mail.username, mail.password)
            smtp.send_message(msg)
    except Exception as exc:  # noqa: BLE001 — consigné, l'agent réessaie
        repo.add_export(dep.id, kind, "send", user, to, dossier.sha256, False, type(exc).__name__, now)
        log.warning("dossier %d (%s) : envoi échoué (%s)", dep.id, kind, type(exc).__name__)
        return False
    repo.add_export(dep.id, kind, "send", user, to, dossier.sha256, True, None, now)
    log.info("dossier %d (%s) envoyé à %d destinataire(s)", dep.id, kind, len(to))
    return True
