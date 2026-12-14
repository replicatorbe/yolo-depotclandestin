"""Constat de dépôt clandestin (specs 019 et 020) : un seul document pour tous les services destinataires.

Le constat réunit tout ce qu'il faut pour donner suite — faits, photos, frise, auteur probable, véhicule et
plaque RETENUE, plage de l'enregistrement original à extraire du VMS, empreintes SHA-256 — dans un vocabulaire
factuel : il n'impose aucune suite aux services qui le reçoivent. Archive ZIP des pièces avec manifeste.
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
from xml.sax.saxutils import escape

from depotwatch.models.domain import DepositStatus
from depotwatch.services.detector import label_fr

log = logging.getLogger(__name__)

KIND = "constat"
TITLE = "Constat de dépôt clandestin"
VMS_MARGIN_S = 120  # plage à extraire du VMS : visite ± 2 min
FOLLOW_UP = [
    ("Enlèvement", "objet à enlever à l'endroit indiqué (voir photos)."),
    ("Identification", "éléments d'identification ci-dessous, à la disposition des services compétents."),
]
DISCLAIMER = (
    "Document produit par un système automatisé de détection, à partir des images de la caméra, et qualifié "
    "« vrai dépôt » par un agent. Les enregistrements originaux du VMS font foi : la plage horaire indiquée "
    "permet de les extraire."
)
REPLACE = {"✓": "oui", "✗": "non", "≈": "~", "−": "-", "→": "->", "…": "...", "’": "'"}


class DossierRefused(Exception):
    """Constat refusé (dépôt non qualifié, destinataires absents…) ; message destiné à l'agent."""


@dataclass(slots=True)
class Dossier:
    pdf: bytes
    sha256: str  # empreinte du PDF
    filename: str
    images: list[str] = field(default_factory=list)  # pièces intégrées (noms de fichiers)
    zip: bytes | None = None
    kind: str = KIND


def _txt(s: str | None) -> str:
    s = s or ""
    for a, b in REPLACE.items():
        s = s.replace(a, b)
    return s.encode("cp1252", "replace").decode("cp1252")  # polices de base du PDF (WinAnsi)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def retained_plates(dep, repo) -> list[dict]:
    """Plaques que le constat peut citer : uniquement celles retenues (jamais « incertain »), jamais une plaque
    rejetée par un agent."""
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


def _pieces(dep, store, include_video: bool) -> list[tuple[str, str, Path]]:
    """(titre, nom, chemin) des pièces du constat, dans l'ordre de lecture."""
    folder = Path(dep.after_path).parent if dep.after_path else None
    want = [
        ("Objet signalé", dep.annotated_path),
        ("Avant le dépôt", dep.before_path),
        ("Après le dépôt", dep.after_path),
        ("Frise avant le fait", dep.timeline_path),
        ("Auteur probable au contact de l'objet", dep.author_path),
    ]  # l'image « passage » est exclue : un autre usager (et sa plaque) y figure souvent au premier plan
    if folder is not None:
        want += [("Véhicule lu sur la vidéo HD", str(folder / "vehicule_hd.jpg")),
                 ("Plaque lue sur la vidéo HD", str(folder / "plaque_hd.jpg"))]  # fmt: skip
    out = [(t, Path(rel).name, store.root / rel) for t, rel in want if rel and (store.root / rel).is_file()]
    if include_video and dep.clip_path and (store.root / dep.clip_path).is_file():
        out.append(("Séquence vidéo", Path(dep.clip_path).name, store.root / dep.clip_path))
    return out


def build(dep, repo, store, cfg, camera_name: str, user: str, compress: bool = True) -> Dossier:
    if dep.status != DepositStatus.TRUE_POSITIVE:
        raise DossierRefused("constat : le dépôt doit d'abord être qualifié « vrai dépôt » par un agent")
    now = datetime.now().astimezone()
    pieces = _pieces(dep, store, cfg.include_video)
    hashes = {name: _sha(path.read_bytes()) for _, name, path in pieces}
    plates = retained_plates(dep, repo)
    pdf = _pdf(dep, cfg, camera_name, user, now, pieces, hashes, plates, compress)
    sha = _sha(pdf)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("constat.pdf", pdf)
        for _, name, path in pieces:
            z.write(path, name)
        manifest = [f"{sha}  constat.pdf"] + [f"{hashes[n]}  {n}" for _, n, _ in pieces]
        z.writestr("manifeste-sha256.txt", "\n".join(manifest) + "\n")
    images = [n for _, n, p in pieces if p.suffix.lower() == ".jpg"]
    return Dossier(pdf, sha, f"constat-{dep.id}.pdf", images, buf.getvalue())


def _pdf(dep, cfg, camera_name, user, now, pieces, hashes, plates, compress) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    st = getSampleStyleSheet()
    small = st["BodyText"].clone("small", fontSize=8, leading=10, textColor=colors.HexColor("#555555"))

    def P(s, style=st["BodyText"], bold=False):  # noqa: N802
        # Paragraph interprète un balisage (<img>, <a>…) : tout texte variable (remarque de l'agent, plaque
        # reçue d'un équipement, nom de caméra) est échappé ; seul le gras est ajouté ici.
        text = escape(_txt(s))
        return Paragraph(f"<b>{text}</b>" if bold else text, style)

    grid = [("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP")]
    head = grid + [("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f0f0f0"))]
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm, bottomMargin=14 * mm,
        title=_txt(f"{TITLE} n° {dep.id}"), author="DepotWatch", pageCompression=int(compress),
    )  # fmt: skip
    t_app = dep.appeared_at.astimezone()
    story = (
        [P(cfg.site_name, st["Title"]), P(f"{TITLE} — n° {dep.id}", st["Heading2"])]
        if cfg.site_name
        else [P(f"{TITLE} — n° {dep.id}", st["Title"])]
    )

    rows = [
        ["Lieu (caméra)", camera_name],
        ["Apparition de l'objet", f"{t_app:%d/%m/%Y à %H:%M:%S}"],
        ["Objet estimé", label_fr(dep.label) if dep.label else "non reconnu"],
        ["Qualification", "vrai dépôt (qualifié par un agent)"],
    ]
    if dep.visit_start:
        rows.append(["Présence sur place", f"{dep.visit_start.astimezone():%H:%M:%S} - "
                                           f"{(dep.visit_end or dep.appeared_at).astimezone():%H:%M:%S}"])  # fmt: skip
    if dep.note:
        rows.append(["Remarque de l'agent", dep.note])
    t = Table([[P(a), P(b)] for a, b in rows], colWidths=[48 * mm, 130 * mm])
    t.setStyle(TableStyle(head))
    story += [t, Spacer(1, 4 * mm), P("Suites possibles", st["Heading3"])]
    t = Table([[P(a), P(b)] for a, b in FOLLOW_UP], colWidths=[48 * mm, 130 * mm])
    t.setStyle(TableStyle(head))
    story += [t, Spacer(1, 4 * mm), P("Véhicule et plaque", st["Heading3"])]

    if plates:
        pt = Table(
            [[P("Plaque", bold=True), P("Source", bold=True), P("Niveau", bold=True)]]
            + [[P(p["plate"], bold=True), P(p["source"]), P(p["level"])] for p in plates],
            colWidths=[34 * mm, 90 * mm, 54 * mm],
        )
        pt.setStyle(TableStyle(grid))
        story += [pt, P("Plaque à confirmer sur l'enregistrement original du VMS.", small)]
    else:
        story.append(P("Aucune plaque retenue (véhicule non lu, lecture incertaine ou rejetée par un agent)."))
    a = (dep.visit_start or dep.appeared_at) - timedelta(seconds=VMS_MARGIN_S)
    b = max(dep.visit_end or dep.appeared_at, dep.appeared_at) + timedelta(seconds=VMS_MARGIN_S)
    story += [
        Spacer(1, 3 * mm),
        P("Enregistrement original à extraire du VMS", st["Heading3"]),
        P(f"Caméra « {camera_name} », du {a.astimezone():%d/%m/%Y %H:%M:%S} au {b.astimezone():%H:%M:%S}."),
    ]
    if dep.verification:
        story += [Spacer(1, 3 * mm), P("Vérifications automatiques", st["Heading3"]), P(dep.verification, small)]

    first = True
    for title, _name, path in pieces:
        if path.suffix.lower() != ".jpg":
            continue
        img = Image(str(path))
        w, h = img.imageWidth, img.imageHeight
        k = min(178 * mm / w, 105 * mm / h, 1.0 if w < 400 else 99)
        img.drawWidth, img.drawHeight = w * k, h * k
        block = [P("Images", st["Heading3"])] if first else []  # intertitre jamais seul en bas de page
        story.append(KeepTogether([*block, P(title, bold=True), img, Spacer(1, 4 * mm)]))
        first = False

    story += [P("Intégrité et traçabilité", st["Heading3"]), P(DISCLAIMER, small)]
    if pieces:
        ht = Table([[P(n, small), P(hashes[n], small)] for _, n, _ in pieces], colWidths=[40 * mm, 138 * mm])
        ht.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.2, colors.lightgrey)]))
        story += [P("Empreintes SHA-256 des pièces (archive jointe, manifeste-sha256.txt) :", small), ht]
    story.append(P(f"Constat produit le {now:%d/%m/%Y à %H:%M} par {user}, depuis la fiche n° {dep.id}.", small))
    doc.build(story)
    return buf.getvalue()


def send(dossier: Dossier, dep, cfg, mail, repo, user: str) -> bool:
    """Un seul courriel à tous les destinataires configurés ; chaque tentative est consignée."""
    to = list(cfg.recipients)
    if not to:
        raise DossierRefused("aucun destinataire configuré (exports.recipients)")
    if not (mail.host and mail.sender):
        raise DossierRefused("serveur de courriel non configuré (notifications.email.host et sender)")
    msg = EmailMessage()
    # sujet sans plaque ni donnée personnelle
    msg["Subject"] = f"[DepotWatch] {TITLE} n° {dep.id} — {dep.appeared_at.astimezone():%d/%m/%Y}"
    msg["From"], msg["To"] = mail.sender, ", ".join(to)
    body = [
        f"{TITLE} n° {dep.id}, objet apparu le {dep.appeared_at.astimezone():%d/%m/%Y à %H:%M}.",
        "Le constat ci-joint réunit les éléments utiles à l'enlèvement et à l'identification.",
        f"Empreinte SHA-256 du constat : {dossier.sha256}",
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
        repo.add_export(dep.id, KIND, "send", user, to, dossier.sha256, False, type(exc).__name__, now)
        log.warning("constat %d : envoi échoué (%s)", dep.id, type(exc).__name__)
        return False
    repo.add_export(dep.id, KIND, "send", user, to, dossier.sha256, True, None, now)
    log.info("constat %d envoyé à %d destinataire(s)", dep.id, len(to))
    return True
