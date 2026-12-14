"""Routes web (HTML + JSON). Les vues sont les gabarits Jinja2 de `depotwatch/views`."""

from __future__ import annotations

import secrets
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from depotwatch.config import AppConfig
from depotwatch.models.domain import STATUS_LABELS, Deposit, DepositStatus
from depotwatch.models.repository import DepositRepository
from depotwatch.services.detector import label_fr

VIEWS = Path(__file__).resolve().parent.parent / "views"
EDITABLE_STATUSES = {DepositStatus.TRUE_POSITIVE, DepositStatus.FALSE_POSITIVE, DepositStatus.REMOVED}


class StatusUpdate(BaseModel):
    status: str
    note: str | None = None


# images montrant une plaque ou le véhicule lu : leur consultation est tracée
PLATE_IMAGES = ("_lp.jpg", "_veh.jpg", "plaque_hd.jpg", "vehicule_hd.jpg")


def create_app(cfg: AppConfig, repo: DepositRepository, cameras: dict, supervisor=None) -> FastAPI:
    """`cameras` : identifiant → CameraController (ou objet compatible)."""
    app = FastAPI(title="DepotWatch", docs_url=None, redoc_url=None)
    hosts = cfg.web.effective_hosts
    if hosts != ["*"]:  # protège le mode local sans mot de passe contre le « DNS rebinding »
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    @app.middleware("http")
    async def csrf_and_headers(request: Request, call_next):
        # CSRF : un formulaire d'un autre site ne doit pas pouvoir qualifier un dépôt (identifiants Basic
        # renvoyés automatiquement par le navigateur). Les navigateurs envoient Origin sur les POST.
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            origin = request.headers.get("origin") or request.headers.get("referer")
            if origin and urlsplit(origin).netloc != request.headers.get("host", ""):
                return PlainTextResponse("origine refusée", status_code=403)
        response = await call_next(request)
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
            "script-src 'self' 'unsafe-inline'; frame-ancestors 'none'",
        )
        return response

    templates = Jinja2Templates(directory=str(VIEWS / "templates"))
    templates.env.filters["label_fr"] = label_fr
    templates.env.filters["dt"] = lambda d, fmt="%d/%m/%Y %H:%M:%S": d.strftime(fmt) if d else "—"
    evidence_root = cfg.evidence_dir.resolve()
    security = HTTPBasic(auto_error=False)

    def auth(credentials: HTTPBasicCredentials | None = Depends(security)) -> None:
        if cfg.web.open_access:
            return
        ok = (
            credentials is not None
            and secrets.compare_digest(credentials.username.encode(), (cfg.web.username or "").encode())
            and secrets.compare_digest(credentials.password.encode(), (cfg.web.password or "").encode())
        )
        if not ok:
            raise HTTPException(401, "authentification requise", headers={"WWW-Authenticate": "Basic"})

    app.mount("/static", StaticFiles(directory=str(VIEWS / "static")), name="static")
    camera_names = {c.id: c.name for c in cfg.cameras}

    def ctx(request: Request, **kw) -> dict:
        live = cfg.plates.enabled and cfg.plates.live_view
        kw.setdefault("problems", supervisor.problems() if supervisor is not None else [])
        return {
            "request": request,
            "camera_names": camera_names,
            "status_labels": STATUS_LABELS,
            "live_plates": live,
            **kw,
        }

    def get_deposit(deposit_id: int) -> Deposit:
        dep = repo.get(deposit_id)
        if dep is None:
            raise HTTPException(404, "dépôt inconnu")
        return dep

    def apply_status(dep: Deposit, status: str, note: str | None) -> Deposit:
        try:
            new = DepositStatus(status)
        except ValueError as exc:
            raise HTTPException(400, f"statut invalide : {status}") from exc
        if new not in EDITABLE_STATUSES:
            raise HTTPException(400, f"statut non modifiable : {status}")
        now = datetime.now().astimezone()
        dep.status, dep.updated_at = new, now
        if note is not None:
            dep.note = note.strip() or None
        if new == DepositStatus.REMOVED and dep.removed_at is None:
            dep.removed_at = now
        repo.update(dep)
        if new in (DepositStatus.FALSE_POSITIVE, DepositStatus.REMOVED):
            cam = cameras.get(dep.camera_id)
            if cam is not None and dep.id is not None:
                cam.request_discard(dep.id)
        return dep

    # -- pages ----------------------------------------------------------------
    @app.get("/", dependencies=[Depends(auth)])
    def index(request: Request, status: str | None = None, camera: str | None = None, sort: str | None = None):
        order = "confidence" if sort == "confiance" else "date"
        deposits = repo.list(limit=200, status=status or None, camera_id=camera or None, order=order)
        statuses = [c.status() for c in cameras.values()]
        return templates.TemplateResponse(
            request,
            "index.html",
            ctx(request, deposits=deposits, cameras=statuses, f_status=status, f_camera=camera, f_sort=sort),
        )

    @app.get("/deposits/{deposit_id}", dependencies=[Depends(auth)])
    def deposit_page(request: Request, deposit_id: int, credentials: HTTPBasicCredentials | None = Depends(security)):
        dep = get_deposit(deposit_id)
        feedback = repo.plate_feedback(deposit_id)
        plates = [] if dep.plate_verdict == "rejeté" else repo.deposit_plates(deposit_id)
        plates = [p for p in plates if feedback.get(p["read"].id) != "wrong"]  # rejetées par un agent : masquées
        if dep.plate_verdict == "confirmé":
            plates = [p for p in plates if feedback.get(p["read"].id) == "ok"]
        hd = repo.hd_plate(deposit_id)
        hd_view = None
        if hd and hd.get("pattern") and feedback.get(0) != "wrong" and hd.get("level") != "aucune":
            from depotwatch.services.hd_plate import HdPlate

            hp = HdPlate(hd["pattern"], hd["fmt"], hd["readings"], hd["agree"], 0.0)
            hd_view = {**hd, "display": hp.display(), "agent": feedback.get(0)}
        elif hd:
            hd_view = {**hd, "display": None, "agent": feedback.get(0)}
        shows_plate = bool(plates or (hd_view and hd_view["display"]))
        if shows_plate:  # consultation d'une donnée de plaque : toujours tracée (qui, quand, quel dépôt)
            user = credentials.username if credentials and credentials.username else "local"
            repo.log_plate_access(deposit_id, user, datetime.now().astimezone())
        return templates.TemplateResponse(
            request,
            "deposit.html",
            ctx(
                request,
                d=dep,
                notifications=repo.notifications(deposit_id),
                plates=plates,
                plate_linked=dep.plate_verdict is not None,
                hd=hd_view,
                exports=repo.exports_for(deposit_id),
                export_recipients=cfg.exports.recipients,
                plate_stats=repo.plate_feedback_stats(),
                plate_accesses=repo.plate_accesses(deposit_id) if shows_plate else [],
            ),
        )

    def _user(credentials) -> str:
        return credentials.username if credentials and credentials.username else "local"

    def _dossier(deposit_id: int, user: str):
        from depotwatch.services.dossier import DossierRefused, build
        from depotwatch.services.evidence import EvidenceStore

        dep = get_deposit(deposit_id)
        try:
            d = build(dep, repo, EvidenceStore(cfg.evidence_dir), cfg.exports,
                      camera_names.get(dep.camera_id, dep.camera_id), user)  # fmt: skip
        except DossierRefused as exc:
            raise HTTPException(409, str(exc)) from exc
        return dep, d

    @app.get("/deposits/{deposit_id}/constat.{ext}", dependencies=[Depends(auth)])
    def dossier_download(
        request: Request, deposit_id: int, ext: str, credentials: HTTPBasicCredentials | None = Depends(security)
    ):
        """Constat (PDF) ou archive des pièces (ZIP), un seul document pour tous (specs 019-020) ; consigné,
        et compté comme consultation de plaque (le constat peut en contenir une)."""
        if ext not in ("pdf", "zip"):
            raise HTTPException(404, "format inconnu")
        if request.headers.get("sec-fetch-site") == "cross-site":
            # requête déclenchée par un autre site (<img>, lien) : ni calcul, ni fausse trace de consultation
            raise HTTPException(403, "origine refusée")
        user = _user(credentials)
        dep, d = _dossier(deposit_id, user)
        now = datetime.now().astimezone()
        repo.add_export(deposit_id, d.kind, f"download-{ext}", user, None, d.sha256, True, None, now)
        repo.log_plate_access(deposit_id, user, now)
        data, media = (d.pdf, "application/pdf") if ext == "pdf" else (d.zip, "application/zip")
        name = d.filename if ext == "pdf" else d.filename.replace(".pdf", ".zip")
        return Response(data, media_type=media, headers={"Content-Disposition": f'attachment; filename="{name}"'})

    @app.post("/deposits/{deposit_id}/constat/send", dependencies=[Depends(auth)])
    def dossier_send(deposit_id: int, credentials: HTTPBasicCredentials | None = Depends(security)):
        from depotwatch.services.dossier import DossierRefused, send

        user = _user(credentials)
        dep, d = _dossier(deposit_id, user)
        try:
            send(d, dep, cfg.exports, cfg.notifications.email, repo, user)
        except DossierRefused as exc:
            raise HTTPException(409, str(exc)) from exc
        repo.log_plate_access(deposit_id, user, datetime.now().astimezone())  # comme le téléchargement
        return RedirectResponse(f"/deposits/{deposit_id}#dossier", status_code=303)

    @app.post("/deposits/{deposit_id}/plates/feedback", dependencies=[Depends(auth)])
    def plate_feedback_form(
        deposit_id: int,
        verdict: str = Form(...),
        plate_id: int | None = Form(None),
        credentials: HTTPBasicCredentials | None = Depends(security),
    ):
        """Avis de l'agent sur une plaque (bonne / mauvaise) ou « aucune de ces plaques » ; tracé (qui, quand)."""
        if verdict not in ("ok", "wrong", "none") or (verdict != "none" and plate_id is None):
            raise HTTPException(400, "avis invalide")
        dep = get_deposit(deposit_id)
        user = credentials.username if credentials and credentials.username else "local"
        if plate_id == 0:  # avis sur la lecture de la vidéo HD (spec 018)
            if repo.hd_plate(deposit_id) is None or verdict == "none":
                raise HTTPException(404, "pas de lecture HD pour ce dépôt")
            repo.add_plate_feedback(deposit_id, 0, verdict, user, datetime.now().astimezone())
            return RedirectResponse(f"/deposits/{deposit_id}", status_code=303)
        linked = {p["read"].id for p in repo.deposit_plates(deposit_id)}
        if plate_id is not None and plate_id not in linked:
            raise HTTPException(404, "plaque non liée à ce dépôt")
        repo.add_plate_feedback(
            deposit_id, plate_id if verdict != "none" else None, verdict, user, datetime.now().astimezone()
        )
        fb = repo.plate_feedback(deposit_id)
        if verdict == "ok":
            dep.plate_verdict = "confirmé"
        elif verdict == "none" or all(fb.get(i) == "wrong" for i in linked):
            dep.plate_verdict = "rejeté"
        elif dep.plate_verdict in ("identifié", "probable", "confirmé"):
            dep.plate_verdict = "incertain"  # la plaque retenue était fausse : les autres ne sont que des lectures
        repo.update(dep)
        return RedirectResponse(f"/deposits/{deposit_id}", status_code=303)

    @app.post("/deposits/{deposit_id}/status", dependencies=[Depends(auth)])
    def deposit_status_form(deposit_id: int, status: str = Form(...), note: str | None = Form(None)):
        apply_status(get_deposit(deposit_id), status, note)
        return RedirectResponse(f"/deposits/{deposit_id}", status_code=303)

    last_view: dict[tuple[str, int], datetime] = {}

    def log_plate_view(credentials, deposit_id: int) -> None:
        """Trace une consultation de plaque ; au plus une ligne par minute et par utilisateur (rafraîchissement)."""
        user = credentials.username if credentials and credentials.username else "local"
        now = datetime.now().astimezone()
        key = (user, deposit_id)
        if key in last_view and (now - last_view[key]).total_seconds() < 60:
            return
        last_view[key] = now
        repo.log_plate_access(deposit_id, user, now)

    def live_plates_enabled() -> None:
        if not (cfg.plates.enabled and cfg.plates.live_view):
            raise HTTPException(404, "vue des plaques désactivée")

    @app.get("/plates", dependencies=[Depends(auth), Depends(live_plates_enabled)])
    def plates_page(request: Request, credentials: HTTPBasicCredentials | None = Depends(security)):
        log_plate_view(credentials, 0)  # 0 : vue temps réel
        return templates.TemplateResponse(request, "plates.html", ctx(request, interval=cfg.plates.poll_interval_s))

    @app.get("/api/plates/latest", dependencies=[Depends(auth), Depends(live_plates_enabled)])
    def api_plates_latest(limit: int = 30, credentials: HTTPBasicCredentials | None = Depends(security)):
        log_plate_view(credentials, 0)
        out = []
        for r in repo.latest_plates(min(max(1, limit), 200)):
            out.append(
                {
                    "ts": r.ts.isoformat(),
                    "text": r.text,
                    "country": r.country,
                    "direction": r.direction,
                    "confidence": r.confidence,
                    "plate_url": f"/evidence/{r.plate_path}" if r.plate_path else None,
                    "vehicle_url": f"/evidence/{r.vehicle_path}" if r.vehicle_path else None,
                }
            )
        return {"plates": out}

    @app.get("/prospection", dependencies=[Depends(auth)])
    def prospection_page(request: Request, device: str | None = None):
        ranking = repo.prospect_ranking()
        findings = repo.prospect_findings_for(device, limit=200)
        names = {r["device_id"]: r["name"] for r in ranking}
        return templates.TemplateResponse(
            request, "prospection.html", ctx(request, ranking=ranking, findings=findings, names=names, device=device)
        )

    @app.get("/prospection/thumb/{finding_id}", dependencies=[Depends(auth)])
    def prospection_thumb(finding_id: int):
        f = repo.prospect_finding(finding_id)
        if f is None:
            raise HTTPException(status_code=404)
        root = (cfg.data_dir / "prospection").resolve()
        path = (root / f["thumb_path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise HTTPException(status_code=404)
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/prospection", dependencies=[Depends(auth)])
    def api_prospection():
        return {"ranking": repo.prospect_ranking()}

    @app.get("/controle", dependencies=[Depends(auth)])
    def crosscheck_page(request: Request):
        return templates.TemplateResponse(
            request, "crosscheck.html", ctx(request, runs=repo.crosscheck_runs(), estimate=repo.recall_estimate())
        )

    @app.get("/api/crosscheck", dependencies=[Depends(auth)])
    def api_crosscheck():
        return {"runs": repo.crosscheck_runs(), "estimate": repo.recall_estimate()}

    @app.get("/cameras/{camera_id}", dependencies=[Depends(auth)])
    def camera_page(request: Request, camera_id: str):
        cam = cameras.get(camera_id)
        if cam is None:
            raise HTTPException(404, "caméra inconnue")
        zones = [z.model_dump() for z in cfg.camera(camera_id).zones]
        return templates.TemplateResponse(request, "camera.html", ctx(request, cam=cam.status(), zones=zones))

    @app.get("/cameras/{camera_id}/live.jpg", dependencies=[Depends(auth)])
    def camera_live(camera_id: str):
        cam = cameras.get(camera_id)
        data = cam.latest_jpeg if cam else None
        if not data:
            raise HTTPException(404, "aucune image")
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/evidence/{path:path}", dependencies=[Depends(auth)])
    def evidence(path: str, credentials: HTTPBasicCredentials | None = Depends(security)):
        target = (evidence_root / path).resolve()
        if evidence_root not in target.parents or not target.is_file():
            raise HTTPException(404, "fichier introuvable")
        if path.startswith("plates/") or target.name.endswith(PLATE_IMAGES):
            log_plate_view(credentials, -1)  # image de plaque ou de véhicule : consultation tracée
        return FileResponse(target)

    # -- JSON -----------------------------------------------------------------
    @app.get("/api/health", dependencies=[Depends(auth)])
    def health():
        problems = supervisor.problems() if supervisor is not None else []
        body = {
            "status": "problème" if problems else "ok",
            "problems": problems,
            "cameras": [c.status().to_dict() for c in cameras.values()],
        }
        return JSONResponse(body, status_code=503 if problems else 200)

    @app.get("/api/deposits", dependencies=[Depends(auth)])
    def api_deposits(limit: int = 50, status: str | None = None, camera: str | None = None):
        return [d.to_dict() for d in repo.list(limit=min(limit, 500), status=status, camera_id=camera)]

    @app.get("/api/deposits/{deposit_id}", dependencies=[Depends(auth)])
    def api_deposit(deposit_id: int):
        return get_deposit(deposit_id).to_dict()

    @app.post("/api/deposits/{deposit_id}/status", dependencies=[Depends(auth)])
    def api_deposit_status(deposit_id: int, body: StatusUpdate):
        return apply_status(get_deposit(deposit_id), body.status, body.note).to_dict()

    return app
