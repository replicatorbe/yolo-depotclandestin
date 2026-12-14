"""Ligne de commande : `depotwatch run | replay | check-camera`."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

from depotwatch.config import load_config


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s : %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    for noisy in ("ultralytics", "httpx", "multipart"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_run(args: argparse.Namespace) -> int:
    from depotwatch.app import Application, build_detector

    cfg = load_config(args.config)
    Application(cfg, detector=build_detector(cfg, not args.no_detector)).serve()
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    """Rejoue un fichier vidéo dans le pipeline d'une caméra (réglage, essais)."""
    from depotwatch.app import Application, build_detector
    from depotwatch.services.video_source import FileSource

    cfg = load_config(args.config)
    cam_cfg = cfg.camera(args.camera)
    start = datetime.fromisoformat(args.start).astimezone() if args.start else None
    source = FileSource(args.video, start=start, speed=args.speed)
    app = Application(cfg, detector=build_detector(cfg, not args.no_detector), sources={cam_cfg.id: source})
    ctrl = app.cameras[cam_cfg.id]
    t0 = time.monotonic()
    ctrl.run()  # au premier plan, jusqu'à la fin du fichier
    print(f"Rejeu terminé en {time.monotonic() - t0:.0f} s — {source.frames_read} images analysées")
    for kind, dep_id in ctrl.events:
        dep = app.repo.get(dep_id)
        if dep:
            print(f"  {kind:9s} #{dep_id}  apparu {dep.appeared_at:%H:%M:%S}  objet={dep.label or '?'}")
    if not ctrl.events:
        print("  aucun dépôt détecté")
    app.repo.close()
    return 0


def cmd_check_camera(args: argparse.Namespace) -> int:
    from depotwatch.services.video_source import redact_url

    cfg = load_config(args.config)
    cam = cfg.camera(args.camera)
    print(f"Connexion à {redact_url(cam.url)} …")
    cap = cv2.VideoCapture(cam.url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        print("ÉCHEC : flux inaccessible")
        return 1
    n, t0, img = 0, time.monotonic(), None
    while time.monotonic() - t0 < args.seconds:
        ok, frame = cap.read()
        if not ok:
            break
        n, img = n + 1, frame
    cap.release()
    if img is None:
        print("ÉCHEC : aucune image reçue")
        return 1
    h, w = img.shape[:2]
    out = Path(cfg.data_dir) / f"check-{cam.id}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    print(f"OK : {w}x{h}, {n / (time.monotonic() - t0):.1f} images/s, image enregistrée : {out}")
    return 0


def _review_config(args: argparse.Namespace):
    """Configuration pour travailler sur une base de revue (sans caméra en direct)."""
    from depotwatch.config import AppConfig

    try:
        cfg = load_config(args.config)
    except FileNotFoundError:
        cfg = AppConfig(cameras=[{"id": "revue", "name": "Revue", "url": "file://none", "zones": []}])
    if getattr(args, "data_dir", None):
        cfg.data_dir = Path(args.data_dir).resolve()
    return cfg


def cmd_review(args: argparse.Namespace) -> int:
    import uvicorn

    from depotwatch.controllers.web_controller import create_app
    from depotwatch.models.repository import DepositRepository

    cfg = _review_config(args)
    repo = DepositRepository(cfg.db_path)
    app = create_app(cfg, repo, {})
    print(f"revue de {cfg.data_dir} : http://{cfg.web.host}:{args.port or cfg.web.port}/?status=to_review")
    uvicorn.run(app, host=cfg.web.host, port=args.port or cfg.web.port, log_level="warning")
    return 0


def cmd_mivia_propose(args: argparse.Namespace) -> int:
    from depotwatch.config import DetectorConfig
    from depotwatch.datasets.mivia import load_index
    from depotwatch.datasets.proposals import frame_at, import_proposals, propose_boxes
    from depotwatch.models.domain import DetectionKind
    from depotwatch.models.repository import DepositRepository
    from depotwatch.services.detector import YoloDetector
    from depotwatch.services.evidence import EvidenceStore

    cfg = _review_config(args)
    try:
        d = load_config(args.config).detector
    except FileNotFoundError:
        d = DetectorConfig()
    detector = YoloDetector(d.model, d.device, d.confidence, d.imgsz, None)
    repo, store = DepositRepository(cfg.db_path), EvidenceStore(cfg.evidence_dir)
    kinds = set(args.kinds.split(","))
    videos = [v for v in load_index(Path(args.root)) if v.positive and v.kind in kinds][: args.limit or None]
    done = {d.note.split(" · ")[0] for d in repo.list(limit=100000) if d.note}
    total = 0
    for i, v in enumerate(videos, 1):
        tag = f"Mivia {v.video_id}"
        if tag in done:
            continue
        before = frame_at(v.path, max(0.0, (v.onset_s or 0) - 1))
        after = frame_at(v.path, None)
        if before is None or after is None:
            print(f"[{i}/{len(videos)}] {v.video_id} : illisible")
            continue
        actors = [
            det.bbox
            for img in (before, after)
            for det in detector.detect(img)
            if det.kind in (DetectionKind.PERSON, DetectionKind.VEHICLE)
        ]
        boxes = propose_boxes(before, after, actors)
        when = datetime(2026, 1, 1).astimezone()
        import_proposals(repo, store, "mivia", before, after, boxes, when, f"{tag} · {v.kind} · {v.period}")
        total += len(boxes)
        print(f"[{i}/{len(videos)}] {v.video_id} : {len(boxes)} proposition(s)", flush=True)
    repo.close()
    print(f"{total} proposition(s) à valider : depotwatch review --data-dir {cfg.data_dir}")
    return 0


def cmd_export_dataset(args: argparse.Namespace) -> int:
    from depotwatch.dataset_export import export_deposits
    from depotwatch.models.repository import DepositRepository

    cfg = _review_config(args)
    repo = DepositRepository(cfg.db_path)
    res = export_deposits(
        repo,
        cfg.evidence_dir,
        Path(args.out),
        default_class=args.default_class,
        merge_with=Path(args.merge_with) if args.merge_with else None,
    )
    repo.close()
    print(
        f"{res.positives} vrai(s) dépôt(s), {res.negatives} fausse(s) alerte(s) exportés dans {args.out}"
        f" ({res.skipped} sans image)"
    )
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    import json

    from depotwatch.config import DetectorConfig
    from depotwatch.evaluation import run_manifest
    from depotwatch.services.detector import NullDetector, YoloDetector

    try:
        d = load_config(args.config).detector
    except FileNotFoundError:
        d = DetectorConfig()
    if args.no_detector:
        detector, d = NullDetector(), DetectorConfig()
    else:
        detector = YoloDetector(d.model, d.device, d.confidence, d.imgsz, d.object_model)

    def progress(i, n, res):
        m = res.metrics
        print(f"[{i}/{n}] {res.item.video.name} : trouvés {m.tp}, manqués {m.fn}, fausses alertes {m.fp}", flush=True)

    report = run_manifest(Path(args.manifest), detector, progress=None if args.quiet else progress, detector_cfg=d)
    print(report.text())
    if args.json:
        Path(args.json).write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        print(f"rapport JSON : {args.json}")
    return 0


def cmd_mivia_manifest(args: argparse.Namespace) -> int:
    from depotwatch.datasets.mivia import load_index, to_manifest

    videos = load_index(Path(args.root))
    if args.only:
        videos = [v for v in videos if v.kind in args.only.split(",")]
    check = None
    if args.check_actors:
        from depotwatch.datasets.proposals import frame_at
        from depotwatch.models.domain import DetectionKind
        from depotwatch.services.detector import YoloDetector

        det = YoloDetector("yolo26n.pt")

        def check(path: Path) -> bool:
            img = frame_at(path, None)
            kinds = {d.kind for d in det.detect(img)} if img is not None else set()
            return bool(kinds & {DetectionKind.PERSON, DetectionKind.VEHICLE})

    out = to_manifest(videos, Path(args.out), freeze_s=args.freeze, limit=args.limit, actor_check=check)
    pos = sum(v.positive for v in videos[: args.limit or None])
    print(f"{min(len(videos), args.limit or len(videos))} vidéo(s) ({pos} avec dépôt) → {out}")
    return 0


def _zone_arg(args):
    if args.zone:
        v = [float(x) for x in args.zone.split(",")]
        return list(zip(v[::2], v[1::2], strict=True))
    cam = load_config(args.config).camera(args.camera)
    return next(z.points for z in cam.zones if z.kind == "watch")


def cmd_build_regions(args: argparse.Namespace) -> int:
    from depotwatch.datasets.compose import ComposeConfig, load_cutouts
    from depotwatch.datasets.regions import build_region_dataset, split_backgrounds, split_cutouts
    from depotwatch.models.domain import DepositStatus
    from depotwatch.models.repository import DepositRepository

    paths = sorted(str(p) for p in Path(args.backgrounds).iterdir() if p.suffix.lower() in (".jpg", ".png"))
    bg_train, bg_test = split_backgrounds(paths, args.test_days.split(","))
    backs = {"train": [cv2.imread(p) for p in bg_train], "test": [cv2.imread(p) for p in bg_test]}
    cut_train, cut_test = split_cutouts(load_cutouts(Path(args.cutouts)), args.test_share)
    cfg = ComposeConfig(zone=_zone_arg(args), near_px=args.near, far_px=args.far)
    oi = []
    if args.openimages:
        root = Path(args.openimages)
        oi = [
            (root / "images" / "train", root / "labels" / "train", "train"),
            (root / "images" / "val", root / "labels" / "val", "test"),
        ]
    real = []
    for data_dir in args.real or []:
        repo = DepositRepository(Path(data_dir) / "depotwatch.sqlite3")
        for status, label in ((DepositStatus.TRUE_POSITIVE, "depot"), (DepositStatus.FALSE_POSITIVE, "fond")):
            for dep in repo.list(limit=100000, status=status.value):
                img = cv2.imread(str(Path(data_dir) / "evidence" / dep.after_path)) if dep.after_path else None
                if img is not None:
                    real.append((img, dep.bbox, label, "mivia" if dep.camera_id == "mivia" else "reel"))
        repo.close()
    if args.pair:
        from depotwatch.datasets.regions import build_pair_dataset

        pairs = []
        for data_dir in args.real or []:
            repo = DepositRepository(Path(data_dir) / "depotwatch.sqlite3")
            for status, label in ((DepositStatus.TRUE_POSITIVE, "depot"), (DepositStatus.FALSE_POSITIVE, "fond")):
                for dep in repo.list(limit=100000, status=status.value):
                    ev = Path(data_dir) / "evidence"
                    a_img = cv2.imread(str(ev / dep.after_path)) if dep.after_path else None
                    b_img = cv2.imread(str(ev / dep.before_path)) if dep.before_path else None
                    if a_img is not None and b_img is not None:
                        pairs.append((b_img, a_img, dep.bbox, label, "mivia" if dep.camera_id == "mivia" else "reel"))
            repo.close()
        stats = build_pair_dataset(
            Path(args.out),
            backs,
            {"train": cut_train, "test": cut_test},
            cfg,
            args.n_train,
            args.n_test,
            pairs,
            seed=args.seed,
        )
        real = pairs
    else:
        stats = build_region_dataset(
            Path(args.out),
            backs,
            {"train": cut_train, "test": cut_test},
            cfg,
            args.n_train,
            args.n_test,
            oi,
            real,
            seed=args.seed,
        )
    print(
        f"fonds : {len(bg_train)} entraînement / {len(bg_test)} test ; objets : "
        f"{sum(map(len, cut_train.values()))} / {sum(map(len, cut_test.values()))} ; réels : {len(real)}"
    )
    for split, v in sorted(stats.items()):
        print(f"  {split:5s} " + ", ".join(f"{k} {n}" for k, n in sorted(v.items())))
    return 0


def cmd_benchmark_model(args: argparse.Namespace) -> int:
    import json

    from depotwatch.model_benchmark import DetectorScorer, JudgeScorer, benchmark, report_text

    scorers = [DetectorScorer(p) for p in args.det or []] + [JudgeScorer(p) for p in args.judge or []]
    scorers += [JudgeScorer(p, tta=True) for p in args.judge_tta or []]
    if getattr(args, "openvocab", None):
        from depotwatch.services.open_vocab import OpenVocabScorer

        scorers += [OpenVocabScorer(p) for p in args.openvocab]
    if not scorers:
        print("indiquer au moins un modèle (--det ou --judge)")
        return 2
    scores = benchmark(Path(args.index), scorers, args.split)
    print(report_text(scores))
    if args.json:
        Path(args.json).write_text(json.dumps([s.to_dict() for s in scores], indent=2, ensure_ascii=False))
    return 0


def cmd_timelapse_propose(args: argparse.Namespace) -> int:
    from depotwatch.config import DetectorConfig
    from depotwatch.datasets.proposals import import_proposals
    from depotwatch.datasets.timelapse import TimelapseMiner, load_frames
    from depotwatch.models.repository import DepositRepository
    from depotwatch.services.detector import NullDetector, YoloDetector
    from depotwatch.services.evidence import EvidenceStore

    cfg = _review_config(args)
    zone = _zone_arg(args)
    try:
        d = load_config(args.config).detector
    except FileNotFoundError:
        d = DetectorConfig()
    detector = NullDetector() if args.no_detector else YoloDetector(d.model, d.device, d.confidence, d.imgsz, None)
    repo, store = DepositRepository(cfg.db_path), EvidenceStore(cfg.evidence_dir)
    judge = None
    if args.judge:
        from depotwatch.model_benchmark import JudgeScorer

        judge = JudgeScorer(args.judge)
    miner = TimelapseMiner(zone, detector, persist=args.persist, judge=judge, judge_min=args.judge_min)
    frames = load_frames(Path(args.folder))
    total = 0
    for i, (ts, path) in enumerate(frames, 1):
        img = cv2.imread(str(path))
        if img is None:
            continue
        for prop in miner.feed(ts, img):
            import_proposals(
                repo,
                store,
                args.source,
                prop.before,
                prop.after,
                [prop.bbox],
                prop.ts,
                f"time-lapse {prop.ts:%d/%m %H:%M}",
            )
            total += 1
        if i % 500 == 0:
            print(f"{i}/{len(frames)} images, {total} proposition(s)", flush=True)
    repo.close()
    print(f"{total} proposition(s) à valider : depotwatch review --data-dir {cfg.data_dir}")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    from depotwatch.model_benchmark import JudgeScorer, calibrate, load_index

    rows = [r for r in load_index(Path(args.index), "test")]
    if args.sources:
        rows = [r for r in rows if r["source"] in args.sources.split(",")]
    scorer = JudgeScorer(args.judge, tta=args.tta)
    items = [(r, cv2.imread(r["path"])) for r in rows]
    items = [(r, c) for r, c in items if c is not None]
    labels = [1 if r["label"] == "depot" else 0 for r, _ in items]
    scores = [scorer.score(c) for _, c in items]
    c = calibrate(labels, scores, args.precision, args.max_miss)
    print(f"judge_accept: {c['accept']:.3f}   (précision {c['precision']:.1%}, rappel {c['recall']:.1%})")
    print(
        f"judge_reject: {c['reject']:.3f}   (dépôts sous ce seuil : {c['missed_below_reject']:.1%}, "
        f"non-dépôts écartés : {c['negatives_rejected']:.1%})"
    )
    real = [(r, s) for (r, _), s in zip(items, scores, strict=True) if r["source"] == "reel"]
    for r, s in real:
        verdict = "confirmé" if s >= c["accept"] else ("écarté" if s < c["reject"] else "à vérifier")
        ok = (r["label"] == "depot") == (verdict != "écarté") and not (r["label"] == "fond" and verdict == "confirmé")
        print(f"  réel {r['label']:5s} {s:.3f} → {verdict}{'' if ok else '   ⚠'}  {Path(r['path']).name}")
    if len(real) < 10:
        print(f"attention : seulement {len(real)} cas réels ; le calibrage repose surtout sur le test composé")
    return 0


def cmd_mine_negatives(args: argparse.Namespace) -> int:
    from depotwatch.datasets.regions import mine_hard_negatives
    from depotwatch.model_benchmark import JudgeScorer

    files = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in (".jpg", ".png"))
    if args.match:
        files = [p for p in files if any(m in p.name for m in args.match.split(","))]
    files = files[:: max(1, args.every)]
    images = [img for img in (cv2.imread(str(p)) for p in files) if img is not None]
    n = mine_hard_negatives(
        images,
        JudgeScorer(args.judge),
        _zone_arg(args),
        Path(args.regions),
        Path(args.regions) / "index.csv",
        per_image=args.per_image,
        threshold=args.threshold,
    )
    print(f"{len(images)} images sans dépôt analysées : {n} piège(s) ajouté(s) à {args.regions}")
    return 0


def cmd_prelabel(args: argparse.Namespace) -> int:
    from depotwatch.models.repository import DepositRepository
    from depotwatch.services.open_vocab import OpenVocab, prelabel

    cfg = _review_config(args)
    repo = DepositRepository(cfg.db_path)
    n = prelabel(repo, cfg.evidence_dir, OpenVocab(args.model))
    repo.close()
    print(
        f"{n} proposition(s) pré-étiquetée(s) ; revue triée : depotwatch review --data-dir {cfg.data_dir} "
        f"puis /?status=to_review&sort=confiance"
    )
    return 0


def cmd_check_plates(args: argparse.Namespace) -> int:
    """Teste l'accès à la caméra de plaques (lecture seule) sans afficher aucune plaque."""
    from datetime import timedelta

    from depotwatch.services.plates import CammraClient
    from depotwatch.services.snapshot import redact

    cfg = load_config(args.config)
    url = args.url or cfg.plates.url
    if not url:
        print("plates.url non défini (configuration ou --url)")
        return 2
    client = CammraClient(url, cfg.plates.timeout_s)
    now = datetime.now().astimezone()
    reads = client.fetch(now - timedelta(hours=args.hours), now)
    with_img = sum(1 for r in reads if client.image(r.plate_image)) if reads[:1] else 0
    print(
        f"{redact(url)} : {len(reads)} lecture(s) sur {args.hours} h ; image de plaque lisible : "
        f"{'oui' if with_img else 'non'} ; collecte {'ACTIVÉE' if cfg.plates.enabled else 'désactivée'}"
    )
    return 0


def cmd_calibrate_plates(args: argparse.Namespace) -> int:
    """Calage par côté de sortie (spec 017) : sens, délai, fenêtre, couverture ; enregistré avec --save."""
    from datetime import timedelta

    from depotwatch.models.repository import DepositRepository
    from depotwatch.services.plate_calibration import calibrate_sides

    cfg = load_config(args.config)
    repo = DepositRepository(cfg.db_path)
    now = datetime.now().astimezone()
    since = now - timedelta(days=args.days)
    camera = args.camera or cfg.cameras[0].id
    cals = calibrate_sides(repo.departures_detail(since, now, camera), repo.plates_between(since, now))
    if not cals:
        print("aucune lecture de plaque sur la période")
        repo.close()
        return 1
    print(f"{'côté':8} {'calé':5} {'sens':>4} {'délai':>7} {'fenêtre':>8} {'lus':>5} {'bruit':>6} {'départs':>8}")
    for c in cals.values():
        print(
            f"{c.side:8} {'oui' if c.ok else 'non':5} {c.direction if c.direction is not None else '—':>4} "
            f"{c.offset_s:+6.1f}s {f'±{c.half_window_s:.1f} s':>8} {round(c.coverage * 100):>4}% "
            f"{round(c.noise * 100):>5}% {c.departures:>8}" + (f"  ({c.reason})" if c.reason else "")
        )
    if args.save:
        repo.save_plate_calibration(camera, cals, now)
        print("calage enregistré (recalculé aussi toutes les 6 h par le service)")
    repo.close()
    return 0


def cmd_plate_scenarios(args: argparse.Namespace) -> int:
    from depotwatch.scenarios import report_text, run_scenarios

    rep = run_scenarios(Path(args.file))
    print(report_text(rep))
    return 1 if rep["wrong"] else 0


def cmd_identify_vehicle(args: argparse.Namespace) -> int:
    """Véhicule de l'auteur désigné par l'agent : recalcul du verdict de plaque d'un dépôt enregistré."""
    from depotwatch.models.repository import DepositRepository
    from depotwatch.services.evidence import EvidenceStore
    from depotwatch.services.reidentify import candidate_vehicles, reidentify
    from depotwatch.services.vehicle_match import verdict_summary

    cfg = load_config(args.config)
    repo = DepositRepository(cfg.db_path)
    dep = repo.get(args.deposit)
    if dep is None:
        print(f"dépôt {args.deposit} introuvable")
        return 1
    cands = candidate_vehicles(repo, dep)
    if args.vehicle is None:
        if not args.all:  # la voiture de l'auteur s'arrête ; le trafic de passage traverse en quelques secondes
            cands = [c for c in cands if c["arrival"] and (c["departure"] - c["arrival"]).total_seconds() >= 20]
        print(
            f"dépôt #{dep.id}, apparu {dep.appeared_at.astimezone():%d/%m %H:%M:%S} — véhicules arrêtés autour"
            + (" (tous)" if args.all else " (--all : aussi le trafic de passage)")
            + " :"
        )
        for c in cands:
            arr = f"{c['arrival'].astimezone():%H:%M:%S}" if c["arrival"] else "?"
            print(
                f"  {c['id']:>6}  arrivé {arr}  reparti {c['departure'].astimezone():%H:%M:%S}  "
                f"côté {c['side'] or '?':7} {c['label'] or ''}"
            )
        print("puis : depotwatch identify-vehicle", dep.id, "--vehicle <id> [--arrival HH:MM:SS]")
        return 0
    arrival = None
    if args.arrival:
        h, mi, se = (int(x) for x in args.arrival.split(":"))
        arrival = dep.appeared_at.astimezone().replace(hour=h, minute=mi, second=se, microsecond=0)
    v = reidentify(repo, EvidenceStore(cfg.evidence_dir), cfg.plates, dep, args.vehicle, arrival)
    print(verdict_summary(v))  # la plaque se consulte sur la fiche (consultation tracée)
    repo.close()
    return 0


def cmd_export_dossier(args: argparse.Namespace) -> int:
    """Constat d'un dépôt (specs 019-020) : PDF + archive des pièces, envoi éventuel à tous les destinataires."""
    import getpass

    from depotwatch.models.repository import DepositRepository
    from depotwatch.services.dossier import DossierRefused, build, send
    from depotwatch.services.evidence import EvidenceStore

    cfg = load_config(args.config)
    repo = DepositRepository(cfg.db_path)
    dep = repo.get(args.deposit)
    if dep is None:
        print(f"dépôt {args.deposit} introuvable")
        return 1
    user = f"cli:{getpass.getuser()}"
    names = {c.id: c.name for c in cfg.cameras}
    try:
        d = build(dep, repo, EvidenceStore(cfg.evidence_dir), cfg.exports,
                  names.get(dep.camera_id, dep.camera_id), user)  # fmt: skip
        from depotwatch.services.migration import write_private

        out = Path(args.out or d.filename)
        write_private(out, d.pdf)  # données personnelles : lisibles par ce seul compte
        write_private(out.with_suffix(".zip"), d.zip)
        now = datetime.now().astimezone()
        repo.add_export(dep.id, d.kind, "download-pdf", user, None, d.sha256, True, None, now)
        repo.log_plate_access(dep.id, user, now)
        print(f"{out} et {out.with_suffix('.zip')} écrits (SHA-256 du constat {d.sha256})")
        if args.send:
            ok = send(d, dep, cfg.exports, cfg.notifications.email, repo, user)
            print("envoyé" if ok else "envoi échoué (consigné)")
    except DossierRefused as exc:
        print(f"refusé : {exc}")
        return 1
    finally:
        repo.close()
    return 0


def cmd_hd_plate(args: argparse.Namespace) -> int:
    """Lecture HD de la plaque d'un dépôt enregistré (spec 018). La plaque se consulte sur la fiche."""
    from depotwatch.app import Application
    from depotwatch.services.hd_reading import hd_summary

    cfg = load_config(args.config)
    app = Application(cfg, sources={c.id: object() for c in cfg.cameras})
    dep = app.repo.get(args.deposit)
    if dep is None:
        print(f"dépôt {args.deposit} introuvable")
        return 1
    row = app.hd_plate_for(dep)
    if row is None:
        print("pas d'enregistrement configuré pour cette caméra (crosscheck.milestone.devices)")
        return 1
    print(f"dépôt #{dep.id} : {row['frames']} image(s) examinée(s) — {hd_summary(row)}")
    app.repo.close()
    return 0


def cmd_crosscheck(args: argparse.Namespace) -> int:
    from datetime import date as _date

    from depotwatch.app import Application
    from depotwatch.crosscheck.runner import run_crosscheck
    from depotwatch.crosscheck.sources import build_source

    cfg = load_config(args.config)
    day = _date.fromisoformat(args.date)
    app = Application(cfg, sources={c.id: object() for c in cfg.cameras})
    cams = [c for c in cfg.cameras if not args.camera or c.id == args.camera]
    for cam in cams:
        if args.force:
            app.repo.delete_crosscheck(day.isoformat(), cam.id)
        source = build_source(cfg.crosscheck, cam.id)
        if source is None:
            print(f"{cam.id} : source du contrôle croisé non configurée (crosscheck.source / milestone.devices)")
            continue
        r = run_crosscheck(day, cam, source, app.repo, app.store, app.detector, app._judge_scorer(), cfg.crosscheck)
        if r.skipped:
            print(f"{cam.id} {day} : déjà contrôlé (--force pour refaire)")
        else:
            print(
                f"{cam.id} {day} : {r.frames} images, {r.proposals} proposition(s), {r.matched} retrouvée(s), "
                f"{r.missed} manquée(s) possible(s)" + (f", erreur : {r.error}" if r.error else "")
            )
    app.repo.close()
    return 0


def cmd_milestone_cameras(args: argparse.Namespace) -> int:
    from depotwatch.sites.catalog import camera_yaml, load_catalog

    cfg = load_config(args.config)
    cams = load_catalog(cfg.crosscheck.milestone)
    if args.yaml:
        hits = [c for c in cams if args.yaml in (c.device_id, c.name) or args.yaml.lower() in c.name.lower()]
        if len(hits) != 1:
            print(f"{len(hits)} caméra(s) correspondent à « {args.yaml} » : préciser (nom exact ou périphérique)")
            for c in hits:
                print(f"  {c.name}  ({c.device_id})")
            return 1
        print(camera_yaml(hits[0], args.id))
        return 0
    for c in cams:
        if not args.all and (not c.enabled):
            continue
        flags = ("plaques " if c.lpr else "") + ("" if c.enabled else "désactivée")
        print(f"{c.name:45.45} {c.host:22.22} {c.model[:32]:32} {c.device_id}  {flags}")
    print(f"{len(cams)} caméra(s) au catalogue")
    return 0


def cmd_prospect(args: argparse.Namespace) -> int:
    import re
    from concurrent.futures import ThreadPoolExecutor
    from datetime import date as _date
    from datetime import timedelta as _td

    from depotwatch.app import Application
    from depotwatch.crosscheck.sources import LocalFS, MilestoneFrames, SmbFS
    from depotwatch.sites.catalog import load_catalog
    from depotwatch.sites.prospect import prospect_camera

    cfg = load_config(args.config)
    m = cfg.crosscheck.milestone
    if not m.root:
        print("crosscheck.milestone.root non renseigné (stockage des enregistrements)")
        return 1
    cams = [c for c in load_catalog(m) if c.enabled and (args.include_lpr or not c.lpr)]
    if args.match:
        rx = re.compile(args.match, re.IGNORECASE)
        cams = [c for c in cams if rx.search(c.name) or rx.search(c.hardware)]
    today = _date.today()
    days = [today - _td(days=k) for k in range(args.days, 0, -1)]
    fs = SmbFS(m.root.lstrip("\\").split("\\")[0], m.username, m.password) if m.root.startswith("\\\\") else LocalFS()
    app = Application(cfg, sources={c.id: object() for c in cfg.cameras})
    judge = app._judge_scorer()
    out_dir = cfg.data_dir / "prospection"
    h1, h2 = (int(x) for x in args.hours.split("-"))
    hours = (h1, h2)
    print(f"prospection de {len(cams)} caméra(s) sur {len(days)} jour(s), une image toutes les {args.step:.0f} s")

    def run(cam):
        src = MilestoneFrames(
            m.root, cam.device_id, None, args.step, fs, max_width=max(1280, args.width)
        )  # piste vidéo détectée par tranche
        r = prospect_camera(
            cam, days, src, app.detector, judge, app.repo, out_dir, args.step, args.judge_min, hours, args.width
        )
        print(
            f"  {cam.name} : {r.frames} images, {r.proposals} objet(s)"
            + (f", {r.skipped_days} jour(s) déjà faits" if r.skipped_days else "")
            + (f", {r.errors} erreur(s)" if r.errors else ""),
            flush=True,
        )
        return r.errors

    todo = cams
    for attempt in range(max(1, args.passes)):
        if attempt:  # coupure réseau (VPN…) : on attend puis on reprend les seuls jours en erreur
            print(f"{len(todo)} caméra(s) avec des jours en erreur : nouvelle passe dans {args.retry_wait:.0f} s")
            time.sleep(args.retry_wait)
        with ThreadPoolExecutor(max(1, min(args.workers, 3))) as ex:  # le serveur SMB refuse au-delà de 3 lectures
            errors = list(ex.map(run, todo))
        todo = [c for c, e in zip(todo, errors, strict=True) if e]
        if not todo:
            break
    for r in app.repo.prospect_ranking()[:15]:
        print(
            f"{r['name']:45.45} {r['per_day'] if r['per_day'] is not None else '—':>6} objet(s)/jour "
            f"({r['proposals']} sur {r['good_days']} jour(s))"
        )
    app.repo.close()
    return 0


def _config_path(args: argparse.Namespace) -> Path:
    return Path(args.config or os.environ.get("DEPOTWATCH_CONFIG", "config/config.yaml"))


def cmd_doctor(args: argparse.Namespace) -> int:
    """Diagnostic de l'installation (spec 021) : à lancer avec le compte du service sur le serveur."""
    from depotwatch.services.doctor import ECHEC, OK, Check, Probes, format_checks, run_checks

    try:
        cfg = load_config(args.config)
    except Exception as e:  # noqa: BLE001 - YAML, variable manquante, validation : message seul, jamais le contenu
        print(f"[  ÉCHEC  ] configuration  {type(e).__name__} : {str(e).splitlines()[0][:200]}")
        return 1
    extra = [Check("configuration", OK, str(_config_path(args)))]
    if args.deep:
        extra += _deep_checks(cfg)
    checks = run_checks(cfg, Probes(extra=extra))
    print(format_checks(checks))
    return 1 if any(c.status == ECHEC for c in checks) else 0


def _deep_checks(cfg) -> list:
    """Vérifications avec authentification : une image de chaque caméra, liste du stockage Milestone."""
    from depotwatch.services.doctor import ECHEC, OK, Check

    out = []
    for cam in cfg.cameras:
        cap = cv2.VideoCapture(cam.url, cv2.CAP_FFMPEG)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        cap.release()
        out.append(
            Check(
                f"flux {cam.id}",
                OK if ok else ECHEC,
                f"{frame.shape[1]}x{frame.shape[0]}" if ok else "aucune image (identifiants, chemin du flux ?)",
            )
        )
    m = cfg.crosscheck.milestone
    if m.root and m.root.startswith("\\\\") and (cfg.crosscheck.enabled or cfg.hd_plate.enabled):
        try:
            from depotwatch.crosscheck.sources import SmbFS

            fs = SmbFS(m.root.lstrip("\\").split("\\")[0], m.username, m.password)
            n = len(fs.listdir(m.root))
            out.append(Check("stockage Milestone", OK, f"lecture possible ({n} entrée(s))"))
        except Exception as e:  # noqa: BLE001
            out.append(Check("stockage Milestone", ECHEC, f"{type(e).__name__} (identifiants, droits, partage ?)"))
    return out


def cmd_migrate_export(args: argparse.Namespace) -> int:
    """Paquet de migration vers le serveur (spec 021) : base, preuves, modèles, configuration convertie."""
    from depotwatch.services.migration import build_bundle

    cfg = load_config(args.config)
    info = build_bundle(
        cfg, _config_path(args), Path(args.out), server_data_dir=args.data_dir, server_models_dir=args.models_dir,
        with_secrets=args.with_secrets, with_prospection=args.with_prospection,
    )  # fmt: skip
    for w in info.warnings:
        print(f"attention : {w}")
    from depotwatch.services.migration import bundle_sha256

    size = info.path.stat().st_size / 1e6
    print(f"paquet : {info.path} ({size:.0f} Mo, {info.files} fichiers, accès réservé à ce compte)")
    print(f"empreinte SHA-256 du paquet (à noter, vérifiée à l'import par --sha256) : {bundle_sha256(info.path)}")
    print("contenu : " + ", ".join(f"{k} {v}" for k, v in info.counts.items() if v))
    if args.with_secrets:
        print("ce paquet contient les secrets (.env) : le transférer par un moyen sûr, puis le supprimer")
    else:
        print("secrets non inclus : copier config/.env séparément vers /etc/depotwatch/.env")
    return 0


def cmd_migrate_import(args: argparse.Namespace) -> int:
    from depotwatch.services.migration import BundleError, import_bundle

    try:
        res = import_bundle(
            Path(args.bundle), data_dir=Path(args.data_dir), models_dir=Path(args.models_dir),
            conf_dir=Path(args.conf_dir), cache_dir=Path(args.cache_dir), force=args.force,
            expected_sha256=args.sha256,
        )  # fmt: skip
    except BundleError as e:
        print(f"REFUSÉ : {e}")
        return 1
    for w in res["warnings"]:
        print(f"attention : {w}")
    print(f"importé : {res['files']} fichiers ; " + ", ".join(f"{k} {v}" for k, v in res["counts"].items() if v))
    return 0


def cmd_backup(args: argparse.Namespace) -> int:
    from depotwatch.services.migration import backup

    cfg = load_config(args.config)
    out = backup(cfg, Path(args.out) if args.out else cfg.data_dir / "backups", keep=args.keep)
    print(f"sauvegarde : {out} ({out.stat().st_size / 1e6:.1f} Mo)")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="depotwatch", description="Détection de dépôts clandestins")
    p.add_argument("-c", "--config", help="fichier YAML (défaut : config/config.yaml ou $DEPOTWATCH_CONFIG)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="analyse en continu + interface web")
    r.add_argument("--no-detector", action="store_true", help="sans YOLO (différence de scène seule)")
    r.set_defaults(func=cmd_run)

    rp = sub.add_parser("replay", help="rejouer une vidéo dans le pipeline d'une caméra")
    rp.add_argument("camera")
    rp.add_argument("video")
    rp.add_argument("--speed", type=float, default=0.0, help="0 = au plus vite, 1 = temps réel")
    rp.add_argument("--start", help="horodatage ISO de début de la vidéo")
    rp.add_argument("--no-detector", action="store_true")
    rp.set_defaults(func=cmd_replay)

    c = sub.add_parser("check-camera", help="tester l'accès au flux d'une caméra")
    c.add_argument("camera")
    c.add_argument("--seconds", type=float, default=5)
    c.set_defaults(func=cmd_check_camera)

    e = sub.add_parser("export-dataset", help="verser les dépôts qualifiés dans la banque d'images (YOLO)")
    e.add_argument("--out", default="datasets/local")
    e.add_argument("--default-class", default="garbage_bag", help="classe d'un vrai dépôt sans étiquette")
    e.add_argument("--merge-with", help="data.yaml de la banque publique : écrit datasets/combined.yaml")
    e.add_argument("--data-dir", help="base de revue à exporter (défaut : data_dir de la configuration)")
    e.set_defaults(func=cmd_export_dataset)

    rv = sub.add_parser("review", help="qualifier les dépôts d'une base (propositions) sans caméra")
    rv.add_argument("--data-dir", default="data-review")
    rv.add_argument("--port", type=int, default=None)
    rv.set_defaults(func=cmd_review)

    mp = sub.add_parser("mivia-propose", help="proposer les objets déposés des vidéos Mivia (à valider)")
    mp.add_argument("root", help="dossier contenant labels/ et videos/")
    mp.add_argument("--data-dir", default="data-review")
    mp.add_argument("--kinds", default="static", help="static,dynamic")
    mp.add_argument("--limit", type=int, default=None)
    mp.set_defaults(func=cmd_mivia_propose)

    tp = sub.add_parser("timelapse-propose", help="dépôts persistants dans un time-lapse (images horodatées)")
    tp.add_argument("folder", help="images AAAA-MM-JJ_HH-MM-SS.jpg")
    tp.add_argument("--data-dir", default="data-review")
    tp.add_argument("--zone")
    tp.add_argument("--camera")
    tp.add_argument("--persist", type=int, default=3, help="images consécutives exigées")
    tp.add_argument("--source", default="timelapse")
    tp.add_argument("--judge", help="juge pour écarter les régions très improbables")
    tp.add_argument("--judge-min", type=float, default=0.05)
    tp.add_argument("--no-detector", action="store_true")
    tp.set_defaults(func=cmd_timelapse_propose)

    ev = sub.add_parser("evaluate", help="mesurer la fiabilité sur des vidéos de référence annotées")
    ev.add_argument("manifest", help="manifeste YAML (voir README)")
    ev.add_argument("--json", help="écrire le rapport JSON dans ce fichier")
    ev.add_argument("--no-detector", action="store_true")
    ev.add_argument("-q", "--quiet", action="store_true")
    ev.set_defaults(func=cmd_evaluate)

    mm = sub.add_parser("mivia-manifest", help="manifeste d'évaluation à partir du jeu Mivia-IWDD-500")
    mm.add_argument("root", help="dossier contenant labels/ et videos/")
    mm.add_argument("--out", default="datasets/mivia/manifest.yaml")
    mm.add_argument("--freeze", type=float, default=60, help="prolongation de la dernière image (s)")
    mm.add_argument("--limit", type=int, default=None)
    mm.add_argument("--only", help="types retenus, ex. static,normal")
    mm.add_argument("--check-actors", action="store_true", help="classer les clips finissant avec une personne")
    mm.set_defaults(func=cmd_mivia_manifest)

    br = sub.add_parser("build-regions", help="jeu de régions « dépôt / pas dépôt » (juge)")
    br.add_argument("--backgrounds", required=True)
    br.add_argument("--test-days", required=True, help="jours réservés au test, ex. 2026-11-30,2026-12-01")
    br.add_argument("--cutouts", required=True)
    br.add_argument("--test-share", type=float, default=0.2)
    br.add_argument("--zone")
    br.add_argument("--camera")
    br.add_argument("--near", type=float, default=110)
    br.add_argument("--far", type=float, default=50)
    br.add_argument("--n-train", type=int, default=3000)
    br.add_argument("--n-test", type=int, default=600)
    br.add_argument("--openimages", help="banque YOLO (datasets/depots)")
    br.add_argument("--real", action="append", help="data_dir dont les dépôts qualifiés vont au test")
    br.add_argument("--out", default="datasets/regions")
    br.add_argument("--seed", type=int, default=0)
    br.add_argument("--pair", action="store_true", help="paires avant / après (juge « paire »)")
    br.set_defaults(func=cmd_build_regions)

    bm = sub.add_parser("benchmark-model", help="comparer des modèles sur le jeu de régions de test")
    bm.add_argument("--index", default="datasets/regions/index.csv")
    bm.add_argument("--det", action="append", help="détecteur YOLO (répétable)")
    bm.add_argument("--judge", action="append", help="classifieur dépôt / pas dépôt (répétable)")
    bm.add_argument("--judge-tta", action="append", help="juge avec moyenne sur variantes (répétable)")
    bm.add_argument("--openvocab", action="append", help="modèle à vocabulaire ouvert (YOLOE / YOLO-World)")
    bm.add_argument("--split", default="test")
    bm.add_argument("--json")
    bm.set_defaults(func=cmd_benchmark_model)

    pl = sub.add_parser("prelabel", help="pré-étiqueter les propositions (vocabulaire ouvert) pour trier la revue")
    pl.add_argument("--data-dir", default="data-review")
    pl.add_argument("--model", default="yoloe-26s-seg.pt", help="YOLOE ou YOLO-World")
    pl.set_defaults(func=cmd_prelabel)

    cp = sub.add_parser("check-plates", help="tester l'accès à la caméra de plaques (aucune plaque affichée)")
    cp.add_argument("--url", help="URL de la caméra (défaut : plates.url)")
    cp.add_argument("--hours", type=float, default=1)
    cp.set_defaults(func=cmd_check_plates)

    ps = sub.add_parser("plate-scenarios", help="mesurer la fiabilité de l'identification du véhicule")
    ps.add_argument("file", help="scénarios YAML (voir tests/data/plate_scenarios.yaml)")
    ps.set_defaults(func=cmd_plate_scenarios)

    cl = sub.add_parser("calibrate-plates", help="délai et sens entre départ des véhicules et lecture de plaque")
    cl.add_argument("--days", type=float, default=7)
    cl.add_argument("--camera", help="caméra dont les départs servent au calage (défaut : la première)")
    cl.add_argument("--save", action="store_true", help="enregistrer le calage (utilisé pour les dépôts)")
    cl.set_defaults(func=cmd_calibrate_plates)

    mc = sub.add_parser("milestone-cameras", help="catalogue des caméras du VMS Milestone (lecture seule)")
    mc.add_argument("--all", action="store_true", help="inclure les caméras désactivées")
    mc.add_argument("--yaml", help="bloc de configuration pour cette caméra (nom ou périphérique)")
    mc.add_argument("--id", help="identifiant de caméra à utiliser dans le bloc")
    mc.set_defaults(func=cmd_milestone_cameras)

    pr = sub.add_parser("prospect", help="classer les caméras du VMS selon les objets abandonnés enregistrés")
    pr.add_argument("--days", type=int, default=14)
    pr.add_argument("--match", help="motif sur le nom des caméras (expression régulière)")
    pr.add_argument("--step", type=float, default=300, help="une image toutes les N secondes d'enregistrement")
    pr.add_argument("--hours", default="7-19", help="plage horaire relue, ex. 7-19 (0-24 : journée entière)")
    pr.add_argument("--width", type=int, default=1280, help="largeur d'analyse (petits dépôts sur vue large)")
    pr.add_argument("--include-lpr", action="store_true", help="inclure les caméras de lecture de plaques")
    pr.add_argument("--workers", type=int, default=3)
    pr.add_argument("--passes", type=int, default=4, help="passes de rattrapage des jours en erreur")
    pr.add_argument("--retry-wait", type=float, default=600, help="attente avant une passe de rattrapage (s)")
    pr.add_argument("--judge-min", type=float, default=0.35, help="score minimal du juge (ombres, reflets écartés)")
    pr.set_defaults(func=cmd_prospect)

    dr = sub.add_parser("doctor", help="diagnostic de l'installation (modèles, réseau, droits) avant démarrage")
    dr.add_argument("--deep", action="store_true", help="tester aussi les identifiants (flux, stockage Milestone)")
    dr.set_defaults(func=cmd_doctor)

    mx = sub.add_parser("migrate-export", help="paquet de migration vers un serveur (base, preuves, modèles)")
    mx.add_argument("--out", default=".", help="dossier ou fichier .tar.gz")
    mx.add_argument("--data-dir", default="/var/lib/depotwatch", help="data_dir sur le serveur")
    mx.add_argument("--models-dir", default="/opt/depotwatch/models", help="dossier des modèles sur le serveur")
    mx.add_argument("--with-secrets", action="store_true", help="inclure config/.env (paquet à protéger)")
    mx.add_argument("--with-prospection", action="store_true", help="inclure les vignettes de prospection")
    mx.set_defaults(func=cmd_migrate_export)

    mi = sub.add_parser("migrate-import", help="installer un paquet de migration (vérifié) sur le serveur")
    mi.add_argument("bundle")
    mi.add_argument("--data-dir", default="/var/lib/depotwatch")
    mi.add_argument("--models-dir", default="/opt/depotwatch/models")
    mi.add_argument("--conf-dir", default="/etc/depotwatch")
    mi.add_argument("--cache-dir", default="/var/lib/depotwatch/.cache", help="cache des modèles de plaque")
    mi.add_argument("--force", action="store_true", help="remplacer la base et la configuration existantes")
    mi.add_argument("--sha256", help="empreinte du paquet affichée à l'export (garantit qu'il n'a pas été modifié)")
    mi.set_defaults(func=cmd_migrate_import)

    bk = sub.add_parser("backup", help="sauvegarde de la base et des preuves (rotation)")
    bk.add_argument("--out", help="dossier (défaut : <data_dir>/backups)")
    bk.add_argument("--keep", type=int, default=14)
    bk.set_defaults(func=cmd_backup)

    ed = sub.add_parser("export-dossier", help="constat PDF + archive des pièces, envoi éventuel")
    ed.add_argument("deposit", type=int)
    ed.add_argument("--out", help="fichier PDF (défaut : constat-<n°>.pdf ; archive à côté en .zip)")
    ed.add_argument("--send", action="store_true", help="envoyer à tous les destinataires configurés")
    ed.set_defaults(func=cmd_export_dossier)

    hp = sub.add_parser("hd-plate", help="lire la plaque d'un dépôt sur l'enregistrement HD (spec 018)")
    hp.add_argument("deposit", type=int)
    hp.set_defaults(func=cmd_hd_plate)

    iv = sub.add_parser("identify-vehicle", help="désigner le véhicule de l'auteur d'un dépôt (plaque)")
    iv.add_argument("deposit", type=int)
    iv.add_argument("--vehicle", type=int, help="identifiant du véhicule (sans : liste des véhicules)")
    iv.add_argument("--all", action="store_true", help="lister aussi les véhicules de passage")
    iv.add_argument("--arrival", help="heure d'arrivée réelle HH:MM:SS (si le suivi l'a coupé en deux)")
    iv.set_defaults(func=cmd_identify_vehicle)

    cc = sub.add_parser("crosscheck", help="contrôle croisé d'une journée (dépôts manqués en direct)")
    cc.add_argument("--date", required=True, help="AAAA-MM-JJ")
    cc.add_argument("--camera")
    cc.add_argument("--force", action="store_true", help="refaire un contrôle déjà consigné")
    cc.set_defaults(func=cmd_crosscheck)

    ca = sub.add_parser("calibrate", help="seuils du juge pour une précision cible")
    ca.add_argument("--judge", required=True)
    ca.add_argument("--index", default="datasets/regions/index.csv")
    ca.add_argument("--precision", type=float, default=0.95)
    ca.add_argument("--max-miss", type=float, default=0.02)
    ca.add_argument("--tta", action="store_true")
    ca.add_argument("--sources", help="calibrer seulement sur ces sources, ex. reel,mivia (cas réels validés)")
    ca.set_defaults(func=cmd_calibrate)

    mn = sub.add_parser("mine-negatives", help="pièges : zones d'images sans dépôt notées haut par le juge")
    mn.add_argument("images", help="dossier d'images SANS dépôt (période vérifiée propre)")
    mn.add_argument("--judge", required=True)
    mn.add_argument("--regions", default="datasets/regions")
    mn.add_argument("--zone")
    mn.add_argument("--camera")
    mn.add_argument("--match", help="motifs de nom retenus, ex. 2026-11-27,2026-11-28")
    mn.add_argument("--every", type=int, default=1)
    mn.add_argument("--per-image", type=int, default=3)
    mn.add_argument("--threshold", type=float, default=0.3)
    mn.set_defaults(func=cmd_mine_negatives)

    args = p.parse_args(argv)
    _setup_logging(args.verbose)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        logging.getLogger("depotwatch").error("%s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
