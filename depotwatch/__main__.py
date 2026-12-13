"""Ligne de commande : `depotwatch run | replay | check-camera`."""

from __future__ import annotations

import argparse
import logging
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


def cmd_export_dataset(args: argparse.Namespace) -> int:
    from depotwatch.dataset_export import export_deposits
    from depotwatch.models.repository import DepositRepository

    cfg = load_config(args.config)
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

    if args.no_detector:
        detector = NullDetector()
    else:
        try:
            d = load_config(args.config).detector
        except FileNotFoundError:
            d = DetectorConfig()
        detector = YoloDetector(d.model, d.device, d.confidence, d.imgsz, d.object_model)

    def progress(i, n, res):
        m = res.metrics
        print(f"[{i}/{n}] {res.item.video.name} : trouvés {m.tp}, manqués {m.fn}, fausses alertes {m.fp}", flush=True)

    report = run_manifest(Path(args.manifest), detector, progress=None if args.quiet else progress)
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
    out = to_manifest(videos, Path(args.out), freeze_s=args.freeze, limit=args.limit)
    pos = sum(v.positive for v in videos[: args.limit or None])
    print(f"{min(len(videos), args.limit or len(videos))} vidéo(s) ({pos} avec dépôt) → {out}")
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
    e.set_defaults(func=cmd_export_dataset)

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
    mm.set_defaults(func=cmd_mivia_manifest)

    args = p.parse_args(argv)
    _setup_logging(args.verbose)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        logging.getLogger("depotwatch").error("%s", exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
