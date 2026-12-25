"""Chargement et validation de la configuration (YAML + variables d'environnement)."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)\}")


class ZoneConfig(BaseModel):
    kind: Literal["watch", "exclude"]
    points: list[tuple[float, float]] = Field(min_length=3)

    @field_validator("points")
    @classmethod
    def _normalized(cls, pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
        for x, y in pts:
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"point ({x}, {y}) hors de l'intervalle normalisé 0-1")
        return pts


class RulesConfig(BaseModel):
    """Paramètres de décision « dépôt » (voir README pour leur réglage)."""

    static_seconds: float = Field(300, gt=0, description="persistance exigée avant confirmation")
    min_area_ratio: float = Field(0.004, gt=0, lt=1, description="surface minimale / surface de la zone")
    diff_threshold: int = Field(28, ge=1, le=255, description="seuil de différence de niveau de gris")
    global_change_ratio: float = Field(0.35, gt=0, le=1, description="au-delà : changement d'éclairage")
    calm_seconds: float = Field(8, ge=0, description="délai sans personne avant analyse statique")
    parked_vehicle_s: float = Field(
        300, ge=0, description="véhicule venu avec une personne : scène occupée tant qu'il reste (max)"
    )
    visit_gap_s: float = Field(15, ge=0, description="délai sans acteur pour clore un passage")
    candidate_timeout_s: float = Field(30, gt=0, description="absence tolérée d'un candidat")
    clear_seconds: float = Field(60, gt=0, description="absence d'un dépôt avant « enlevé »")
    min_presence_ratio: float = Field(0.7, gt=0, le=1)
    background_alpha: float = Field(0.02, gt=0, lt=1, description="vitesse d'adaptation de la référence")
    chroma_gain: float = Field(
        1.5, ge=0, le=5, description="poids de la couleur (chrominance) dans la différence ; 0 = gris seul"
    )
    suspect_ratio: float = Field(
        0.5, gt=0, le=1, description="part du seuil de différence au-delà de laquelle un pixel est « suspect »"
    )
    suspect_slowdown: float = Field(
        50, ge=1, description="pixels suspects : adaptation de la référence ralentie d'autant (1 = pas de ralenti)"
    )
    small_area_ratio: float = Field(
        0, ge=0, lt=1, description="petits objets (entre cette surface et la minimale) : retenus si le juge y croit"
    )
    small_judge_min: float = Field(0.5, gt=0, le=1, description="petit objet : avis « dépôt » minimal du juge")
    keep_area_factor: float = Field(
        0.5, gt=0, le=1, description="un candidat suivi reste vu au-delà de cette part de la surface minimale"
    )
    warmup_seconds: float = Field(5, ge=0, description="durée d'apprentissage initiale de la référence")
    relearn_seconds: float = Field(
        20, ge=0, description="après un changement global ou une coupure : image stable exigée avant de reprendre"
    )
    relearn_max_seconds: float = Field(180, gt=0, description="réapprentissage : délai maximal avant de reprendre")
    max_frame_gap_s: float = Field(30, gt=0, description="coupure du flux au-delà de laquelle on réapprend")
    degraded_seconds: float = Field(120, gt=0, description="durée d'image dégradée (buée, éblouissement) avant alerte")
    quality_learn_s: float = Field(120, ge=0, description="apprentissage de la qualité normale de l'image")
    before_offsets_s: list[float] = Field(
        default_factory=lambda: [600.0, 180.0, 30.0], description="images d'avant (s avant l'apparition)"
    )
    track_max_missing_s: float = Field(3, gt=0, description="absence tolérée d'un acteur suivi (occultation)")
    link_window_s: float = Field(60, ge=0, description="délai max entre le départ de l'auteur et l'apparition")
    warmup_ignore_actors: bool = Field(False, description="apprendre la référence même si une personne est visible")
    actor_margin_ratio: float = Field(0.15, ge=0, le=1, description="élargissement de la zone pour les acteurs")
    buffer_minutes: float = Field(15, gt=0, le=120)
    long_buffer_minutes: float = Field(
        90, ge=0, le=240, description="tampon long (1 image / 30 s) : image d'avant un long stationnement, −10 min"
    )
    attached_release_s: float = Field(
        30, ge=0, description="objet au contact d'un véhicule : confirmé seulement après ce délai sans contact"
    )
    attached_max_s: float = Field(
        1800, gt=0, description="contact au-delà : transmis quand même, au plus « à vérifier » (véhicule garé)"
    )
    long_mask_s: float = Field(
        600, ge=0, description="véhicule garé au moins ce temps sur la zone d'un objet déjà là : déplacé, écarté"
    )
    buffer_fps: float = Field(1, gt=0, le=5)
    analysis_width: int = Field(960, ge=320, le=3840)


class CameraConfig(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    name: str
    url: str
    analysis_fps: float = Field(2, ge=0.2, le=10)
    zones: list[ZoneConfig]
    rules: RulesConfig = RulesConfig()
    snapshot_url: str | None = None  # photo HD au moment de confirmer (ex. VAPIX axis-cgi/jpg/image.cgi)

    @model_validator(mode="after")
    def _has_watch_zone(self) -> CameraConfig:
        if not any(z.kind == "watch" for z in self.zones):
            raise ValueError(f"caméra {self.id} : au moins une zone 'watch' est requise")
        return self


class DetectorConfig(BaseModel):
    model: str = "yolo26n.pt"
    device: str = "cpu"
    confidence: float = Field(0.35, gt=0, lt=1)
    imgsz: int = 640
    judge_model: str | None = None  # classifieur « dépôt / pas dépôt » (scripts/experiment.py)
    judge_mode: Literal["single", "pair"] = "single"  # pair : le juge compare l'avant et l'après
    judge_tta: bool = False  # moyenne sur plusieurs variantes de la région
    judge_accept: float = Field(0.7, gt=0, le=1, description="probabilité au-delà : dépôt confirmé")
    judge_reject: float = Field(0.15, ge=0, lt=1, description="en deçà, sans objet reconnu : écarté")
    judge_link_min: float = Field(0.25, ge=0, le=1, description="juge minimal pour qu'un passage confirme")
    object_model: str | None = None


class WebConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8080
    username: str | None = None
    password: str | None = None
    public_url: str | None = None
    allowed_hosts: list[str] | None = None  # en-tête Host accepté (défaut : local → localhost ; sinon tout)

    @property
    def effective_hosts(self) -> list[str]:
        if self.allowed_hosts:
            return self.allowed_hosts
        return ["127.0.0.1", "localhost", "::1", "[::1]"] if self.is_local else ["*"]

    @property
    def is_local(self) -> bool:
        return self.host in ("127.0.0.1", "localhost", "::1")

    @property
    def proxied(self) -> bool:
        """Publiée par un reverse proxy : adresse publique ou noms d'hôte autres que locaux."""
        local = {"127.0.0.1", "localhost", "::1", "[::1]"}
        return bool(self.public_url) or any(h not in local for h in self.allowed_hosts or [])

    @property
    def open_access(self) -> bool:
        """Sans identifiants : seulement en local strict (ni réseau, ni reverse proxy)."""
        return self.is_local and not self.proxied and not self.password

    @model_validator(mode="after")
    def _auth_when_exposed(self) -> WebConfig:
        if (not self.is_local or self.proxied) and not (self.username and self.password):
            raise ValueError(
                "web.username et web.password sont obligatoires si l'interface est ouverte au réseau "
                "(web.host non local) ou publiée par un reverse proxy (web.public_url, web.allowed_hosts)"
            )
        return self


class WebhookConfig(BaseModel):
    enabled: bool = False
    url: str | None = None


class EmailConfig(BaseModel):
    enabled: bool = False
    host: str | None = None
    port: int = 587
    starttls: bool = True
    username: str | None = None
    password: str | None = None
    sender: str | None = None
    recipients: list[str] = []
    attach_author: bool = False  # joindre l'image de l'auteur probable (personne identifiable)


class TcpConfig(BaseModel):
    enabled: bool = False
    host: str | None = None
    port: int = 1234
    message: str = "DEPOT_{camera_id}"


class DailySummaryConfig(BaseModel):
    """Synthèse du matin (spec 026) : dépôts des dernières 24 h, en attente, contrôle de nuit, incidents."""

    enabled: bool = False
    hour: int = Field(7, ge=0, le=23, description="heure d'envoi (après le contrôle de nuit)")
    max_images: int = Field(6, ge=0, description="images de synthèse jointes (nouveaux dépôts les plus récents)")


class NotificationsConfig(BaseModel):
    camera_events: bool = Field(False, description="prévenir aussi d'une image dégradée (buée, éblouissement)")
    system_events: bool | None = Field(None, description="supervision (pannes) : défaut = actif si un canal l'est")
    daily_summary: DailySummaryConfig = DailySummaryConfig()
    webhook: WebhookConfig = WebhookConfig()
    email: EmailConfig = EmailConfig()
    tcp: TcpConfig = TcpConfig()


class VerificationConfig(BaseModel):
    """Vérifications avant confirmation d'un dépôt (correspondance d'image, contour, modèle)."""

    enabled: bool = True
    history_interval_s: float = Field(60, gt=0, description="intervalle entre deux instantanés de la scène")
    history_minutes: float = Field(30, gt=0, le=240, description="profondeur de l'historique (en mémoire)")
    history_guard_s: float = Field(20, ge=0, description="instantanés ignorés juste avant l'apparition")
    match_similarity: float = Field(0.75, gt=0, le=1, description="au-delà : la région était déjà ainsi avant")
    ghost_ratio: float = Field(1.5, gt=1, description="contour plus marqué dans la référence : fantôme")
    shadow_texture_similarity: float = Field(
        0.8, gt=0, le=1, description="texture du sol conservée, seule la luminosité change : ombre ou reflet"
    )
    stability_probe_s: float = Field(30, gt=0, description="image témoin du candidat prise après ce délai")
    stability_similarity: float = Field(0.7, gt=0, le=1, description="en deçà : contenu instable (reflet, feuillage)")
    prior_object_min: float = Field(
        0.5, gt=0, le=1, description="juge sur l'image d'avant le véhicule : au-delà, un objet était déjà là"
    )
    unrecognized: Literal["review", "alert", "ignore"] = Field(
        "review", description="objet non reconnu par le modèle : à vérifier, alerte ou ignoré"
    )


class PlatesConfig(BaseModel):
    """Caméra de lecture de plaques (CAMMRA LPR sur Axis). DÉSACTIVÉ par défaut : à n'activer qu'après
    validation du délégué à la protection des données (base légale, analyse d'impact)."""

    enabled: bool = False
    url: str | None = None  # ex. http://${ANPR_USER}:${ANPR_PASSWORD}@192.0.2.20
    poll_interval_s: float = Field(60, ge=5)
    live_view: bool = Field(
        False, description="page « plaques en temps réel » (tous les passages ; consultation tracée)"
    )
    retention_hours: float = Field(72, gt=0, description="lectures non liées à un dépôt : effacées après")
    offset_s: float = Field(13, description="délai entre le départ du véhicule et la lecture de sa plaque")
    tolerance_s: float = Field(20, gt=0)
    direction: int | None = Field(None, description="sens de circulation attendu au départ (calibrate-plates)")
    arrival_offset_s: float | None = Field(None, description="délai lecture → arrivée (négatif), si connu")
    timeout_s: float = Field(10, gt=0)


class MilestoneConfig(BaseModel):
    """Lecture seule des enregistrements Milestone (blocs .blk) : racine du stockage (chemin UNC ou local)."""

    root: str | None = None  # ex. \\\\serveur\\E$\\MediaDatabase\\<stockage>
    username: str | None = None
    password: str | None = None
    devices: dict[str, dict[str, str]] = Field(default_factory=dict)  # caméra → {device, track}
    config_path: str | None = None  # ConfigurationDataset.xml du serveur d'enregistrement (catalogue, lecture seule)


class ExportsConfig(BaseModel):
    """Constat de dépôt (specs 019-020) : un seul document pour tous les destinataires (service travaux,
    police…). L'envoi utilise le serveur SMTP des notifications (notifications.email)."""

    site_name: str = Field("", description="en-tête du constat, ex. « Commune de … — service environnement »")
    recipients: list[str] = Field(default_factory=list, description="destinataires du constat (un seul envoi)")
    max_attachment_mb: float = Field(15, gt=0, description="au-delà, l'archive police n'est pas jointe")
    include_video: bool = True

    @field_validator("recipients", mode="before")
    @classmethod
    def _merge_services(cls, v):
        """Ancienne forme par service ({travaux: [...], police: [...]}) : fusionnée en une seule liste."""
        if isinstance(v, dict):
            out: list[str] = []
            for addrs in v.values():
                out += [a for a in (addrs or []) if a not in out]
            return out
        return v or []


class HdPlateConfig(BaseModel):
    """Lecture de plaque sur l'enregistrement HD de la caméra du dépôt (spec 018) : lecteur local (fast-alpr,
    extra « alpr »), enregistrements lus comme pour le contrôle croisé (crosscheck.milestone)."""

    enabled: bool = False
    delay_s: float = Field(180, ge=0, description="attente après la confirmation (enregistrement écrit)")
    max_age_h: float = Field(24, gt=0, description="dépôts plus anciens ignorés par le traitement automatique")
    fps: float = Field(0.5, gt=0, le=5, description="images lues par seconde d'enregistrement")
    detector_model: str = "yolo-v9-s-608-license-plate-end2end"
    ocr_model: str = "cct-s-v2-global-model"
    min_conf: float = Field(0.3, ge=0, le=1)


class CrosscheckConfig(BaseModel):
    """Contrôle croisé nocturne : retrouver dans les enregistrements du VMS les dépôts manqués en direct."""

    enabled: bool = False
    hour: int = Field(3, ge=0, le=23)
    step_s: float = Field(150, ge=30, description="une image toutes les step_s secondes d'enregistrement")
    source: Literal["milestone", "folder"] = "folder"
    folder: str | None = None  # images horodatées AAAA-MM-JJ_HH-MM-SS.jpg (export du VMS)
    milestone: MilestoneConfig = MilestoneConfig()
    match_before_s: float = Field(900, ge=0, description="proposition jusqu'à ce délai avant l'alerte")
    match_after_s: float = Field(3600, ge=0, description="proposition jusqu'à ce délai après l'alerte")
    persist_check_s: float = Field(
        600, ge=0, description="l'objet doit être encore là ce délai plus tard (0 : pas de vérification)"
    )
    persist_checks: int = Field(3, ge=1, description="images ultérieures comparées avant de conclure « passager »")


class MonitoringConfig(BaseModel):
    """Supervision : seuils avant alerte (un événement par épisode, puis un au retour)."""

    offline_after_s: float = Field(300, gt=0, description="caméra sans image depuis ce délai : injoignable")
    recover_after_s: float = Field(60, ge=0, description="rétablissement stable exigé avant le message de retour")
    disk_min_free_pct: float = Field(10, ge=0, le=100)
    plates_error_after_s: float = Field(900, ge=0)
    interval_s: float = Field(30, gt=0)


class AppConfig(BaseModel):
    data_dir: Path = Path("./data")
    timezone: str = "Europe/Brussels"
    retention_days: int = Field(30, ge=1)
    detector: DetectorConfig = DetectorConfig()
    web: WebConfig = WebConfig()
    notifications: NotificationsConfig = NotificationsConfig()
    verification: VerificationConfig = VerificationConfig()
    plates: PlatesConfig = PlatesConfig()
    crosscheck: CrosscheckConfig = CrosscheckConfig()
    hd_plate: HdPlateConfig = HdPlateConfig()
    exports: ExportsConfig = ExportsConfig()
    monitoring: MonitoringConfig = MonitoringConfig()
    cameras: list[CameraConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> AppConfig:
        ids = [c.id for c in self.cameras]
        if len(ids) != len(set(ids)):
            raise ValueError("identifiants de caméras en double")
        return self

    def camera(self, camera_id: str) -> CameraConfig:
        for cam in self.cameras:
            if cam.id == camera_id:
                return cam
        raise KeyError(camera_id)

    @property
    def evidence_dir(self) -> Path:
        return self.data_dir / "evidence"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "depotwatch.sqlite3"


def _expand_env(value: object) -> object:
    if isinstance(value, str):

        def repl(m: re.Match[str]) -> str:
            name = m.group(1)
            if name not in os.environ:
                raise ValueError(f"variable d'environnement manquante : {name}")
            return os.environ[name]

        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def load_env_file(path: Path) -> None:
    """Charge un fichier KEY=VALUE (sans écraser l'environnement existant)."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def load_config(path: str | Path | None = None) -> AppConfig:
    cfg_path = Path(path or os.environ.get("DEPOTWATCH_CONFIG", "config/config.yaml"))
    if not cfg_path.is_file():
        raise FileNotFoundError(f"configuration introuvable : {cfg_path} (copier config/config.example.yaml)")
    load_env_file(cfg_path.parent / ".env")
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    cfg = AppConfig.model_validate(_expand_env(raw))
    # Un chemin relatif s'entend depuis le répertoire de lancement (racine du projet en dev,
    # chemin absolu conseillé en production).
    cfg.data_dir = cfg.data_dir.resolve()
    return cfg
