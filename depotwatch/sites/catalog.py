"""Catalogue des caméras d'un VMS Milestone, tiré de la copie de configuration du serveur d'enregistrement.

`ConfigurationDataset.xml` (DataSet .NET) est lu en flux ; seuls les champs utiles sont extraits. Les champs
de mot de passe (`EncryptedPassword`…) ne sont jamais lus, et le fichier n'est jamais copié sur disque.
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from urllib.parse import urlsplit

MODEL = re.compile(r"<name>DetectedModelName</name>\s*<value>([^<]*)</value>")
KEEP = {
    "Devices": ("IDDevice", "IDHardware", "Name", "DeviceType", "Enabled", "DeviceIndex"),
    "Hardware": ("IDHardware", "Name", "URI", "Settings"),
    "DeviceTrack": ("IDDevice", "IDTrack", "DefaultPlayback"),
}


@dataclass(slots=True)
class CatalogCamera:
    device_id: str
    track_id: str | None
    name: str
    hardware: str
    uri: str
    model: str
    index: int
    enabled: bool
    lpr: bool

    @property
    def host(self) -> str:
        return urlsplit(self.uri).hostname or self.uri


def _tag(el) -> str:
    return el.tag.rsplit("}", 1)[-1]


def parse_catalog(stream) -> list[CatalogCamera]:
    devices, hardware, tracks = [], {}, {}
    depth, record_depth = 0, None  # profondeur des fiches (2 ou 3 selon l'enveloppe du fichier)
    for event, el in ET.iterparse(stream, events=("start", "end")):
        if event == "start":
            depth += 1
            continue
        d, depth = depth, depth - 1
        if record_depth is None and _tag(el) in KEEP:
            record_depth = d
        if d != record_depth:
            continue
        kind = _tag(el)
        if kind in KEEP and len(el):
            rec = {}
            for child in el:
                name = _tag(child)
                if name in KEEP[kind]:
                    rec[name] = child.text or ""
            if kind == "Devices" and rec.get("DeviceType") == "Camera":
                devices.append(rec)
            elif kind == "Hardware":
                m = MODEL.search(rec.pop("Settings", ""))
                rec["Model"] = m.group(1) if m else ""
                hardware[rec.get("IDHardware")] = rec
            elif kind == "DeviceTrack" and rec.get("DefaultPlayback") == "true":
                tracks[rec.get("IDDevice")] = rec.get("IDTrack")
        el.clear()  # mémoire bornée, et rien d'autre n'est conservé
    out = []
    for d in devices:
        hw = hardware.get(d.get("IDHardware"), {})
        model = hw.get("Model", "")
        name = d.get("Name", "")
        out.append(
            CatalogCamera(
                device_id=d.get("IDDevice", ""),
                track_id=tracks.get(d.get("IDDevice")),
                name=name,
                hardware=hw.get("Name", ""),
                uri=hw.get("URI", ""),
                model=model,
                index=int(d.get("DeviceIndex") or 0),
                enabled=d.get("Enabled") == "true",
                lpr="license plate" in model.lower() or "plaque" in name.lower(),
            )
        )
    return sorted(out, key=lambda c: c.name.lower())


def load_catalog(milestone_cfg) -> list[CatalogCamera]:
    """Lit la configuration (chemin UNC en SMB, ou chemin local), en mémoire seulement."""
    path = milestone_cfg.config_path
    if not path:
        raise ValueError("crosscheck.milestone.config_path non renseigné (ConfigurationDataset.xml)")
    if path.startswith("\\\\"):
        from depotwatch.crosscheck.sources import SmbFS

        fs = SmbFS(path.lstrip("\\").split("\\")[0], milestone_cfg.username, milestone_cfg.password)
        data = fs.read_all(path)
    else:
        with open(path, "rb") as f:
            data = f.read()
    return parse_catalog(io.BytesIO(data))


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower().encode("ascii", "ignore").decode()).strip("-")
    return s[:40] or "camera"


def camera_yaml(cam: CatalogCamera, camera_id: str | None = None) -> str:
    """Bloc de configuration prêt à coller (identifiants en variables, zone = image entière à affiner)."""
    cid = camera_id or slug(cam.name)
    env = re.sub(r"[^A-Z0-9]", "_", cid.upper())
    return f"""cameras:
  - id: {cid}
    name: "{cam.name}"
    url: "rtsp://${{{env}_USER}}:${{{env}_PASSWORD}}@{cam.host}/axis-media/media.amp?camera={cam.index + 1}"
    analysis_fps: 1
    zones:            # image entière : à affiner avec `depotwatch calibrate`
      - kind: watch
        points: [[0.03, 0.03], [0.97, 0.03], [0.97, 0.97], [0.03, 0.97]]
crosscheck:
  milestone:
    devices:
      {cid}: {{device: {cam.device_id}, track: auto}}
"""
