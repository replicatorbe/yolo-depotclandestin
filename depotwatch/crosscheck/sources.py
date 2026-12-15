"""Sources d'images pour le contrôle croisé (lecture seule des enregistrements du VMS).

- `FolderFrames` : dossier d'images horodatées `AAAA-MM-JJ_HH-MM-SS.jpg` (export de n'importe quel VMS).
- `MilestoneFrames` : blocs d'enregistrement Milestone (`…/<périphérique>_LOCAL_<date>/<piste>/blockN.blk`).
  Chaque bloc commence par un horodatage FILETIME (8 octets) puis le flux H.264 brut ; on lit l'en-tête et
  une image clé, sans rien écrire. Le stockage peut être local ou partagé en SMB (smbprotocol, optionnel).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import struct
import subprocess
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from depotwatch.datasets.timelapse import load_frames

log = logging.getLogger(__name__)
EPOCH = datetime(1601, 1, 1, tzinfo=UTC)
READ_STEPS = (1_000_000, 2_000_000, 3_500_000)  # image clé 4K : ~0,5 Mo la nuit, 1,5 à 2 Mo de jour
BLOCK = re.compile(r"block(\d+)\.blk$")
COLUMN = re.compile(r"<column>\s*<name>([0-9a-fA-F-]{36})</name>.*?<size>(\d+)</size>", re.S)
TABLE_TS = re.compile(r"_LOCAL_(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})")


class FolderFrames:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)

    def frames(self, start: datetime, end: datetime) -> Iterator[tuple[datetime, np.ndarray]]:
        for ts, path in load_frames(self.folder):
            if start <= ts <= end:
                img = cv2.imread(str(path))
                if img is not None:
                    yield ts, img


class LocalFS:
    def listdir(self, path: str) -> list[str]:
        return os.listdir(path)

    def read_head(self, path: str, n: int) -> bytes:
        with open(path, "rb") as f:
            return f.read(n)

    def join(self, *parts: str) -> str:
        return os.path.join(*parts)

    def list_blocks(self, folder: str) -> list[tuple[str, datetime | None]]:
        return [(n, None) for n in os.listdir(folder)]  # en local, la date du fichier n'est pas fiable


def unc_server(path: str | None) -> str | None:
    """Serveur d'un chemin UNC (\\\\serveur\\partage\\… ou //serveur/partage/…), sinon None."""
    if path and path.startswith(("\\\\", "//")):
        return path.replace("/", "\\").lstrip("\\").split("\\", 1)[0] or None
    return None


def open_fs(root: str, username: str | None, password: str | None):
    """Accès en lecture seule au stockage : partage SMB pour un chemin UNC, dossier local sinon."""
    server = unc_server(root)
    return SmbFS(server, username, password) if server else LocalFS()


class SmbFS:
    """Partage SMB en lecture seule (smbprotocol). Les identifiants ne sont jamais journalisés."""

    RETRIES = 3

    def __init__(self, server: str, username: str | None, password: str | None):
        import smbclient
        from smbprotocol.exceptions import SMBException

        self._smb = smbclient
        self._errors = (OSError, ValueError, SMBException)
        self._session = (server, username, password)
        # identifiants repassés à chaque appel : après une coupure, smbclient rouvre lui-même la connexion
        # et, sans eux, tenterait une session anonyme (SMBAuthenticationError sur tout le reste de la nuit)
        self._kw = {"username": username, "password": password}
        smbclient.register_session(server, username=username, password=password)

    def _retry(self, fn, *args):
        """Coupure réseau ou session SMB perdue : on rouvre la session et on réessaie (3 fois, attente croissante)."""
        for attempt in range(self.RETRIES):
            try:
                return fn(*args)
            except FileNotFoundError:
                raise
            except self._errors as exc:
                if attempt == self.RETRIES - 1:
                    raise
                log.info("SMB : %s, reconnexion (essai %d)", type(exc).__name__, attempt + 2)
                time.sleep(2 * (attempt + 1))
                try:
                    self._smb.reset_connection_cache()
                    server, user, pwd = self._session
                    self._smb.register_session(server, username=user, password=pwd)
                except Exception:  # noqa: BLE001 — l'essai suivant le dira
                    pass
        return None

    def listdir(self, path: str) -> list[str]:
        return self._retry(lambda: self._smb.listdir(path, **self._kw))

    def list_blocks(self, folder: str) -> list[tuple[str, datetime | None]]:
        """Blocs datés par la liste du dossier (date de création ≈ début du bloc + 3 s), sans les ouvrir."""
        return self._retry(self._list_blocks, folder)

    def _list_blocks(self, folder: str) -> list[tuple[str, datetime | None]]:
        out = []
        for e in self._smb.scandir(folder, **self._kw):
            try:
                # date tirée de la réponse de liste elle-même : e.stat() coûterait une requête par bloc (~80 ms)
                out.append((e.name, e.smb_info.creation_time.astimezone()))
            except (AttributeError, OSError, ValueError, OverflowError):
                out.append((e.name, None))
        return out

    def read_all(self, path: str) -> bytes:
        return self.read_head(path, 1 << 31)

    def read_head(self, path: str, n: int) -> bytes:
        return self._retry(self._read_head, path, n)

    def _read_head(self, path: str, n: int) -> bytes:
        with self._smb.open_file(path, mode="rb", **self._kw) as f:
            chunks, size = [], 0
            while size < n:  # par petits morceaux : le serveur limite les « crédits » SMB par requête
                data = f.read(min(262_144, n - size))
                if not data:
                    break
                chunks.append(data)
                size += len(data)
            return b"".join(chunks)

    def join(self, *parts: str) -> str:
        return "\\".join(p.rstrip("\\") for p in parts)


def filetime(head: bytes) -> datetime | None:
    if len(head) < 8:
        return None
    (value,) = struct.unpack("<q", head[:8])
    try:
        ts = EPOCH + timedelta(microseconds=value / 10)
    except (OverflowError, ValueError):
        return None
    return ts.astimezone() if 2000 <= ts.year <= 2100 else None


def truncated(img: np.ndarray) -> bool:
    """Image clé tronquée : ffmpeg prolonge la dernière ligne décodée en stries verticales jusqu'en bas.

    Dans le bas de l'image (3 % de la hauteur), chaque ligne est presque identique à la précédente : une
    vraie scène n'a pas cela (le capteur ajoute du bruit). On prend la médiane de l'écart d'une ligne à
    l'autre, qui ignore les quelques lignes du bord retouchées par la compression JPEG. Il faut aussi que
    ces lignes varient de gauche à droite, au moins 5 fois plus que de haut en bas : une zone uniforme
    (bandeau d'incrustation, nuit noire) ne varie dans aucun sens, une scène douce (brouillard) varie
    autant dans les deux. Les stries d'une image 4K sont douces : on compare les deux sens plutôt que
    d'exiger un contraste minimal (spec 025).
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)
    h, w = g.shape
    if h < 10 or w < 3:
        return False
    band = g[h - max(4, int(0.03 * h)) :]
    vertical = float(np.median(np.mean(np.abs(np.diff(band, axis=0)), axis=1)))
    horizontal = float(np.mean(np.abs(np.diff(band, axis=1))))
    return vertical < 0.3 and horizontal > max(0.3, 5 * vertical)  # stries : bien plus nettes en largeur


def video_codec(data: bytes) -> str:
    """H.264 ou H.265 d'après la première unité NAL de paramètres (VPS/SPS) trouvée dans le flux."""
    i = data.find(b"\x00\x00\x01")
    while 0 <= i < len(data) - 3:
        b = data[i + 3]
        if (b >> 1) & 0x3F in (32, 33) and b & 0x81 == 0:  # VPS / SPS H.265 (bit interdit et poids fort à zéro)
            return "hevc"
        if b & 0x1F == 7:  # SPS H.264
            return "h264"
        i = data.find(b"\x00\x00\x01", i + 3)
    return "h264"


def first_frame(h264: bytes) -> np.ndarray | None:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise FileNotFoundError("ffmpeg introuvable")
    r = subprocess.run(
        [
            exe,
            "-v",
            "quiet",
            "-f",
            video_codec(h264[:65536]),  # certaines caméras enregistrent en H.265
            "-i",
            "pipe:0",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "pipe:1",
        ],
        input=h264,
        capture_output=True,
        timeout=60,
    )
    if not r.stdout:
        return None
    return cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)


def decode_all(stream: bytes) -> list[np.ndarray]:
    """Toutes les images décodables d'un flux (lecture de plaque, spec 018)."""
    exe = shutil.which("ffmpeg")
    if not exe:
        raise FileNotFoundError("ffmpeg introuvable")
    r = subprocess.run(
        [exe, "-v", "quiet", "-f", video_codec(stream[:65536]), "-i", "pipe:0",
         "-f", "image2pipe", "-vcodec", "mjpeg", "-q:v", "2", "pipe:1"],
        input=stream, capture_output=True, timeout=180, check=False,
    )  # fmt: skip
    out, data, i = [], r.stdout, 0
    while True:  # flux de JPEG concaténés : découpe sur les marqueurs début (FFD8) / fin (FFD9)
        a = data.find(b"\xff\xd8", i)
        b = data.find(b"\xff\xd9", a + 2) if a >= 0 else -1
        if a < 0 or b < 0:
            break
        img = cv2.imdecode(np.frombuffer(data[a : b + 2], np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            out.append(img)
        i = b + 2
    return out


KEY_NAL = re.compile(rb"\x00\x00\x00\x01(?:\x67|\x40\x01)")  # SPS H.264 / VPS H.265 : début d'image clé


def record_times(block: bytes) -> list[datetime]:
    """Heure de chaque image clé d'un bloc : chaque enregistrement porte, 12 octets avant le flux, l'heure
    en millisecondes Unix (gros-boutiste). Seules les heures à moins d'un jour de l'en-tête du bloc comptent."""
    t0 = filetime(block)
    if t0 is None:
        return []
    out = []
    for m in KEY_NAL.finditer(block):
        p = m.start()
        if p < 12:
            continue
        v = int.from_bytes(block[p - 12 : p - 4], "big")
        try:
            t = datetime.fromtimestamp(v / 1000, UTC).astimezone()
        except (OverflowError, OSError, ValueError):
            continue
        if abs((t - t0).total_seconds()) < 86400:
            out.append(t)
    return out


class MilestoneFrames:
    def __init__(self, root: str, device: str, track: str | None, step_s: float = 150, fs=None, max_width: int = 1280):
        # track None ou « auto » : piste vidéo = la plus volumineuse du config.xml de chaque tranche horaire
        self.root, self.device, self.step_s = root, device, step_s
        self.track = None if track in (None, "", "auto") else track
        self._auto_track: str | None = None
        self.fs = fs or LocalFS()
        self.max_width = max_width

    @staticmethod
    def _overlaps(table: str, start: datetime, end: datetime) -> bool:
        """Le nom d'une table horaire porte son heure de fin (heure locale) : on évite de lister les autres."""
        m = TABLE_TS.search(table)
        if not m:
            return True
        try:
            t_end = datetime.strptime(m.group(1), "%Y-%m-%d_%H-%M-%S").astimezone()
        except ValueError:
            return True
        return start - timedelta(hours=2) <= t_end <= end + timedelta(hours=3)

    def _track_for(self, table_path: str) -> str | None:
        if self.track:
            return self.track
        try:
            xml = self.fs.read_head(self.fs.join(table_path, "config.xml"), 200_000).decode("utf-8", "replace")
        except OSError:
            return self._auto_track
        cols = [(int(size), name) for name, size in COLUMN.findall(xml)]
        if cols:
            self._auto_track = max(cols)[1]
        return self._auto_track

    def _read_frame(self, path: str) -> tuple[datetime, np.ndarray] | None:
        """En-tête et image clé complète du bloc : on lit davantage tant qu'elle est tronquée."""
        for n in READ_STEPS:
            try:
                data = self.fs.read_head(path, n)
            except OSError:
                return None
            ts = filetime(data)
            if ts is None:
                return None
            img = first_frame(data[8:])
            if img is not None and not truncated(img):
                return ts, img
            if len(data) < n:  # bloc entier déjà lu
                return None
        return None

    def frames(self, start: datetime, end: datetime) -> Iterator[tuple[datetime, np.ndarray]]:
        prefix = f"{self.device}_LOCAL_"
        tables = sorted(t for t in self.fs.listdir(self.root) if t.startswith(prefix) and self._overlaps(t, start, end))
        last: datetime | None = None
        for table in tables:
            track = self._track_for(self.fs.join(self.root, table))
            if not track:
                continue
            folder = self.fs.join(self.root, table, track)
            try:
                listing = (
                    self.fs.list_blocks(folder)
                    if hasattr(self.fs, "list_blocks")
                    else [(n, None) for n in self.fs.listdir(folder)]
                )
            except OSError as exc:
                log.debug("table illisible %s : %s", table, type(exc).__name__)
                continue
            listing = sorted(
                ((n, t) for n, t in listing if BLOCK.search(n)), key=lambda x: int(BLOCK.search(x[0]).group(1))
            )
            if listing and all(t is not None for _, t in listing):
                for ts, img in self._prefetched(folder, listing, start, end, last):
                    last = ts
                    yield ts, img
                continue
            for name, approx in listing:
                path = self.fs.join(folder, name)
                if approx is not None:  # datation par la liste : on n'ouvre que les blocs retenus
                    if not start - timedelta(seconds=30) <= approx <= end + timedelta(seconds=30):
                        continue
                    if last is not None and (approx - last).total_seconds() < self.step_s - 30:
                        continue
                else:
                    try:
                        ts0 = filetime(self.fs.read_head(path, 8))
                    except OSError:
                        continue
                    if ts0 is None or not start <= ts0 <= end:
                        continue
                    if last is not None and (ts0 - last).total_seconds() < self.step_s:
                        continue
                got = self._read_frame(path)
                if got is None:
                    continue
                ts, img = got
                if not start <= ts <= end:
                    continue
                h, w = img.shape[:2]
                if w > self.max_width:
                    img = cv2.resize(img, (self.max_width, int(h * self.max_width / w)), interpolation=cv2.INTER_AREA)
                last = ts
                yield ts, img

    def _wanted(self, listing, i: int, start: datetime, end: datetime, last: datetime | None) -> int | None:
        """Premier bloc à partir de `i` à ouvrir, d'après sa date de liste, sachant la dernière image retenue."""
        for j in range(i, len(listing)):
            approx = listing[j][1]
            if not start - timedelta(seconds=30) <= approx <= end + timedelta(seconds=30):
                continue
            if last is not None and (approx - last).total_seconds() < self.step_s - 30:
                continue
            return j
        return None

    def _prefetched(self, folder, listing, start, end, last):
        """Mêmes blocs que la lecture séquentielle, mais le bloc probablement suivant est lu et décodé pendant
        qu'on traite le courant (réseau et décodage se recouvrent). Au plus 2 lectures simultanées : le
        serveur Milestone en refuse au-delà de 3. Si le bloc courant est illisible ou hors période, la
        prévision est abandonnée et l'on reprend au bloc suivant, comme en séquentiel."""
        from concurrent.futures import ThreadPoolExecutor

        def read(j):
            return self._read_frame(self.fs.join(folder, listing[j][0]))

        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="milestone") as pool:
            futures = {}
            cur = self._wanted(listing, 0, start, end, last)
            while cur is not None:
                if cur not in futures:
                    futures[cur] = pool.submit(read, cur)
                # prévision : le bloc courant sera retenu avec une heure proche de sa date de liste
                guess = self._wanted(listing, cur + 1, start, end, listing[cur][1] - timedelta(seconds=3))
                if guess is not None and guess not in futures:
                    futures[guess] = pool.submit(read, guess)
                got = futures.pop(cur).result()
                if got is not None and start <= got[0] <= end:
                    ts, img = got
                    h, w = img.shape[:2]
                    if w > self.max_width:
                        img = cv2.resize(
                            img, (self.max_width, int(h * self.max_width / w)), interpolation=cv2.INTER_AREA
                        )
                    last = ts
                    yield ts, img
                nxt = self._wanted(listing, cur + 1, start, end, last)
                for j in [j for j in futures if j != nxt]:  # prévision fausse : abandonnée
                    futures.pop(j).cancel()
                cur = nxt

    def _read_ahead(self, folder: str, names: list[str]) -> Iterator[bytes | None]:
        """Blocs entiers dans l'ordre ; le suivant est lu pendant le décodage du courant (seuls les octets
        sont lus d'avance, jamais les images décodées : quelques Mo, pas des centaines)."""
        from concurrent.futures import ThreadPoolExecutor

        def read(name):
            path = self.fs.join(folder, name)
            try:
                return self.fs.read_all(path) if hasattr(self.fs, "read_all") else self.fs.read_head(path, 1 << 30)
            except OSError:
                return None

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="milestone") as pool:
            nxt = pool.submit(read, names[0]) if names else None
            for k in range(len(names)):
                cur = nxt
                nxt = pool.submit(read, names[k + 1]) if k + 1 < len(names) else None
                yield cur.result()

    def dense(self, start: datetime, end: datetime, fps: float = 1.0) -> Iterator[tuple[datetime, np.ndarray]]:
        """Images en pleine résolution à `fps` images/s entre start et end (blocs lus en entier)."""
        prefix = f"{self.device}_LOCAL_"
        tables = sorted(t for t in self.fs.listdir(self.root) if t.startswith(prefix) and self._overlaps(t, start, end))
        last: datetime | None = None
        for table in tables:
            track = self._track_for(self.fs.join(self.root, table))
            if not track:
                continue
            folder = self.fs.join(self.root, table, track)
            try:
                listing = self.fs.list_blocks(folder) if hasattr(self.fs, "list_blocks") else []
                if not listing:
                    listing = [(n, None) for n in self.fs.listdir(folder)]
            except OSError:
                continue
            listing = sorted(
                ((n, t) for n, t in listing if BLOCK.search(n)), key=lambda x: int(BLOCK.search(x[0]).group(1))
            )
            # un bloc dure ~20-30 s : il peut commencer jusqu'à une minute avant `start`
            names = [
                n for n, approx in listing
                if approx is None or start - timedelta(seconds=60) <= approx <= end + timedelta(seconds=5)
            ]  # fmt: skip
            for data in self._read_ahead(folder, names):
                if data is None:
                    continue
                ts0 = filetime(data)
                if ts0 is None:
                    continue
                times = record_times(data)
                imgs = decode_all(data[8:])
                if len(times) != len(imgs):  # heures par image introuvables : réparties sur ~2 s par image
                    times = [ts0 + timedelta(seconds=2 * k) for k in range(len(imgs))]
                for ts, img in zip(times, imgs, strict=True):
                    if start <= ts <= end and (last is None or (ts - last).total_seconds() >= 1 / fps - 0.05):
                        last = ts
                        yield ts, img


def build_source(cfg, camera_id: str):
    """Source configurée pour une caméra (None si non configurée)."""
    if cfg.source == "folder":
        return FolderFrames(cfg.folder) if cfg.folder else None
    m = cfg.milestone
    dev = m.devices.get(camera_id)
    if not m.root or not dev:
        return None
    return MilestoneFrames(m.root, dev["device"], dev.get("track"), cfg.step_s, open_fs(m.root, m.username, m.password))
