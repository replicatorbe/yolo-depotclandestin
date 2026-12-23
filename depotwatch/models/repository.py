"""Persistance SQLite des dépôts et des notifications."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from depotwatch.models.domain import Deposit, DepositStatus

_SCHEMA = """
CREATE TABLE IF NOT EXISTS deposits (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('confirmed','to_review','true_positive','false_positive','removed')),
    appeared_at TEXT NOT NULL,
    confirmed_at TEXT NOT NULL,
    removed_at TEXT,
    visit_start TEXT,
    visit_end TEXT,
    bbox TEXT NOT NULL,
    label TEXT,
    label_confidence REAL,
    area_ratio REAL NOT NULL,
    before_path TEXT,
    after_path TEXT,
    annotated_path TEXT,
    visit_path TEXT,
    clip_path TEXT,
    note TEXT,
    updated_at TEXT NOT NULL,
    verification TEXT,
    hd_path TEXT,
    author_path TEXT,
    plate_verdict TEXT,
    timeline_path TEXT
);
CREATE INDEX IF NOT EXISTS idx_deposits_camera ON deposits(camera_id, confirmed_at);
CREATE TABLE IF NOT EXISTS plates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    car_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    text TEXT NOT NULL,
    country TEXT,
    direction INTEGER,
    confidence REAL,
    plate_path TEXT,
    vehicle_path TEXT,
    UNIQUE (source, car_id)
);
CREATE INDEX IF NOT EXISTS idx_plates_ts ON plates(ts);
CREATE INDEX IF NOT EXISTS idx_plates_source_ts ON plates(source, ts);
CREATE TABLE IF NOT EXISTS deposit_plates (
    deposit_id INTEGER NOT NULL,
    plate_id INTEGER NOT NULL,
    rank INTEGER NOT NULL,
    score REAL NOT NULL,
    delta_s REAL NOT NULL,
    window TEXT NOT NULL,
    evidence TEXT,
    PRIMARY KEY (deposit_id, plate_id)
);
CREATE TABLE IF NOT EXISTS vehicle_departures (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    side TEXT,
    arrival_ts TEXT,
    label TEXT
);
CREATE TABLE IF NOT EXISTS plate_access (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    deposit_id INTEGER NOT NULL,
    user TEXT NOT NULL,
    ts TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS plate_calibration (
    camera_id TEXT NOT NULL,
    side TEXT NOT NULL,
    data TEXT NOT NULL,
    computed_at TEXT NOT NULL,
    PRIMARY KEY (camera_id, side)
);
CREATE TABLE IF NOT EXISTS hd_plates (
    deposit_id INTEGER PRIMARY KEY,
    status TEXT NOT NULL,
    pattern TEXT,
    fmt TEXT,
    frames INTEGER NOT NULL DEFAULT 0,
    readings INTEGER NOT NULL DEFAULT 0,
    agree INTEGER NOT NULL DEFAULT 0,
    level TEXT,
    reason TEXT,
    crop_path TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS exports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    deposit_id INTEGER NOT NULL,
    kind TEXT NOT NULL,
    action TEXT NOT NULL,
    user TEXT NOT NULL,
    recipients TEXT,
    sha256 TEXT NOT NULL,
    ok INTEGER NOT NULL,
    error TEXT,
    ts TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS plate_feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    deposit_id INTEGER NOT NULL,
    plate_id INTEGER,
    verdict TEXT NOT NULL CHECK (verdict IN ('ok','wrong','none')),
    user TEXT NOT NULL,
    ts TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_departures_ts ON vehicle_departures(ts);
CREATE INDEX IF NOT EXISTS idx_departures_arrival ON vehicle_departures(arrival_ts);
CREATE INDEX IF NOT EXISTS idx_plate_access_dep ON plate_access(deposit_id);
CREATE INDEX IF NOT EXISTS idx_deposit_plates_plate ON deposit_plates(plate_id);
CREATE INDEX IF NOT EXISTS idx_deposits_confirmed ON deposits(confirmed_at);
CREATE INDEX IF NOT EXISTS idx_deposits_status ON deposits(status, confirmed_at);
CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    deposit_id INTEGER NOT NULL REFERENCES deposits(id) ON DELETE CASCADE,
    channel TEXT NOT NULL CHECK (channel IN ('webhook','email','tcp')),
    sent_at TEXT NOT NULL,
    ok INTEGER NOT NULL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_notifications_dep ON notifications(deposit_id);
CREATE TABLE IF NOT EXISTS prospect_days (
    device_id TEXT NOT NULL,
    name TEXT NOT NULL,
    day TEXT NOT NULL,
    frames INTEGER NOT NULL,
    proposals INTEGER NOT NULL,
    error TEXT,
    PRIMARY KEY (device_id, day)
);
CREATE TABLE IF NOT EXISTS prospect_findings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    device_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    bbox TEXT NOT NULL,
    thumb_path TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_prospect_findings ON prospect_findings(device_id, ts);
CREATE TABLE IF NOT EXISTS crosscheck_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    day TEXT NOT NULL,
    camera_id TEXT NOT NULL,
    started_at TEXT NOT NULL,
    frames INTEGER NOT NULL,
    proposals INTEGER NOT NULL,
    matched INTEGER NOT NULL,
    missed INTEGER NOT NULL,
    error TEXT,
    duration_s REAL,
    known INTEGER,
    transient INTEGER,
    UNIQUE (day, camera_id)
);
CREATE TABLE IF NOT EXISTS system_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    kind TEXT NOT NULL,
    key TEXT NOT NULL,
    label TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_system_events_at ON system_events(at);
CREATE TABLE IF NOT EXISTS blind_periods (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    camera_id TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT NOT NULL,
    reason TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_blind_periods_end ON blind_periods(ended_at);
CREATE TABLE IF NOT EXISTS daily_summaries (
    day TEXT PRIMARY KEY,
    sent_at TEXT NOT NULL
);
"""

_COLUMNS = (
    "camera_id",
    "status",
    "appeared_at",
    "confirmed_at",
    "removed_at",
    "visit_start",
    "visit_end",
    "bbox",
    "label",
    "label_confidence",
    "area_ratio",
    "before_path",
    "after_path",
    "annotated_path",
    "visit_path",
    "clip_path",
    "note",
    "updated_at",
    "verification",
    "hd_path",
    "author_path",
    "plate_verdict",
    "timeline_path",
)


def _iso(d: datetime | None) -> str | None:
    """Horodatages stockés en UTC : les comparaisons textuelles en SQL restent justes toute l'année
    (heure d'été / d'hiver)."""
    if d is None:
        return None
    if d.tzinfo is None:
        d = d.astimezone()
    return d.astimezone(UTC).isoformat()


def _dt(s: str | None) -> datetime | None:
    """Relu en heure locale (affichage, journaux)."""
    return datetime.fromisoformat(s).astimezone() if s else None


_TIME_COLUMNS = {
    "deposits": ("appeared_at", "confirmed_at", "removed_at", "visit_start", "visit_end", "updated_at"),
    "notifications": ("sent_at",),
    "plates": ("ts",),
    "vehicle_departures": ("ts", "arrival_ts"),
    "plate_access": ("ts",),
}


class DepositRepository:
    """Accès thread-safe à la base (une connexion, protégée par un verrou)."""

    def __init__(self, db_path: Path | str):
        if str(db_path) != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(_SCHEMA)
        self._migrate()
        self._migrate_utc()
        self._migrate_crosscheck()
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")

    def _migrate_utc(self) -> None:
        """Version 1 : horodatages réécrits en UTC (les anciennes lignes étaient en heure locale)."""
        if self._conn.execute("PRAGMA user_version").fetchone()[0] >= 1:
            return
        with self._conn:
            for table, cols in _TIME_COLUMNS.items():
                for col in cols:
                    rows = self._conn.execute(f"SELECT rowid, {col} FROM {table} WHERE {col} IS NOT NULL").fetchall()
                    for rowid, value in rows:
                        try:
                            utc = _iso(datetime.fromisoformat(value))
                        except ValueError:
                            continue
                        if utc != value:
                            self._conn.execute(f"UPDATE {table} SET {col}=? WHERE rowid=?", (utc, rowid))
            self._conn.execute("PRAGMA user_version = 1")

    def _migrate_crosscheck(self) -> None:
        """Spec 031 : propositions écartées (dépôt déjà signalé, passagères) ; NULL pour les anciens contrôles."""
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(crosscheck_runs)")}
        with self._conn:
            for col in ("known", "transient"):
                if col not in cols:
                    self._conn.execute(f"ALTER TABLE crosscheck_runs ADD COLUMN {col} INTEGER")

    def _migrate(self) -> None:
        """Bases créées par une version antérieure : statut « to_review » et colonne « verification »."""
        sql = self._conn.execute("SELECT sql FROM sqlite_master WHERE name='deposits'").fetchone()[0]
        if "to_review" in sql:
            with self._conn:
                for table, wanted in (
                    ("deposits", _COLUMNS),
                    ("vehicle_departures", ("arrival_ts", "label")),
                    ("deposit_plates", ("evidence",)),
                ):
                    cols = {r[1] for r in self._conn.execute(f"PRAGMA table_info({table})")}
                    for col in wanted:
                        if col not in cols:  # colonnes ajoutées par une version plus récente
                            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} TEXT")
            return
        cols = [r[1] for r in self._conn.execute("PRAGMA table_info(deposits)")]
        keep = ",".join(c for c in ("id", *_COLUMNS) if c in cols)
        self._conn.execute("PRAGMA foreign_keys = OFF")
        create = _SCHEMA.split(";")[0].replace("TABLE IF NOT EXISTS deposits", "TABLE deposits_new")
        with self._conn:
            self._conn.execute(create)
            self._conn.execute(f"INSERT INTO deposits_new ({keep}) SELECT {keep} FROM deposits")
            self._conn.execute("DROP TABLE deposits")
            self._conn.execute("ALTER TABLE deposits_new RENAME TO deposits")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_deposits_camera ON deposits(camera_id, confirmed_at)")
        self._conn.execute("PRAGMA foreign_keys = ON")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _row_values(self, d: Deposit) -> tuple:
        return (
            d.camera_id,
            d.status.value,
            _iso(d.appeared_at),
            _iso(d.confirmed_at),
            _iso(d.removed_at),
            _iso(d.visit_start),
            _iso(d.visit_end),
            json.dumps(d.bbox),
            d.label,
            d.label_confidence,
            d.area_ratio,
            d.before_path,
            d.after_path,
            d.annotated_path,
            d.visit_path,
            d.clip_path,
            d.note,
            _iso(d.updated_at),
            d.verification,
            d.hd_path,
            d.author_path,
            d.plate_verdict,
            d.timeline_path,
        )

    @staticmethod
    def _from_row(row: sqlite3.Row) -> Deposit:
        return Deposit(
            id=row["id"],
            camera_id=row["camera_id"],
            status=DepositStatus(row["status"]),
            appeared_at=_dt(row["appeared_at"]),
            confirmed_at=_dt(row["confirmed_at"]),
            removed_at=_dt(row["removed_at"]),
            visit_start=_dt(row["visit_start"]),
            visit_end=_dt(row["visit_end"]),
            bbox=json.loads(row["bbox"]),
            label=row["label"],
            label_confidence=row["label_confidence"],
            area_ratio=row["area_ratio"],
            before_path=row["before_path"],
            after_path=row["after_path"],
            annotated_path=row["annotated_path"],
            visit_path=row["visit_path"],
            clip_path=row["clip_path"],
            note=row["note"],
            updated_at=_dt(row["updated_at"]),
            verification=row["verification"],
            hd_path=row["hd_path"],
            author_path=row["author_path"],
            plate_verdict=row["plate_verdict"],
            timeline_path=row["timeline_path"],
        )

    def add(self, d: Deposit) -> Deposit:
        placeholders = ",".join("?" * len(_COLUMNS))
        with self._lock, self._conn:
            cur = self._conn.execute(
                f"INSERT INTO deposits ({','.join(_COLUMNS)}) VALUES ({placeholders})", self._row_values(d)
            )
        d.id = cur.lastrowid
        return d

    def update(self, d: Deposit) -> Deposit:
        if d.id is None:
            raise ValueError("dépôt sans identifiant")
        assignments = ",".join(f"{c}=?" for c in _COLUMNS)
        with self._lock, self._conn:
            self._conn.execute(f"UPDATE deposits SET {assignments} WHERE id=?", (*self._row_values(d), d.id))
        return d

    def set_clip_path(self, deposit_id: int, path: str) -> None:
        """Mise à jour d'une seule colonne (n'écrase pas un statut changé entre-temps depuis l'interface)."""
        with self._lock, self._conn:
            self._conn.execute("UPDATE deposits SET clip_path=? WHERE id=?", (path, deposit_id))

    def get(self, deposit_id: int) -> Deposit | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM deposits WHERE id=?", (deposit_id,)).fetchone()
        return self._from_row(row) if row else None

    def list(
        self, limit: int = 50, status: str | None = None, camera_id: str | None = None, order: str = "date"
    ) -> list[Deposit]:
        sql, args = "SELECT * FROM deposits WHERE 1=1", []
        if status:
            sql += " AND status=?"
            args.append(status)
        if camera_id:
            sql += " AND camera_id=?"
            args.append(camera_id)
        if order == "confidence":
            sql += " ORDER BY label_confidence IS NULL, label_confidence DESC, id LIMIT ?"
        else:
            sql += " ORDER BY confirmed_at DESC, id DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [self._from_row(r) for r in rows]

    def active_for_camera(self, camera_id: str) -> list[Deposit]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM deposits WHERE camera_id=? AND status IN ('confirmed','to_review','true_positive')"
                " AND removed_at IS NULL",
                (camera_id,),
            ).fetchall()
        return [self._from_row(r) for r in rows]

    def purgeable_before(self, cutoff: datetime) -> list[Deposit]:
        """Dépôts résolus (fausse alerte, enlevé) confirmés avant `cutoff`. Un dépôt encore au sol n'est pas
        purgé : il est toujours surveillé et sa preuve reste utile tant qu'il n'est pas enlevé."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM deposits WHERE confirmed_at < ? AND (status IN ('false_positive','removed')"
                " OR removed_at IS NOT NULL)",
                (_iso(cutoff),),
            ).fetchall()
        return [self._from_row(r) for r in rows]

    def delete(self, deposit_id: int) -> None:
        """Supprime le dépôt et ce qui y est rattaché (liens de plaques, journal de consultation)."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM deposit_plates WHERE deposit_id=?", (deposit_id,))
            self._conn.execute("DELETE FROM plate_access WHERE deposit_id=?", (deposit_id,))
            self._conn.execute("DELETE FROM plate_feedback WHERE deposit_id=?", (deposit_id,))
            self._conn.execute("DELETE FROM hd_plates WHERE deposit_id=?", (deposit_id,))
            self._conn.execute("DELETE FROM exports WHERE deposit_id=?", (deposit_id,))
            self._conn.execute("DELETE FROM deposits WHERE id=?", (deposit_id,))

    def add_notification(self, deposit_id: int, channel: str, ok: bool, error: str | None, at: datetime) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO notifications (deposit_id, channel, sent_at, ok, error) VALUES (?,?,?,?,?)",
                (deposit_id, channel, _iso(at), int(ok), error),
            )

    def notifications(self, deposit_id: int) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT channel, sent_at, ok, error FROM notifications WHERE deposit_id=? ORDER BY id",
                (deposit_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # -- prospection multi-sites (spec 016) ------------------------------------------------

    def prospect_done(self, device_id: str, day: str) -> bool:
        with self._lock:
            return (
                self._conn.execute(
                    "SELECT 1 FROM prospect_days WHERE device_id=? AND day=? AND error IS NULL AND frames > 0",
                    (device_id, day),
                ).fetchone()
                is not None
            )

    def add_prospect_day(
        self, device_id: str, name: str, day: str, frames: int, proposals: int, error: str | None
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO prospect_days (device_id, name, day, frames, proposals, error)"
                " VALUES (?,?,?,?,?,?)",
                (device_id, name, day, frames, proposals, error),
            )

    def add_prospect_finding(self, device_id: str, ts, bbox: list[float], thumb_path: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO prospect_findings (device_id, ts, bbox, thumb_path) VALUES (?,?,?,?)",
                (device_id, _iso(ts), json.dumps([round(v, 4) for v in bbox]), thumb_path),
            )

    def delete_prospect_findings(self, device_id: str, t1, t2) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM prospect_findings WHERE device_id=? AND ts >= ? AND ts < ?",
                (device_id, _iso(t1), _iso(t2)),
            )

    def prospect_ranking(self) -> list[dict]:
        """Caméras classées par objets par jour (jours d'au moins 24 images seulement)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT device_id, MAX(name) AS name, COUNT(*) AS days,"
                " SUM(CASE WHEN frames >= 24 THEN 1 ELSE 0 END) AS good_days, SUM(frames) AS frames,"
                " SUM(proposals) AS proposals, SUM(CASE WHEN error IS NOT NULL THEN 1 ELSE 0 END) AS errors"
                " FROM prospect_days GROUP BY device_id"
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["per_day"] = round(d["proposals"] / d["good_days"], 2) if d["good_days"] else None
            out.append(d)
        return sorted(out, key=lambda d: (d["per_day"] is None, -(d["per_day"] or 0), d["name"]))

    def prospect_findings_for(self, device_id: str | None = None, limit: int = 500) -> list[dict]:
        sql = "SELECT id, device_id, ts, bbox, thumb_path FROM prospect_findings"
        args: tuple = ()
        if device_id:
            sql += " WHERE device_id=?"
            args = (device_id,)
        with self._lock:
            rows = self._conn.execute(sql + " ORDER BY ts DESC LIMIT ?", (*args, limit)).fetchall()
        return [{**dict(r), "ts": _dt(r["ts"])} for r in rows]

    def prospect_finding(self, finding_id: int) -> dict | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM prospect_findings WHERE id=?", (finding_id,)).fetchone()
        return dict(r) if r else None

    def purge_prospect(self, before) -> list[str]:
        """Supprime les objets de prospection plus anciens que `before` ; renvoie les vignettes à effacer."""
        with self._lock, self._conn:
            rows = self._conn.execute(
                "SELECT thumb_path FROM prospect_findings WHERE ts < ?", (_iso(before),)
            ).fetchall()
            self._conn.execute("DELETE FROM prospect_findings WHERE ts < ?", (_iso(before),))
        return [r[0] for r in rows]

    # -- contrôle croisé (spec 014) ----------------------------------------------------------

    def has_crosscheck(self, day: str, camera_id: str, successful: bool = True) -> bool:
        sql = "SELECT 1 FROM crosscheck_runs WHERE day=? AND camera_id=?" + (" AND error IS NULL" if successful else "")
        with self._lock:
            return self._conn.execute(sql, (day, camera_id)).fetchone() is not None

    def add_crosscheck(
        self,
        day: str,
        camera_id: str,
        started_at,
        frames: int,
        proposals: int,
        matched: int,
        missed: int,
        error: str | None,
        duration_s: float,
        known: int | None = None,
        transient: int | None = None,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO crosscheck_runs (day, camera_id, started_at, frames, proposals, matched,"
                " missed, error, duration_s, known, transient) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    day,
                    camera_id,
                    _iso(started_at),
                    frames,
                    proposals,
                    matched,
                    missed,
                    error,
                    duration_s,
                    known,
                    transient,
                ),
            )

    def delete_crosscheck(self, day: str, camera_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM crosscheck_runs WHERE day=? AND camera_id=?", (day, camera_id))

    def crosscheck_runs(self, limit: int = 60) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT day, camera_id, started_at, frames, proposals, matched, missed, error, duration_s, known,"
                " transient FROM crosscheck_runs ORDER BY day DESC, camera_id LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def deposits_between(self, camera_id: str, t1, t2) -> list[Deposit]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM deposits WHERE camera_id=? AND appeared_at >= ? AND appeared_at <= ?",
                (camera_id, _iso(t1), _iso(t2)),
            ).fetchall()
        return [self._from_row(r) for r in rows]

    def deposits_active_between(self, camera_id: str, t1, t2) -> list[Deposit]:
        """Dépôts présents à un moment de [t1, t2] : apparus avant t2, pas enlevés avant t1, pas des fausses alertes."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM deposits WHERE camera_id=? AND appeared_at <= ? AND status != 'false_positive'"
                " AND (removed_at IS NULL OR removed_at >= ?)",
                (camera_id, _iso(t2), _iso(t1)),
            ).fetchall()
        return [self._from_row(r) for r in rows]

    # -- temps sans surveillance (spec 031) ------------------------------------------------------

    def add_blind_period(self, camera_id: str, start: datetime, end: datetime, reason: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO blind_periods (camera_id, started_at, ended_at, reason) VALUES (?,?,?,?)",
                (camera_id, _iso(start), _iso(end), reason),
            )

    def blind_periods_between(self, t1: datetime, t2: datetime) -> list[dict]:
        """Périodes qui recoupent [t1, t2] (bornes non rognées)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT camera_id, started_at, ended_at, reason FROM blind_periods"
                " WHERE ended_at >= ? AND started_at <= ? ORDER BY started_at, id",
                (_iso(t1), _iso(t2)),
            ).fetchall()
        return [{**dict(r), "started_at": _dt(r["started_at"]), "ended_at": _dt(r["ended_at"])} for r in rows]

    def purge_blind_periods(self, before: datetime) -> int:
        with self._lock, self._conn:
            return self._conn.execute("DELETE FROM blind_periods WHERE ended_at < ?", (_iso(before),)).rowcount

    # -- synthèse quotidienne et incidents (spec 026) ----------------------------------------

    def add_system_event(self, at: datetime, kind: str, key: str, label: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO system_events (at, kind, key, label) VALUES (?,?,?,?)", (_iso(at), kind, key, label)
            )

    def system_events_between(self, t1: datetime, t2: datetime) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT at, kind, key, label FROM system_events WHERE at >= ? AND at <= ? ORDER BY at, id",
                (_iso(t1), _iso(t2)),
            ).fetchall()
        return [{**dict(r), "at": _dt(r["at"])} for r in rows]

    def purge_system_events(self, before: datetime) -> int:
        with self._lock, self._conn:
            return self._conn.execute("DELETE FROM system_events WHERE at < ?", (_iso(before),)).rowcount

    def summary_sent(self, day: str) -> bool:
        with self._lock:
            return self._conn.execute("SELECT 1 FROM daily_summaries WHERE day=?", (day,)).fetchone() is not None

    def mark_summary_sent(self, day: str, at: datetime) -> None:
        with self._lock, self._conn:
            self._conn.execute("INSERT OR REPLACE INTO daily_summaries (day, sent_at) VALUES (?,?)", (day, _iso(at)))

    def last_summary_at(self) -> datetime | None:
        with self._lock:
            row = self._conn.execute("SELECT MAX(sent_at) FROM daily_summaries").fetchone()
        return _dt(row[0]) if row and row[0] else None

    def deposits_confirmed_between(self, t1: datetime, t2: datetime) -> list[Deposit]:
        """Dépôts confirmés (en direct ou par le contrôle de nuit) dans la période, toutes caméras."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM deposits WHERE confirmed_at > ? AND confirmed_at <= ? ORDER BY appeared_at, id",
                (_iso(t1), _iso(t2)),
            ).fetchall()
        return [self._from_row(r) for r in rows]

    def pending_count(self) -> int:
        """Dépôts pas encore qualifiés par un agent (détecté ou incertain), toutes dates."""
        with self._lock:
            return self._conn.execute(
                "SELECT COUNT(*) FROM deposits WHERE status IN ('confirmed','to_review')"
            ).fetchone()[0]

    def recall_estimate(self) -> dict:
        """Rappel estimé = vrais dépôts vus en direct / (vus en direct + manqués confirmés par le contrôle croisé)."""
        with self._lock:
            live = self._conn.execute(
                "SELECT COUNT(*) FROM deposits WHERE status='true_positive' AND (note IS NULL OR note NOT LIKE"
                " 'contrôle croisé%')"
            ).fetchone()[0]
            missed = self._conn.execute(
                "SELECT COUNT(*) FROM deposits WHERE status='true_positive' AND note LIKE 'contrôle croisé%'"
            ).fetchone()[0]
            pending = self._conn.execute(
                "SELECT COUNT(*) FROM deposits WHERE status='to_review' AND note LIKE 'contrôle croisé%'"
            ).fetchone()[0]
        total = live + missed
        return {"live": live, "missed": missed, "pending": pending, "recall": live / total if total else None}

    # -- plaques (spec 010) ---------------------------------------------------------------

    def add_plate(self, r) -> int | None:
        """Enregistre une lecture ; None si elle existe déjà (même source et même passage)."""
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO plates (source, car_id, ts, text, country, direction, confidence, plate_path,"
                " vehicle_path) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    r.source,
                    r.car_id,
                    _iso(r.ts),
                    r.text,
                    r.country,
                    r.direction,
                    r.confidence,
                    r.plate_path,
                    r.vehicle_path,
                ),
            )
        return cur.lastrowid if cur.rowcount else None

    def latest_plates(self, limit: int = 30):
        with self._lock:
            rows = self._conn.execute("SELECT * FROM plates ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
        return [_plate_from_row(r) for r in rows]

    def last_plate_ts(self, source: str):
        with self._lock:
            row = self._conn.execute("SELECT MAX(ts) FROM plates WHERE source=?", (source,)).fetchone()
        return _dt(row[0]) if row and row[0] else None

    def plates_between(self, t1, t2):
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM plates WHERE ts >= ? AND ts <= ? ORDER BY ts", (_iso(t1), _iso(t2))
            ).fetchall()
        return [_plate_from_row(r) for r in rows]

    def purge_plates(self, cutoff):
        """Lectures non liées plus vieilles que `cutoff` : renvoie leurs chemins d'images puis les efface."""
        with self._lock, self._conn:
            rows = self._conn.execute(
                "SELECT * FROM plates WHERE ts < ? AND id NOT IN (SELECT plate_id FROM deposit_plates)", (_iso(cutoff),)
            ).fetchall()
            self._conn.execute(
                "DELETE FROM plates WHERE ts < ? AND id NOT IN (SELECT plate_id FROM deposit_plates)", (_iso(cutoff),)
            )
        return [_plate_from_row(r) for r in rows]

    def unlink_plates(self, deposit_id: int) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM deposit_plates WHERE deposit_id=?", (deposit_id,))

    def link_plates(self, deposit_id: int, links) -> None:
        with self._lock, self._conn:
            self._conn.executemany(
                "INSERT OR REPLACE INTO deposit_plates (deposit_id, plate_id, rank, score, delta_s, window, evidence)"
                " VALUES (?,?,?,?,?,?,?)",
                [
                    (
                        deposit_id,
                        link[0],
                        link[1],
                        link[2],
                        link[3],
                        link[4],
                        json.dumps(link[5], ensure_ascii=False) if len(link) > 5 and link[5] else None,
                    )
                    for link in links
                ],
            )

    def deposit_plates(self, deposit_id: int) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT p.*, d.rank, d.score, d.delta_s, d.window, d.evidence FROM deposit_plates d"
                " JOIN plates p ON p.id = d.plate_id WHERE d.deposit_id=? ORDER BY d.rank",
                (deposit_id,),
            ).fetchall()
        return [
            {
                "read": _plate_from_row(r),
                "rank": r["rank"],
                "score": r["score"],
                "delta_s": r["delta_s"],
                "window": r["window"],
                "evidence": json.loads(r["evidence"]) if r["evidence"] else {},
            }
            for r in rows
        ]

    def add_departure(self, camera_id: str, ts, side: str | None, arrival=None, label: str | None = None) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO vehicle_departures (camera_id, ts, side, arrival_ts, label) VALUES (?,?,?,?,?)",
                (camera_id, _iso(ts), side, _iso(arrival), label),
            )

    def departures_between(self, t1, t2, camera_id: str | None = None) -> list:
        sql, args = "SELECT ts FROM vehicle_departures WHERE ts >= ? AND ts <= ?", [_iso(t1), _iso(t2)]
        if camera_id is not None:
            sql += " AND camera_id = ?"
            args.append(camera_id)
        with self._lock:
            rows = self._conn.execute(sql + " ORDER BY ts", args).fetchall()
        return [_dt(r[0]) for r in rows]

    def departures_detail(self, t1, t2, camera_id: str) -> list[dict]:
        """Véhicules repartis entre t1 et t2 (identifiant, arrivée, départ, côté, type) : jamais de plaque."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, arrival_ts, ts, side, label FROM vehicle_departures"
                " WHERE ts >= ? AND ts <= ? AND camera_id = ? ORDER BY ts",
                (_iso(t1), _iso(t2), camera_id),
            ).fetchall()
        return [
            {"id": r[0], "arrival": _dt(r[1]) if r[1] else None, "departure": _dt(r[2]), "side": r[3], "label": r[4]}
            for r in rows
        ]

    def purge_departures(self, cutoff) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM vehicle_departures WHERE ts < ?", (_iso(cutoff),))

    def save_plate_calibration(self, camera_id: str, cals: dict, at) -> None:
        with self._lock, self._conn:
            for side, c in cals.items():
                self._conn.execute(
                    "INSERT OR REPLACE INTO plate_calibration (camera_id, side, data, computed_at) VALUES (?,?,?,?)",
                    (camera_id, side, json.dumps(c.to_dict()), _iso(at)),
                )

    def plate_calibration(self, camera_id: str) -> dict:
        from depotwatch.services.plate_calibration import SideCalibration

        with self._lock:
            rows = self._conn.execute(
                "SELECT side, data FROM plate_calibration WHERE camera_id=?", (camera_id,)
            ).fetchall()
        return {r[0]: SideCalibration(**json.loads(r[1])) for r in rows}

    def save_hd_plate(self, deposit_id: int, row: dict, at) -> None:
        cols = ("status", "pattern", "fmt", "frames", "readings", "agree", "level", "reason", "crop_path")
        with self._lock, self._conn:
            self._conn.execute(
                f"INSERT OR REPLACE INTO hd_plates (deposit_id, {', '.join(cols)}, created_at)"
                f" VALUES (?, {', '.join('?' * len(cols))}, ?)",
                (deposit_id, *(row.get(c) for c in cols), _iso(at)),
            )

    def hd_plate(self, deposit_id: int) -> dict | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM hd_plates WHERE deposit_id=?", (deposit_id,)).fetchone()
        return dict(r) if r else None

    def deposits_for_hd(self, since, until) -> list:
        """Dépôts confirmés entre since et until, sans lecture HD : à traiter (spec 018)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM deposits WHERE confirmed_at >= ? AND confirmed_at <= ?"
                " AND status IN ('confirmed','true_positive','to_review')"
                " AND id NOT IN (SELECT deposit_id FROM hd_plates) ORDER BY confirmed_at",
                (_iso(since), _iso(until)),
            ).fetchall()
        return [self._from_row(r) for r in rows]

    def add_export(self, deposit_id: int, kind: str, action: str, user: str, recipients: list[str] | None,
                   sha256: str, ok: bool, error: str | None, at) -> None:  # fmt: skip
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO exports (deposit_id, kind, action, user, recipients, sha256, ok, error, ts)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (deposit_id, kind, action, user, ", ".join(recipients or []), sha256, int(ok), error, _iso(at)),
            )

    def exports_for(self, deposit_id: int) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM exports WHERE deposit_id=? ORDER BY id", (deposit_id,)).fetchall()
        return [dict(r) for r in rows]

    def add_plate_feedback(self, deposit_id: int, plate_id: int | None, verdict: str, user: str, at) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO plate_feedback (deposit_id, plate_id, verdict, user, ts) VALUES (?,?,?,?,?)",
                (deposit_id, plate_id, verdict, user, _iso(at)),
            )

    def plate_feedback(self, deposit_id: int) -> dict[int | None, str]:
        """Dernier avis de l'agent par plaque (None : « aucune de ces plaques »)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT plate_id, verdict FROM plate_feedback WHERE deposit_id=? ORDER BY id", (deposit_id,)
            ).fetchall()
        return {r[0]: r[1] for r in rows}

    def plate_feedback_stats(self) -> dict:
        """Fiabilité mesurée : plaques confirmées / rejetées par les agents (dernier avis par dépôt et plaque)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT verdict, COUNT(*) FROM plate_feedback f WHERE id = (SELECT MAX(id) FROM plate_feedback g"
                " WHERE g.deposit_id=f.deposit_id AND g.plate_id IS f.plate_id) GROUP BY verdict"
            ).fetchall()
        return {"ok": 0, "wrong": 0, "none": 0, **{r[0]: r[1] for r in rows}}

    def log_plate_access(self, deposit_id: int, user: str, at) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO plate_access (deposit_id, user, ts) VALUES (?,?,?)", (deposit_id, user, _iso(at))
            )

    def plate_accesses(self, deposit_id: int) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT user, ts FROM plate_access WHERE deposit_id=? ORDER BY ts", (deposit_id,)
            ).fetchall()
        return [{"user": r[0], "ts": r[1]} for r in rows]


def _plate_from_row(row):
    from depotwatch.services.plates import PlateRead

    return PlateRead(
        row["source"],
        row["car_id"],
        _dt(row["ts"]),
        row["text"],
        row["country"],
        row["direction"],
        row["confidence"],
        row["plate_path"],
        row["vehicle_path"],
        id=row["id"],
    )
