"""Persistance SQLite des dépôts et des notifications."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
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
    author_path TEXT
);
CREATE INDEX IF NOT EXISTS idx_deposits_camera ON deposits(camera_id, confirmed_at);
CREATE TABLE IF NOT EXISTS notifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    deposit_id INTEGER NOT NULL REFERENCES deposits(id) ON DELETE CASCADE,
    channel TEXT NOT NULL CHECK (channel IN ('webhook','email','tcp')),
    sent_at TEXT NOT NULL,
    ok INTEGER NOT NULL,
    error TEXT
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
)


def _iso(d: datetime | None) -> str | None:
    return d.isoformat() if d else None


def _dt(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None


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

    def _migrate(self) -> None:
        """Bases créées par une version antérieure : statut « to_review » et colonne « verification »."""
        sql = self._conn.execute("SELECT sql FROM sqlite_master WHERE name='deposits'").fetchone()[0]
        if "to_review" in sql:
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(deposits)")}
            with self._conn:
                for col in _COLUMNS:
                    if col not in cols:  # colonnes ajoutées par une version plus récente
                        self._conn.execute(f"ALTER TABLE deposits ADD COLUMN {col} TEXT")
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
                "SELECT * FROM deposits WHERE camera_id=? AND status IN ('confirmed','to_review','true_positive')",
                (camera_id,),
            ).fetchall()
        return [self._from_row(r) for r in rows]

    def older_than(self, cutoff: datetime) -> list[Deposit]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM deposits WHERE confirmed_at < ?", (_iso(cutoff),)).fetchall()
        return [self._from_row(r) for r in rows]

    def delete(self, deposit_id: int) -> None:
        with self._lock, self._conn:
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
