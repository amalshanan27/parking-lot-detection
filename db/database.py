import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "parking.db"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


@contextmanager
def connect(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path=DB_PATH):
    with connect(db_path) as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS cameras (
            camera_id  TEXT PRIMARY KEY,
            name       TEXT,
            created_at TEXT
        );
        CREATE TABLE IF NOT EXISTS slots (
            slot_id      TEXT PRIMARY KEY,
            camera_id    TEXT NOT NULL,
            polygon_json TEXT NOT NULL,
            FOREIGN KEY (camera_id) REFERENCES cameras(camera_id)
        );
        CREATE TABLE IF NOT EXISTS slot_status (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            slot_id      TEXT NOT NULL,
            status       TEXT NOT NULL,
            vehicle_type TEXT,
            confidence   REAL,
            timestamp    TEXT NOT NULL,
            FOREIGN KEY (slot_id) REFERENCES slots(slot_id)
        );
        """)


def register_camera(camera_id, name=None, db_path=DB_PATH):
    with connect(db_path) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO cameras (camera_id, name, created_at) VALUES (?, ?, ?)",
            (camera_id, name or camera_id, now()),
        )


def has_slots(camera_id, db_path=DB_PATH):
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM slots WHERE camera_id = ?", (camera_id,)
        ).fetchone()
    return row["n"] > 0


def get_slots(camera_id, db_path=DB_PATH):
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT slot_id, polygon_json FROM slots WHERE camera_id = ? ORDER BY slot_id",
            (camera_id,),
        ).fetchall()
    return [{"slot_id": r["slot_id"], "polygon": json.loads(r["polygon_json"])} for r in rows]


def save_slots(camera_id, polygons, db_path=DB_PATH):
    """Store slots the first time a camera is seen. If the camera already has
    slots, nothing is overwritten and the stored ones are returned (stable IDs)."""
    register_camera(camera_id, db_path=db_path)
    if has_slots(camera_id, db_path):
        return get_slots(camera_id, db_path)

    def centre(poly):   # sort top-to-bottom, then left-to-right
        return (sum(p[1] for p in poly) / len(poly), sum(p[0] for p in poly) / len(poly))

    with connect(db_path) as conn:
        for n, poly in enumerate(sorted(polygons, key=centre), start=1):
            conn.execute(
                "INSERT INTO slots (slot_id, camera_id, polygon_json) VALUES (?, ?, ?)",
                (f"{camera_id}_S{n:03d}", camera_id, json.dumps(poly)),
            )
    return get_slots(camera_id, db_path)


def save_status(results, timestamp=None, db_path=DB_PATH):
    timestamp = timestamp or now()
    with connect(db_path) as conn:
        conn.executemany(
            "INSERT INTO slot_status (slot_id, status, vehicle_type, confidence, timestamp) "
            "VALUES (?, ?, ?, ?, ?)",
            [(r["slot_id"], r["status"], r["vehicle_type"], r["confidence"], timestamp)
             for r in results],
        )
    return timestamp


def get_latest_status(camera_id, db_path=DB_PATH):
    query = """
        SELECT s.slot_id, s.polygon_json,
               st.status, st.vehicle_type, st.confidence, st.timestamp
        FROM slots s
        LEFT JOIN slot_status st
               ON st.id = (SELECT MAX(id) FROM slot_status WHERE slot_id = s.slot_id)
        WHERE s.camera_id = ?
        ORDER BY s.slot_id
    """
    with connect(db_path) as conn:
        rows = conn.execute(query, (camera_id,)).fetchall()
    return [{
        "slot_id": r["slot_id"],
        "polygon": json.loads(r["polygon_json"]),
        "status": r["status"],
        "vehicle_type": r["vehicle_type"],
        "confidence": r["confidence"],
        "timestamp": r["timestamp"],
    } for r in rows]

def reset_camera(camera_id, db_path=DB_PATH):
    with connect(db_path) as conn:
        conn.execute(
            "DELETE FROM slot_status WHERE slot_id IN "
            "(SELECT slot_id FROM slots WHERE camera_id = ?)", (camera_id,))
        conn.execute("DELETE FROM slots WHERE camera_id = ?", (camera_id,))