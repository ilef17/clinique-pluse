"""Stockage SQLite : comptes (patients / médecins) et consultations.

Le chemin peut être changé avec la variable d'environnement CLINIQUE_DB (défaut : storage/clinique.db).
Toutes les fonctions sont de simples fonctions Python (sans Streamlit) pour être testables seules.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRIORITE = {"urgent": 3, "eleve": 2, "modere": 1, "faible": 0}


def con() -> sqlite3.Connection:
    path = Path(os.environ.get("CLINIQUE_DB", ROOT / "storage" / "clinique.db"))
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    c.execute(
        """CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'patient' CHECK (role IN ('patient','medecin')),
            specialite TEXT NOT NULL DEFAULT '', pw_hash TEXT NOT NULL, created_at REAL NOT NULL,
            failed INTEGER NOT NULL DEFAULT 0, locked_until REAL NOT NULL DEFAULT 0)"""
    )
    c.execute(
        """CREATE TABLE IF NOT EXISTS consultations (
            id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            domain TEXT NOT NULL, created_at REAL NOT NULL, answers TEXT NOT NULL, transcript TEXT NOT NULL DEFAULT '[]',
            result TEXT NOT NULL, level TEXT NOT NULL, score REAL, shared INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'nouveau', doctor_id INTEGER REFERENCES users(id), doctor_note TEXT NOT NULL DEFAULT '',
            reviewed_at REAL)"""
    )
    c.execute("CREATE INDEX IF NOT EXISTS idx_consult_patient ON consultations(patient_id, created_at DESC)")
    return c


# ----------------------------------------------------------------------------- consultations
def save_consultation(patient_id: int, domain: str, answers: dict, transcript: list, result_json: str, level: str, score, shared: bool) -> int:
    with con() as c:
        cur = c.execute(
            "INSERT INTO consultations (patient_id, domain, created_at, answers, transcript, result, level, score, shared) VALUES (?,?,?,?,?,?,?,?,?)",
            (patient_id, domain, time.time(), json.dumps(answers, ensure_ascii=False, default=float), json.dumps(transcript, ensure_ascii=False),
             result_json, level, score, int(shared)),
        )
        return cur.lastrowid


def _row(r) -> dict:
    d = dict(r)
    d["answers"] = json.loads(d["answers"])
    d["transcript"] = json.loads(d["transcript"])
    return d


def patient_consultations(patient_id: int) -> list[dict]:
    with con() as c:
        rows = c.execute("SELECT * FROM consultations WHERE patient_id = ? ORDER BY created_at DESC", (patient_id,)).fetchall()
    return [_row(r) for r in rows]


def get_consultation(cid: int) -> dict | None:
    with con() as c:
        r = c.execute(
            "SELECT c.*, u.name AS patient_name, u.email AS patient_email, d.name AS doctor_name FROM consultations c "
            "JOIN users u ON u.id = c.patient_id LEFT JOIN users d ON d.id = c.doctor_id WHERE c.id = ?", (cid,)).fetchone()
    return _row(r) if r else None


def shared_consultations(status: str | None = None, domain: str | None = None) -> list[dict]:
    q = ("SELECT c.id, c.patient_id, c.domain, c.created_at, c.level, c.score, c.status, c.doctor_note, c.reviewed_at, u.name AS patient_name, d.name AS doctor_name "
         "FROM consultations c JOIN users u ON u.id = c.patient_id LEFT JOIN users d ON d.id = c.doctor_id WHERE c.shared = 1")
    args: list = []
    if status:
        q += " AND c.status = ?"
        args.append(status)
    if domain:
        q += " AND c.domain = ?"
        args.append(domain)
    with con() as c:
        rows = [dict(r) for r in c.execute(q, args).fetchall()]
    rows.sort(key=lambda r: (r["status"] != "nouveau", -PRIORITE.get(r["level"], 0), -r["created_at"]))
    return rows


def set_shared(cid: int, patient_id: int, shared: bool) -> None:
    with con() as c:
        c.execute("UPDATE consultations SET shared = ? WHERE id = ? AND patient_id = ?", (int(shared), cid, patient_id))


def delete_consultation(cid: int, patient_id: int) -> None:
    with con() as c:
        c.execute("DELETE FROM consultations WHERE id = ? AND patient_id = ?", (cid, patient_id))


def review(cid: int, doctor_id: int, note: str, status: str = "vu") -> None:
    with con() as c:
        c.execute("UPDATE consultations SET doctor_id = ?, doctor_note = ?, status = ?, reviewed_at = ? WHERE id = ? AND shared = 1",
                  (doctor_id, note.strip(), status, time.time(), cid))


def stats() -> dict:
    with con() as c:
        tot = c.execute("SELECT COUNT(*) FROM consultations WHERE shared = 1").fetchone()[0]
        new = c.execute("SELECT COUNT(*) FROM consultations WHERE shared = 1 AND status = 'nouveau'").fetchone()[0]
        urg = c.execute("SELECT COUNT(*) FROM consultations WHERE shared = 1 AND status = 'nouveau' AND level = 'urgent'").fetchone()[0]
        pats = c.execute("SELECT COUNT(DISTINCT patient_id) FROM consultations WHERE shared = 1").fetchone()[0]
        by_dom = [dict(r) for r in c.execute("SELECT domain, COUNT(*) n FROM consultations WHERE shared = 1 GROUP BY domain").fetchall()]
        by_lvl = [dict(r) for r in c.execute("SELECT level, COUNT(*) n FROM consultations WHERE shared = 1 GROUP BY level").fetchall()]
        per_day = [dict(r) for r in c.execute(
            "SELECT date(created_at,'unixepoch') d, COUNT(*) n FROM consultations WHERE shared = 1 AND created_at > ? GROUP BY d ORDER BY d", (time.time() - 30 * 86400,)).fetchall()]
    return {"total": tot, "nouveaux": new, "urgents": urg, "patients": pats, "par_domaine": by_dom, "par_niveau": by_lvl, "par_jour": per_day}


def patients_overview() -> list[dict]:
    with con() as c:
        rows = c.execute(
            "SELECT u.id, u.name, u.email, COUNT(c.id) n, MAX(c.created_at) last, MAX(CASE c.level WHEN 'urgent' THEN 3 WHEN 'eleve' THEN 2 WHEN 'modere' THEN 1 ELSE 0 END) worst "
            "FROM users u JOIN consultations c ON c.patient_id = u.id AND c.shared = 1 WHERE u.role = 'patient' GROUP BY u.id ORDER BY worst DESC, last DESC").fetchall()
    return [dict(r) for r in rows]


def patient_shared(patient_id: int) -> list[dict]:
    with con() as c:
        rows = c.execute("SELECT * FROM consultations WHERE patient_id = ? AND shared = 1 ORDER BY created_at DESC", (patient_id,)).fetchall()
    return [_row(r) for r in rows]
