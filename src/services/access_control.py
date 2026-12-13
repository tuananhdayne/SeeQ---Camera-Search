"""Local account, session, and sensitive-access request storage."""

import getpass
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import stat
import sys
import time
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from fastapi import HTTPException, Request

from src.config import get_settings

COOKIE_NAME = "camsearch_session"
SESSION_SECONDS = 12 * 60 * 60
_RATE_WINDOW_SECONDS = 5 * 60
_CLIP_LEASE_SECONDS = 330


class AccessStore:
    def __init__(self, data_root: Path):
        root = Path(data_root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "access.sqlite3"
        flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(self.path, flags, 0o600)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise RuntimeError("Access database must be a regular file")
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
        with self._db() as db:
            db.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY, email TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('staff', 'admin')),
                    salt BLOB NOT NULL, password_hash BLOB NOT NULL,
                    password_version INTEGER NOT NULL DEFAULT 2 CHECK(password_version IN (1, 2)),
                    failed_attempts INTEGER NOT NULL DEFAULT 0, locked_until INTEGER NOT NULL DEFAULT 0,
                    is_active INTEGER NOT NULL DEFAULT 1 CHECK(is_active IN (0, 1)),
                    phone TEXT NOT NULL DEFAULT '', hometown TEXT NOT NULL DEFAULT '', birth_date TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id),
                    csrf TEXT NOT NULL, expires_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS access_requests (
                    id TEXT PRIMARY KEY, requester_id TEXT NOT NULL REFERENCES users(id),
                    camera_id TEXT NOT NULL, asset_id TEXT NOT NULL,
                    start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL,
                    reason TEXT NOT NULL, case_reference TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected','revoked')),
                    created_at INTEGER NOT NULL, decided_by TEXT REFERENCES users(id),
                    decided_at INTEGER, decision_reason TEXT, expires_at INTEGER
                );
                CREATE INDEX IF NOT EXISTS idx_requests_owner ON access_requests(requester_id, created_at DESC);
                CREATE TABLE IF NOT EXISTS media_access_log (
                    request_id TEXT NOT NULL, viewer_id TEXT NOT NULL, accessed_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS request_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT NOT NULL,
                    actor_id TEXT NOT NULL, action TEXT NOT NULL, reason TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS login_attempts (
                    key TEXT PRIMARY KEY, window_start INTEGER NOT NULL, attempts INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS clip_jobs (
                    id TEXT PRIMARY KEY, user_id TEXT NOT NULL,
                    started_at INTEGER NOT NULL, expires_at INTEGER NOT NULL, active INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS camera_playback (
                    user_id TEXT NOT NULL, camera_id TEXT NOT NULL,
                    asset_id TEXT NOT NULL, seconds REAL NOT NULL, updated_at REAL NOT NULL,
                    PRIMARY KEY(user_id, camera_id)
                );
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id),
                    title TEXT NOT NULL, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS chat_sessions_user_updated ON chat_sessions(user_id, updated_at DESC);
                CREATE TABLE IF NOT EXISTS chat_turns (
                    id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
                    message TEXT NOT NULL, camera_ids TEXT NOT NULL, time_range TEXT NOT NULL,
                    response TEXT NOT NULL, created_at INTEGER NOT NULL
                );
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(users)")}
            for column, declaration in (
                ("password_version", "INTEGER NOT NULL DEFAULT 1 CHECK(password_version IN (1, 2))"),
                ("is_active", "INTEGER NOT NULL DEFAULT 1 CHECK(is_active IN (0, 1))"),
                ("phone", "TEXT NOT NULL DEFAULT ''"),
                ("hometown", "TEXT NOT NULL DEFAULT ''"),
                ("birth_date", "TEXT NOT NULL DEFAULT ''"),
            ):
                if column not in columns:
                    db.execute(f"ALTER TABLE users ADD COLUMN {column} {declaration}")

    @staticmethod
    def _clean_staff_profile(phone: str, hometown: str, birth_date: str) -> tuple[str, str, str]:
        phone, hometown, birth_date = phone.strip(), hometown.strip(), birth_date.strip()
        if phone and (
            not re.fullmatch(r"\+?[0-9()\s.-]{7,32}", phone)
            or sum(character.isdigit() for character in phone) < 7
        ):
            raise ValueError("invalid_account")
        if len(hometown) > 120:
            raise ValueError("invalid_account")
        if birth_date:
            try:
                parsed_date = date.fromisoformat(birth_date)
            except ValueError as exc:
                raise ValueError("invalid_account") from exc
            if parsed_date.isoformat() != birth_date or parsed_date > date.today():
                raise ValueError("invalid_account")
        return phone, hometown, birth_date

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=10000")
        try:
            with db:
                yield db
        finally:
            db.close()

    def camera_playback(self, user_id: str) -> dict[str, dict]:
        with self._db() as db:
            rows = db.execute(
                "SELECT camera_id, asset_id, seconds, updated_at FROM camera_playback WHERE user_id=?",
                (user_id,),
            ).fetchall()
        return {row["camera_id"]: dict(row) for row in rows}

    def save_camera_playback(self, user_id: str, camera_id: str, asset_id: str, seconds: float) -> dict:
        updated_at = time.time()
        with self._db() as db:
            db.execute(
                """INSERT INTO camera_playback(user_id,camera_id,asset_id,seconds,updated_at)
                   VALUES(?,?,?,?,?) ON CONFLICT(user_id,camera_id) DO UPDATE SET
                   asset_id=excluded.asset_id,seconds=excluded.seconds,updated_at=excluded.updated_at""",
                (user_id, camera_id, asset_id, seconds, updated_at),
            )
        return {"playback_asset_id": asset_id, "playback_seconds": seconds, "playback_updated_at": updated_at}

    def delete_camera_playback(self, camera_id: str, retained_asset_ids: list[str] | None = None) -> None:
        with self._db() as db:
            if retained_asset_ids:
                placeholders = ",".join("?" for _ in retained_asset_ids)
                db.execute(
                    f"DELETE FROM camera_playback WHERE camera_id=? AND asset_id NOT IN ({placeholders})",
                    (camera_id, *retained_asset_ids),
                )
            else:
                db.execute("DELETE FROM camera_playback WHERE camera_id=?", (camera_id,))

    def list_chat_sessions(self, user_id: str) -> list[dict]:
        # shortcut: unpaged history is fine for small accounts; paginate when histories become large.
        with self._db() as db:
            rows = db.execute(
                "SELECT id,title,created_at,updated_at FROM chat_sessions WHERE user_id=? ORDER BY updated_at DESC,id DESC",
                (user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_chat_session(self, user_id: str, session_id: str) -> dict | None:
        with self._db() as db:
            session = db.execute(
                "SELECT id,title,created_at,updated_at FROM chat_sessions WHERE id=? AND user_id=?",
                (session_id, user_id),
            ).fetchone()
            if session is None:
                return None
            turns = db.execute(
                "SELECT message,camera_ids,time_range,response,created_at FROM chat_turns WHERE session_id=? ORDER BY id",
                (session_id,),
            ).fetchall()
        return {**dict(session), "turns": [
            {"message": row["message"], "camera_ids": json.loads(row["camera_ids"]),
             "time_range": json.loads(row["time_range"]), "response": json.loads(row["response"]),
             "created_at": row["created_at"]}
            for row in turns
        ]}

    def save_chat_turn(
        self, user_id: str, session_id: str | None, message: str,
        camera_ids: list[str] | None, time_range: dict | None, response: dict,
    ) -> str:
        now = int(time.time())
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            if session_id is None:
                session_id = secrets.token_hex(16)
                db.execute(
                    "INSERT INTO chat_sessions(id,user_id,title,created_at,updated_at) VALUES(?,?,?,?,?)",
                    (session_id, user_id, message.strip()[:80], now, now),
                )
            elif db.execute(
                "SELECT 1 FROM chat_sessions WHERE id=? AND user_id=?", (session_id, user_id)
            ).fetchone() is None:
                raise LookupError("chat_session_not_found")
            db.execute(
                "INSERT INTO chat_turns(session_id,message,camera_ids,time_range,response,created_at) VALUES(?,?,?,?,?,?)",
                (session_id, message, json.dumps(camera_ids), json.dumps(time_range),
                 json.dumps(response, ensure_ascii=False), now),
            )
            db.execute("UPDATE chat_sessions SET updated_at=? WHERE id=?", (now, session_id))
        return session_id

    @staticmethod
    def _digest(password: str, salt: bytes, version: int = 2) -> bytes:
        return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1 if version == 1 else 5)

    def allow_login_attempt(self, email: str, client_host: str) -> bool:
        """Bound password hashing across workers, including attempts for unknown accounts."""
        now = int(time.time())
        keys = (
            ("ip:" + hashlib.sha256(client_host.encode()).hexdigest(), 60),
            ("email:" + hashlib.sha256(email.strip().lower().encode()).hexdigest(), 10),
        )
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM login_attempts WHERE window_start<=?", (now - _RATE_WINDOW_SECONDS,))
            for key, limit in keys:
                row = db.execute("SELECT attempts FROM login_attempts WHERE key=?", (key,)).fetchone()
                if row is not None and row["attempts"] >= limit:
                    return False
            for key, _ in keys:
                db.execute("""INSERT INTO login_attempts(key,window_start,attempts) VALUES(?,?,1)
                    ON CONFLICT(key) DO UPDATE SET attempts=attempts+1""", (key, now))
        return True

    def reserve_clip(self, user_id: str) -> tuple[str | None, str | None]:
        """Limit expensive clip encodes across backend processes."""
        now = int(time.time())
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM clip_jobs WHERE started_at<=? AND (active=0 OR expires_at<=?)",
                       (now - _RATE_WINDOW_SECONDS, now))
            db.execute("UPDATE clip_jobs SET active=0 WHERE active=1 AND expires_at<=?", (now,))
            active = db.execute("SELECT COUNT(*) FROM clip_jobs WHERE active=1").fetchone()[0]
            if active >= 2:
                return None, "clip_worker_busy"
            own_active = db.execute("SELECT COUNT(*) FROM clip_jobs WHERE active=1 AND user_id=?", (user_id,)).fetchone()[0]
            recent = db.execute("SELECT COUNT(*) FROM clip_jobs WHERE user_id=? AND started_at>?",
                                (user_id, now - _RATE_WINDOW_SECONDS)).fetchone()[0]
            if own_active or recent >= 3:
                return None, "clip_rate_limited"
            job_id = secrets.token_hex(16)
            db.execute("INSERT INTO clip_jobs(id,user_id,started_at,expires_at,active) VALUES(?,?,?,?,1)",
                       (job_id, user_id, now, now + _CLIP_LEASE_SECONDS))
        return job_id, None

    def finish_clip(self, job_id: str) -> None:
        with self._db() as db:
            db.execute("UPDATE clip_jobs SET active=0 WHERE id=?", (job_id,))

    def create_user(
        self, email: str, name: str, password: str, role: str = "staff", *,
        phone: str = "", hometown: str = "", birth_date: str = "",
    ) -> dict:
        email = email.strip().lower()
        name = name.strip()
        if role not in {"staff", "admin"} or len(name) < 2 or len(name) > 60 or len(password) < 12 or len(password) > 128:
            raise ValueError("invalid_account")
        if len(email) > 254 or "@" not in email or email.startswith("@") or email.endswith("@"):
            raise ValueError("invalid_account")
        phone, hometown, birth_date = self._clean_staff_profile(phone, hometown, birth_date)
        user_id, salt = secrets.token_hex(16), secrets.token_bytes(16)
        with self._db() as db:
            db.execute("""INSERT INTO users(id,email,name,role,salt,password_hash,password_version,phone,hometown,birth_date)
                VALUES(?,?,?,?,?,?,?,?,?,?)""",
                       (user_id, email, name, role, salt, self._digest(password, salt), 2, phone, hometown, birth_date))
            db.commit()
        return {
            "id": user_id, "email": email, "name": name, "role": role, "is_active": True,
            "phone": phone, "hometown": hometown, "birth_date": birth_date,
        }

    def list_staff(self) -> list[dict]:
        with self._db() as db:
            rows = db.execute("""SELECT id,email,name,role,is_active,phone,hometown,birth_date FROM users
                WHERE role='staff' ORDER BY is_active DESC,name COLLATE NOCASE,email""").fetchall()
        return [{**dict(row), "is_active": bool(row["is_active"])} for row in rows]

    def update_staff(
        self,
        user_id: str,
        *,
        name: str | None = None,
        email: str | None = None,
        is_active: bool | None = None,
        password: str | None = None,
        phone: str | None = None,
        hometown: str | None = None,
        birth_date: str | None = None,
    ) -> dict | None:
        if name is not None:
            name = name.strip()
            if not 2 <= len(name) <= 60:
                raise ValueError("invalid_account")
        if email is not None:
            email = email.strip().lower()
            if len(email) > 254 or "@" not in email or email.startswith("@") or email.endswith("@"):
                raise ValueError("invalid_account")
        if password is not None and not 12 <= len(password) <= 128:
            raise ValueError("invalid_account")
        if phone is not None or hometown is not None or birth_date is not None:
            cleaned = self._clean_staff_profile(phone or "", hometown or "", birth_date or "")
            phone = cleaned[0] if phone is not None else None
            hometown = cleaned[1] if hometown is not None else None
            birth_date = cleaned[2] if birth_date is not None else None
        if all(value is None for value in (name, email, is_active, password, phone, hometown, birth_date)):
            raise ValueError("empty_account_update")

        fields: list[str] = []
        values: list[object] = []
        if name is not None:
            fields.append("name=?")
            values.append(name)
        if email is not None:
            fields.append("email=?")
            values.append(email)
        if is_active is not None:
            fields.append("is_active=?")
            values.append(int(is_active))
        if password is not None:
            salt = secrets.token_bytes(16)
            fields.extend(["salt=?", "password_hash=?", "password_version=2"])
            values.extend([salt, self._digest(password, salt)])
        for assignment, value in (("phone=?", phone), ("hometown=?", hometown), ("birth_date=?", birth_date)):
            if value is not None:
                fields.append(assignment)
                values.append(value)
        if is_active is not None or password is not None:
            fields.extend(["failed_attempts=0", "locked_until=0"])

        with self._db() as db:
            exists = db.execute("SELECT 1 FROM users WHERE id=? AND role='staff'", (user_id,)).fetchone()
            if exists is None:
                return None
            db.execute(f"UPDATE users SET {', '.join(fields)} WHERE id=? AND role='staff'", (*values, user_id))
            if is_active is False or password is not None:
                db.execute("DELETE FROM sessions WHERE user_id=?", (user_id,))
            row = db.execute("SELECT id,email,name,role,is_active,phone,hometown,birth_date FROM users WHERE id=?", (user_id,)).fetchone()
        return {**dict(row), "is_active": bool(row["is_active"])}

    def login(self, email: str, password: str, expected_role: str) -> tuple[dict, str, str]:
        now = int(time.time())
        with self._db() as db:
            row = db.execute("SELECT * FROM users WHERE email=?", (email.strip().lower(),)).fetchone()
            # Keep failure cost similar when an email does not exist.
            version = row["password_version"] if row else 2
            digest = self._digest(password, row["salt"] if row else b"\0" * 16, version)
            if row is None or not row["is_active"] or row["locked_until"] > now or not hmac.compare_digest(digest, row["password_hash"]):
                if row is not None and row["is_active"] and row["locked_until"] <= now:
                    db.execute("""UPDATE users SET failed_attempts=failed_attempts+1,
                        locked_until=CASE WHEN failed_attempts+1>=8 THEN ? ELSE locked_until END
                        WHERE id=?""", (now + 600, row["id"]))
                    db.commit()
                raise ValueError("invalid_credentials")
            if row["role"] != expected_role:
                raise ValueError("invalid_credentials")
            stronger_hash = self._digest(password, row["salt"]) if version == 1 else digest
            updated = db.execute("""UPDATE users SET failed_attempts=0,locked_until=0,
                password_hash=?,password_version=2
                WHERE id=? AND salt=? AND password_hash=? AND password_version=?
                  AND is_active=1 AND locked_until<=? AND role=?""",
                (stronger_hash, row["id"], row["salt"], row["password_hash"], version, now, expected_role))
            if updated.rowcount != 1:
                raise ValueError("invalid_credentials")
            token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
            db.execute("INSERT INTO sessions(token_hash,user_id,csrf,expires_at) VALUES(?,?,?,?)",
                       (hashlib.sha256(token.encode()).hexdigest(), row["id"], csrf, now + SESSION_SECONDS))
            db.execute("DELETE FROM sessions WHERE expires_at<=?", (now,))
            return ({"id": row["id"], "email": row["email"], "name": row["name"], "role": row["role"]}, token, csrf)

    def session(self, token: str | None) -> tuple[dict, str] | None:
        if not token:
            return None
        with self._db() as db:
            row = db.execute("""SELECT u.id,u.email,u.name,u.role,s.csrf FROM sessions s
                JOIN users u ON u.id=s.user_id WHERE s.token_hash=? AND s.expires_at>? AND u.is_active=1""",
                (hashlib.sha256(token.encode()).hexdigest(), int(time.time()))).fetchone()
        if row is None:
            return None
        return ({"id": row["id"], "email": row["email"], "name": row["name"], "role": row["role"]}, row["csrf"])

    def logout(self, token: str | None) -> None:
        if token:
            with self._db() as db:
                db.execute("DELETE FROM sessions WHERE token_hash=?", (hashlib.sha256(token.encode()).hexdigest(),))
                db.commit()

    @staticmethod
    def _request(row: sqlite3.Row) -> dict:
        item = dict(row)
        if item["status"] == "approved" and item["expires_at"] is not None and item["expires_at"] <= int(time.time()):
            item["status"] = "expired"
        return item

    def create_request(self, user_id: str, camera_id: str, asset_id: str, start_ms: int, end_ms: int,
                       reason: str, case_reference: str) -> dict:
        item_id, now = secrets.token_hex(16), int(time.time())
        with self._db() as db:
            # Serialize the check and insert across threads/processes. A retry after a
            # lost response must return the same pending request instead of duplicating it.
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("""SELECT * FROM access_requests
                WHERE requester_id=? AND camera_id=? AND asset_id=? AND start_ms=? AND end_ms=?
                AND reason=? AND case_reference=? AND status='pending'""",
                (user_id, camera_id, asset_id, start_ms, end_ms, reason, case_reference)).fetchone()
            if existing is not None:
                return self._request(existing)
            db.execute("""INSERT INTO access_requests
                (id,requester_id,camera_id,asset_id,start_ms,end_ms,reason,case_reference,status,created_at)
                VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (item_id, user_id, camera_id, asset_id, start_ms, end_ms, reason, case_reference, "pending", now))
            db.commit()
            return self._request(db.execute("SELECT * FROM access_requests WHERE id=?", (item_id,)).fetchone())

    def list_requests(self, user: dict) -> list[dict]:
        with self._db() as db:
            if user["role"] == "admin":
                rows = db.execute("""SELECT r.*,u.name AS requester_name,u.email AS requester_email
                    FROM access_requests r JOIN users u ON u.id=r.requester_id
                    WHERE r.status='pending' OR r.id IN (
                        SELECT id FROM access_requests WHERE status<>'pending' ORDER BY created_at DESC,rowid DESC LIMIT 300
                    )
                    ORDER BY (r.status='pending') DESC,r.created_at DESC,r.rowid DESC""").fetchall()
            else:
                rows = db.execute("""SELECT * FROM access_requests WHERE requester_id=? AND (
                    status='pending' OR id IN (
                        SELECT id FROM access_requests WHERE requester_id=? AND status<>'pending'
                        ORDER BY created_at DESC,rowid DESC LIMIT 100
                    )) ORDER BY (status='pending') DESC,created_at DESC,rowid DESC""",
                                  (user["id"], user["id"])).fetchall()
        return [self._request(row) for row in rows]

    def get_request(self, request_id: str, user: dict) -> dict | None:
        with self._db() as db:
            row = db.execute("SELECT * FROM access_requests WHERE id=?", (request_id,)).fetchone()
        if row is None or (user["role"] != "admin" and row["requester_id"] != user["id"]):
            return None
        return self._request(row)

    def decide(self, request_id: str, admin_id: str, decision: str, reason: str, hours: int) -> dict | None:
        now = int(time.time())
        with self._db() as db:
            cursor = db.execute("""UPDATE access_requests SET status=?,decided_by=?,decided_at=?,
                decision_reason=?,expires_at=? WHERE id=? AND status='pending' AND requester_id<>?""",
                (decision, admin_id, now, reason, now + hours * 3600 if decision == "approved" else None,
                 request_id, admin_id))
            if cursor.rowcount != 1:
                return None
            db.execute("INSERT INTO request_events(request_id,actor_id,action,reason,created_at) VALUES(?,?,?,?,?)",
                       (request_id, admin_id, decision, reason, now))
            return self._request(db.execute("SELECT * FROM access_requests WHERE id=?", (request_id,)).fetchone())

    def revoke(self, request_id: str, admin_id: str, reason: str) -> dict | None:
        now = int(time.time())
        with self._db() as db:
            cursor = db.execute("""UPDATE access_requests SET status='revoked',decided_by=?,decided_at=?,
                decision_reason=? WHERE id=? AND status='approved'""",
                (admin_id, now, reason, request_id))
            if cursor.rowcount != 1:
                return None
            db.execute("INSERT INTO request_events(request_id,actor_id,action,reason,created_at) VALUES(?,?,?,?,?)",
                       (request_id, admin_id, "revoked", reason, now))
            return self._request(db.execute("SELECT * FROM access_requests WHERE id=?", (request_id,)).fetchone())

    def request_history(self, request_id: str) -> list[dict]:
        with self._db() as db:
            rows = db.execute("""SELECT e.actor_id,u.name AS actor_name,e.action,e.reason,e.created_at
                FROM request_events e JOIN users u ON u.id=e.actor_id
                WHERE e.request_id=? ORDER BY e.id""", (request_id,)).fetchall()
        return [dict(row) for row in rows]

    def record_media_access(self, request_id: str, viewer_id: str) -> None:
        with self._db() as db:
            db.execute("INSERT INTO media_access_log(request_id,viewer_id,accessed_at) VALUES(?,?,?)",
                       (request_id, viewer_id, int(time.time())))


def get_store(request: Request) -> AccessStore:
    root = Path(getattr(request.app.state, "search_data_root", get_settings().search_data_root)).resolve()
    store = getattr(request.app.state, "access_store", None)
    if store is None or store.path.parent != root:
        store = AccessStore(root)
        request.app.state.access_store = store
    return store


def require_user(request: Request) -> dict:
    session = get_store(request).session(request.cookies.get(COOKIE_NAME))
    if session is None:
        raise HTTPException(401, detail="authentication_required")
    user, csrf = session
    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        supplied = request.headers.get("X-CSRF-Token", "")
        if not hmac.compare_digest(supplied, csrf):
            raise HTTPException(403, detail="csrf_invalid")
    request.state.user = user
    return user


def require_admin(request: Request) -> dict:
    user = require_user(request)
    if user["role"] != "admin":
        raise HTTPException(403, detail="forbidden")
    return user


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in {"create-admin", "create-staff"}:
        raise SystemExit("Usage: python -m src.services.access_control create-admin|create-staff EMAIL")
    role = "admin" if sys.argv[1] == "create-admin" else "staff"
    password = getpass.getpass(f"New {role} password (12+ characters): ")
    try:
        AccessStore(get_settings().search_data_root).create_user(
            sys.argv[2], "Quản trị SEEQ" if role == "admin" else "Nhân viên SEEQ", password, role
        )
    except (ValueError, sqlite3.IntegrityError) as exc:
        raise SystemExit(f"Cannot create account: {exc}") from exc
    print(f"{role.capitalize()} account created.")


if __name__ == "__main__":
    main()
