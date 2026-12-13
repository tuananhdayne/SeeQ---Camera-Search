#!/usr/bin/env python3
"""Create the fixed demo account and the environment-configured admin.

This is an explicit, idempotent operator command. It is intentionally not
called from application startup: running it resets the passwords and unlocks
the two managed accounts.
"""

import hashlib
import logging
import os
import secrets
import sqlite3
import sys
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import get_settings  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("seed_demo")


def _scrypt_digest(password: str, salt: bytes, version: int = 2) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1 if version == 1 else 5)


def seed_demo_users(admin_password: str):
    """Create or reset the fixed demo account and configured admin account."""
    admin_email = os.environ.get("ADMIN_EMAIL", "").strip().lower()
    if not admin_email or "@" not in admin_email:
        raise ValueError("ADMIN_EMAIL must be set to a valid email address")
    if not admin_password:
        raise ValueError("ADMIN_PASSWORD must be set")

    settings = get_settings()
    data_root = Path(settings.search_data_root).resolve()
    db_path = data_root / "access.sqlite3"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Secure file creation: enforce umask 0o077 and open with 0o600 to prevent world-readable exposure
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    old_umask = os.umask(0o077) if hasattr(os, "umask") else None
    try:
        fd = os.open(db_path, flags, 0o600)
        try:
            if hasattr(os, "fchmod"):
                os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
    finally:
        if old_umask is not None:
            os.umask(old_umask)

    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=10000")
    with conn:
        conn.executescript("""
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
        """)

        accounts = [
            {
                "email": "demo@camsearch.vn",
                "name": "Người Dùng Demo (Operator)",
                "password": "Demo@2026",
                "role": "staff",
                "phone": "0987654321",
                "hometown": "Hà Nội",
                "birth_date": "1995-01-01",
            },
            {
                "email": admin_email,
                "name": "Quản Trị Viên (Admin)",
                "password": admin_password,
                "role": "admin",
                "phone": "0912345678",
                "hometown": "TP. Hồ Chí Minh",
                "birth_date": "1990-05-15",
            },
        ]

        for acc in accounts:
            existing = conn.execute("SELECT id FROM users WHERE email=?", (acc["email"],)).fetchone()
            if existing:
                logger.info("Tài khoản '%s' đã tồn tại; reset mật khẩu và mở khóa.", acc["email"])
                salt = secrets.token_bytes(16)
                p_hash = _scrypt_digest(acc["password"], salt, 2)
                conn.execute(
                    """UPDATE users SET salt=?, password_hash=?, password_version=2,
                       failed_attempts=0, locked_until=0, is_active=1 WHERE email=?""",
                    (salt, p_hash, acc["email"]),
                )
            else:
                user_id = secrets.token_hex(16)
                salt = secrets.token_bytes(16)
                p_hash = _scrypt_digest(acc["password"], salt, 2)
                conn.execute(
                    """INSERT INTO users(id, email, name, role, salt, password_hash, password_version, phone, hometown, birth_date)
                       VALUES(?, ?, ?, ?, ?, ?, 2, ?, ?, ?)""",
                    (user_id, acc["email"], acc["name"], acc["role"], salt, p_hash, acc["phone"], acc["hometown"], acc["birth_date"]),
                )
                logger.info("Đã tạo tài khoản: %s (vai trò: %s)", acc["email"], acc["role"])

    conn.close()


def print_summary():
    settings = get_settings()
    data_root = Path(settings.search_data_root).resolve()
    logger.info("======================================================")
    logger.info("CamSearch account seeding hoàn tất.")
    logger.info("Vị trí Database SQLite: %s", data_root / "access.sqlite3")
    logger.info("Tài khoản Demo dành cho người xem:")
    logger.info("   - Email:    demo@camsearch.vn")
    logger.info("   - Mật khẩu: Demo@2026")
    logger.info("Tài khoản Quản trị:")
    logger.info("   - Email:    %s", os.environ["ADMIN_EMAIL"].strip().lower())
    logger.info("   - Mật khẩu: lấy từ ADMIN_PASSWORD (không in ra log)")
    logger.info("======================================================")


if __name__ == "__main__":
    admin_pw = os.environ.get("ADMIN_PASSWORD", "")
    try:
        seed_demo_users(admin_pw)
    except ValueError as exc:
        raise SystemExit(f"Không thể seed tài khoản: {exc}") from exc
    print_summary()
