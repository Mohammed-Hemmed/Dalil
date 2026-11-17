"""
UNIMATE - Database Management Module (SQL support)
Provides SQLite for local dev and PostgreSQL / MySQL for Render via DATABASE_URL.
All password handling uses Bcrypt with salted SHA-256 fallback via auth.py.
"""

import os
import sqlite3
from typing import Optional, Dict, Any

# Local imports
try:
    from auth import get_password_hash, verify_password
except ImportError:
    from .auth import get_password_hash, verify_password

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "unimate.db")
DATABASE_URL = os.environ.get("DATABASE_URL")


def get_db_connection():
    """
    Returns a tuple (conn, db_type).
    - If DATABASE_URL is set (e.g. PostgreSQL on Render), it connects using psycopg2.
    - Otherwise, falls back smoothly to SQLite for local development.
    """
    if DATABASE_URL and (DATABASE_URL.startswith("postgres://") or DATABASE_URL.startswith("postgresql://")):
        try:
            import psycopg2
            from psycopg2.extras import RealDictCursor
            url = DATABASE_URL
            if url.startswith("postgres://"):
                url = url.replace("postgres://", "postgresql://", 1)
            conn = psycopg2.connect(url, cursor_factory=RealDictCursor)
            return conn, "postgres"
        except Exception as e:
            print("Warning: Failed to connect to PostgreSQL, falling back to SQLite.", e)

    conn = sqlite3.connect(DB_PATH, timeout=30.0, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.row_factory = sqlite3.Row
    return conn, "sqlite"


def init_db():
    """Initializes tables and seeds default student account."""
    conn, db_type = get_db_connection()
    param = "%s" if db_type == "postgres" else "?"
    try:
        cur = conn.cursor()
        if db_type == "postgres":
            cur.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id SERIAL PRIMARY KEY,
                    username VARCHAR(100) UNIQUE NOT NULL,
                    full_name VARCHAR(150) NOT NULL,
                    password_hash VARCHAR(255) NOT NULL,
                    major VARCHAR(150) NOT NULL DEFAULT 'علوم الحاسب وتقنية المعلومات',
                    email VARCHAR(150),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
        else:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    full_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    major TEXT NOT NULL DEFAULT 'علوم الحاسب وتقنية المعلومات',
                    email TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

        # Seed default student demo account if missing
        cur.execute(f"SELECT id FROM users WHERE LOWER(username) = {param}", ("student",))
        if not cur.fetchone():
            default_pwd = get_password_hash("123456")
            cur.execute(
                f"INSERT INTO users (username, full_name, password_hash, major, email) VALUES ({param}, {param}, {param}, {param}, {param})",
                ("student", "طالب جامعي", default_pwd, "علوم الحاسب وتقنية المعلومات", "student@university.edu.sa")
            )
        conn.commit()
    finally:
        conn.close()


def register_user(username: str, full_name: str, password: str,
                  major: str, email: Optional[str]) -> Dict[str, Any]:
    """Inserts a new user with secure password hash."""
    conn, db_type = get_db_connection()
    param = "%s" if db_type == "postgres" else "?"
    try:
        cur = conn.cursor()
        cur.execute(
            f"SELECT id FROM users WHERE LOWER(TRIM(username)) = LOWER(TRIM({param}))",
            (username,)
        )
        if cur.fetchone():
            raise ValueError("اسم المستخدم مسجل مسبقاً، اختر اسماً آخر")

        pwd_hash = get_password_hash(password)
        if db_type == "postgres":
            cur.execute(
                f"""
                    INSERT INTO users (username, full_name, password_hash, major, email)
                    VALUES ({param}, {param}, {param}, {param}, {param})
                    RETURNING id;
                """,
                (username, full_name, pwd_hash, major, email)
            )
            user_id = cur.fetchone()["id"]
        else:
            cur.execute(
                f"""
                    INSERT INTO users (username, full_name, password_hash, major, email)
                    VALUES ({param}, {param}, {param}, {param}, {param});
                """,
                (username, full_name, pwd_hash, major, email)
            )
            user_id = cur.lastrowid
        conn.commit()
        return {
            "user_id": user_id,
            "username": username,
            "full_name": full_name,
            "major": major,
            "email": email,
        }
    finally:
        conn.close()


def login_user(username: str, password: str) -> Optional[Dict[str, Any]]:
    """Validates credentials; returns user dict or None."""
    conn, db_type = get_db_connection()
    param = "%s" if db_type == "postgres" else "?"
    try:
        cur = conn.cursor()
        cur.execute(
            f"""
                SELECT id, username, full_name, password_hash, major, email
                FROM users WHERE LOWER(TRIM(username)) = LOWER(TRIM({param}));
            """,
            (username,)
        )
        row = cur.fetchone()
        if not row:
            return None
        user = dict(row)
        if not verify_password(password, user["password_hash"]):
            return None
        user.pop("password_hash", None)
        return user
    finally:
        conn.close()


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    """Fetches user data by ID."""
    conn, db_type = get_db_connection()
    param = "%s" if db_type == "postgres" else "?"
    try:
        cur = conn.cursor()
        cur.execute(
            f"SELECT id, username, full_name, major, email, created_at FROM users WHERE id = {param}",
            (user_id,)
        )
        row = cur.fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def update_user_major(user_id: int, new_major: str) -> bool:
    """Updates the user's university major."""
    conn, db_type = get_db_connection()
    param = "%s" if db_type == "postgres" else "?"
    try:
        cur = conn.cursor()
        cur.execute(
            f"UPDATE users SET major = {param} WHERE id = {param}",
            (new_major, user_id)
        )
        conn.commit()
        return True
    finally:
        conn.close()


# Initialize database automatically
try:
    init_db()
except Exception as e:
    print(f"Warning: Database initialization failed on startup: {e}")

