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
    """Initializes tables, runs migrations, and seeds default student account."""
    conn, db_type = get_db_connection()
    param = "%s" if db_type == "postgres" else "?"
    try:
        cur = conn.cursor()
        if db_type == "postgres":
            cur.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id SERIAL PRIMARY KEY,
                    student_id VARCHAR(7) UNIQUE NOT NULL,
                    full_name VARCHAR(150) NOT NULL,
                    "Fname" VARCHAR(30),
                    "Sname" VARCHAR(30),
                    "Lname" VARCHAR(30),
                    password_hash VARCHAR(255) NOT NULL,
                    major VARCHAR(150) NOT NULL DEFAULT 'الذكاء الاصطناعي',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            # Migrate existing Postgres table if new columns are missing
            for col_name, col_def in [
                ("student_id", "VARCHAR(7)"),
                ("Fname", "VARCHAR(30)"),
                ("Sname", "VARCHAR(30)"),
                ("Lname", "VARCHAR(30)"),
            ]:
                cur.execute(f'ALTER TABLE users ADD COLUMN IF NOT EXISTS "{col_name}" {col_def};')
            cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_student_id ON users(student_id);")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS user_passed_courses (
                    user_id INT NOT NULL,
                    course_id VARCHAR(20) NOT NULL,
                    passed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (user_id, course_id)
                );
            """)
        else:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT UNIQUE NOT NULL,
                    full_name TEXT NOT NULL,
                    Fname TEXT,
                    Sname TEXT,
                    Lname TEXT,
                    password_hash TEXT NOT NULL,
                    major TEXT NOT NULL DEFAULT 'الذكاء الاصطناعي',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            # Migrate existing SQLite table if new columns are missing
            cur.execute("PRAGMA table_info(users);")
            existing_cols = {row["name"] for row in cur.fetchall()}
            for col_name in ("student_id", "Fname", "Sname", "Lname"):
                if col_name not in existing_cols:
                    cur.execute(f"ALTER TABLE users ADD COLUMN {col_name} TEXT;")
            cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_student_id ON users(student_id);")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS user_passed_courses (
                    user_id INTEGER NOT NULL,
                    course_id TEXT NOT NULL,
                    passed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (user_id, course_id)
                );
            """)

        # Seed default student demo account if missing
        cur.execute(f"SELECT id FROM users WHERE student_id = {param}", ("0000000",))
        if not cur.fetchone():
            default_pwd = get_password_hash("123456")
            if db_type == "postgres":
                cur.execute(
                    f'INSERT INTO users (student_id, full_name, "Fname", "Sname", "Lname", password_hash, major) VALUES ({param}, {param}, {param}, {param}, {param}, {param}, {param})',
                    ("0000000", "طالب جامعي تجريبي", "طالب", "جامعي", "تجريبي", default_pwd, "الذكاء الاصطناعي")
                )
            else:
                cur.execute(
                    f"INSERT INTO users (student_id, full_name, Fname, Sname, Lname, password_hash, major) VALUES ({param}, {param}, {param}, {param}, {param}, {param}, {param})",
                    ("0000000", "طالب جامعي تجريبي", "طالب", "جامعي", "تجريبي", default_pwd, "الذكاء الاصطناعي")
                )
        conn.commit()
    finally:
        conn.close()


def register_user(student_id: str, fname: str, sname: str, lname: str,
                  password: str, major: str) -> Dict[str, Any]:
    """Inserts a new user with unique 7-digit student_id, split triple name, and secure password hash."""
    conn, db_type = get_db_connection()
    param = "%s" if db_type == "postgres" else "?"
    full_name = f"{fname} {sname} {lname}"
    try:
        cur = conn.cursor()
        cur.execute(
            f"SELECT id FROM users WHERE TRIM(student_id) = TRIM({param})",
            (student_id,)
        )
        if cur.fetchone():
            raise ValueError("الرقم الجامعي مسجل مسبقاً")

        pwd_hash = get_password_hash(password)
        if db_type == "postgres":
            cur.execute(
                f"""
                    INSERT INTO users (student_id, full_name, "Fname", "Sname", "Lname", password_hash, major)
                    VALUES ({param}, {param}, {param}, {param}, {param}, {param}, {param})
                    RETURNING id;
                """,
                (student_id, full_name, fname, sname, lname, pwd_hash, major)
            )
            user_id = cur.fetchone()["id"]
        else:
            cur.execute(
                f"""
                    INSERT INTO users (student_id, full_name, Fname, Sname, Lname, password_hash, major)
                    VALUES ({param}, {param}, {param}, {param}, {param}, {param}, {param});
                """,
                (student_id, full_name, fname, sname, lname, pwd_hash, major)
            )
            user_id = cur.lastrowid
        conn.commit()
        return {
            "user_id": user_id,
            "student_id": student_id,
            "Fname": fname,
            "Sname": sname,
            "Lname": lname,
            "full_name": full_name,
            "major": major,
        }
    except sqlite3.IntegrityError:
        raise ValueError("الرقم الجامعي مسجل مسبقاً")
    except Exception as e:
        if "unique" in str(e).lower() or "duplicate" in str(e).lower():
            raise ValueError("الرقم الجامعي مسجل مسبقاً")
        raise
    finally:
        conn.close()


def login_user(student_id: str, password: str) -> Optional[Dict[str, Any]]:
    """Validates credentials by student_id; returns user dict or None."""
    conn, db_type = get_db_connection()
    param = "%s" if db_type == "postgres" else "?"
    try:
        cur = conn.cursor()
        name_cols = '"Fname", "Sname", "Lname"' if db_type == "postgres" else "Fname, Sname, Lname"
        cur.execute(
            f"""
                SELECT id, student_id, full_name, {name_cols}, password_hash, major
                FROM users
                WHERE TRIM(student_id) = TRIM({param});
            """,
            (student_id,)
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
        name_cols = '"Fname", "Sname", "Lname"' if db_type == "postgres" else "Fname, Sname, Lname"
        cur.execute(
            f"SELECT id, student_id, full_name, {name_cols}, major, created_at FROM users WHERE id = {param}",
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


def get_user_passed_courses(user_id: int) -> list:
    """Returns a list of course_ids that the user has marked as passed."""
    conn, db_type = get_db_connection()
    param = "%s" if db_type == "postgres" else "?"
    try:
        cur = conn.cursor()
        cur.execute(
            f"SELECT course_id FROM user_passed_courses WHERE user_id = {param}",
            (user_id,)
        )
        return [row["course_id"] for row in cur.fetchall()]
    finally:
        conn.close()


def set_user_passed_course(user_id: int, course_id: str, passed: bool) -> list:
    """Marks or unmarks a course as passed for a user and returns updated list."""
    conn, db_type = get_db_connection()
    param = "%s" if db_type == "postgres" else "?"
    try:
        cur = conn.cursor()
        if passed:
            if db_type == "postgres":
                cur.execute(
                    f"""
                    INSERT INTO user_passed_courses (user_id, course_id)
                    VALUES ({param}, {param})
                    ON CONFLICT (user_id, course_id) DO NOTHING
                    """,
                    (user_id, course_id)
                )
            else:
                cur.execute(
                    f"INSERT OR IGNORE INTO user_passed_courses (user_id, course_id) VALUES ({param}, {param})",
                    (user_id, course_id)
                )
        else:
            cur.execute(
                f"DELETE FROM user_passed_courses WHERE user_id = {param} AND course_id = {param}",
                (user_id, course_id)
            )
        conn.commit()
        cur.execute(
            f"SELECT course_id FROM user_passed_courses WHERE user_id = {param}",
            (user_id,)
        )
        return [row["course_id"] for row in cur.fetchall()]
    finally:
        conn.close()


# Initialize database automatically
try:
    init_db()
except Exception as e:
    print(f"Warning: Database initialization failed on startup: {e}")
