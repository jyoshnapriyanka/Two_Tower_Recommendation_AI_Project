
import sqlite3
import hashlib
import secrets
from pathlib import Path
from datetime import datetime

DB_PATH = Path("data/users.db")
DB_PATH.parent.mkdir(exist_ok=True)


def get_connection():
    return sqlite3.connect(DB_PATH)


def initialize_database():
    conn = get_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            model_user_id TEXT NOT NULL,
            created_at TEXT
        )
    """)

    conn.commit()
    conn.close()


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        salt.encode(),
        200000
    ).hex()


def register_user(name, email, password, model_user_id):

    conn = get_connection()

    salt = secrets.token_hex(16)
    password_hash = hash_password(password, salt)

    try:
        conn.execute("""
            INSERT INTO users
            (name, email, password_hash, salt,
             model_user_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            name,
            email.lower().strip(),
            password_hash,
            salt,
            model_user_id,
            datetime.now().isoformat()
        ))

        conn.commit()
        return True, "Account created successfully!"

    except sqlite3.IntegrityError:
        return False, "Email already registered!"

    finally:
        conn.close()


def login_user(email, password):

    conn = get_connection()

    user = conn.execute("""
        SELECT id, name, email, password_hash,
               salt, model_user_id
        FROM users
        WHERE email = ?
    """, (email.lower().strip(),)).fetchone()

    conn.close()

    if user is None:
        return None

    entered_hash = hash_password(password, user[4])

    if secrets.compare_digest(entered_hash, user[3]):
        return {
            "id": user[0],
            "name": user[1],
            "email": user[2],
            "model_user_id": user[5]
        }

    return None


initialize_database()

print("Authentication database initialized successfully!")
