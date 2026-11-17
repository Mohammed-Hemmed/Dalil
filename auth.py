"""
UNIMATE - Modern Authentication Utilities
Supports:
* Bcrypt (via passlib) with built-in hashlib fallback
* JWT (via python-jose) with built-in HMAC-SHA256 fallback
Guarantees the server NEVER crashes even if external auth packages are not yet installed.
"""

import os
import sys
import json
import base64
import hmac
import hashlib
from datetime import datetime, timedelta
from typing import Optional, Dict, Any

# -------------------------------------------------
# Configuration
# -------------------------------------------------
SECRET_KEY = os.getenv("JWT_SECRET", "unimate-modern-super-secret-key-2025")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))

# Try passlib, fallback to hashlib with salt
try:
    from passlib.context import CryptContext
    pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
    HAS_PASSLIB = True
except ImportError:
    HAS_PASSLIB = False

# Try python-jose, fallback to standard library HMAC-SHA256
try:
    from jose import JWTError, jwt
    HAS_JOSE = True
except ImportError:
    HAS_JOSE = False


def get_password_hash(password: str) -> str:
    """Hash password using Bcrypt, or salted SHA-256 fallback."""
    if HAS_PASSLIB:
        try:
            return pwd_context.hash(password)
        except Exception:
            pass
    salt = "unimate_modern_salt_"
    return "sha256$" + hashlib.sha256((salt + password).encode("utf-8")).hexdigest()


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify password against Bcrypt or salted SHA-256 fallback."""
    if not hashed_password:
        return False
    if hashed_password.startswith("sha256$"):
        salt = "unimate_modern_salt_"
        expected = "sha256$" + hashlib.sha256((salt + plain_password).encode("utf-8")).hexdigest()
        return hmac.compare_digest(expected, hashed_password)
    if HAS_PASSLIB:
        try:
            return pwd_context.verify(plain_password, hashed_password)
        except Exception:
            pass
    # Legacy un-prefixed sha256 check
    salt_legacy = "unimate_salt_2025"
    legacy_hash = hashlib.sha256((plain_password + salt_legacy).encode("utf-8")).hexdigest()
    return hmac.compare_digest(legacy_hash, hashed_password)


def _b64_url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("utf-8").rstrip("=")


def _b64_url_decode(data: str) -> bytes:
    padding = "=" * (4 - (len(data) % 4))
    return base64.urlsafe_b64decode(data + padding)


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Create JWT with standard claims."""
    to_encode = data.copy()
    expire = datetime.utcnow() + (expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    to_encode.update({
        "exp": int(expire.timestamp()),
        "iat": int(datetime.utcnow().timestamp())
    })

    if HAS_JOSE:
        try:
            return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
        except Exception:
            pass

    # Standard library fallback JWT implementation
    header = {"alg": "HS256", "typ": "JWT"}
    header_b64 = _b64_url_encode(json.dumps(header).encode("utf-8"))
    payload_b64 = _b64_url_encode(json.dumps(to_encode).encode("utf-8"))
    signature = hmac.new(
        SECRET_KEY.encode("utf-8"),
        f"{header_b64}.{payload_b64}".encode("utf-8"),
        hashlib.sha256
    ).digest()
    sig_b64 = _b64_url_encode(signature)
    return f"{header_b64}.{payload_b64}.{sig_b64}"


def decode_access_token(token: str) -> Optional[Dict[str, Any]]:
    """Decode and validate JWT."""
    if not token:
        return None

    if HAS_JOSE:
        try:
            return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        except Exception:
            pass

    # Standard library fallback decoding
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        header_b64, payload_b64, sig_b64 = parts
        expected_sig = hmac.new(
            SECRET_KEY.encode("utf-8"),
            f"{header_b64}.{payload_b64}".encode("utf-8"),
            hashlib.sha256
        ).digest()
        actual_sig = _b64_url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, actual_sig):
            return None

        payload = json.loads(_b64_url_decode(payload_b64).decode("utf-8"))
        # Check expiration
        exp = payload.get("exp")
        if exp and datetime.utcnow().timestamp() > exp:
            return None
        return payload
    except Exception:
        return None
