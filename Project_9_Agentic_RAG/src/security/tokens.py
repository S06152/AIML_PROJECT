"""Signed access tokens passed from the Streamlit UI to the FastAPI backend.

Streamlit's built-in login (st.login) identifies the user in the UI. The UI then
creates a short-lived HS256 token with the user's identity, signed with a server
secret. The FastAPI backend verifies this token before applying RBAC.

Signing secret (first one found is used):
    1. APP_AUTH_SECRET   (environment variable or top-level Streamlit secret)
    2. [auth] cookie_secret from Streamlit secrets (the same secret st.login uses)
"""
import os
import time

import jwt

TOKEN_ISSUER = "agentic-rag-streamlit"
TOKEN_AUDIENCE = "agentic-rag-api"
TOKEN_TTL_SECONDS = 15 * 60
MIN_SECRET_LENGTH = 32


def _read_setting(name: str) -> str:
    """Read a setting from environment variables, falling back to top-level Streamlit secrets."""
    value = os.getenv(name, "")
    if not value:
        try:
            import streamlit as st
            value = st.secrets.get(name, "")
        except Exception:
            value = ""
    return str(value or "").strip()


def get_signing_secret() -> str:
    secret = _read_setting("APP_AUTH_SECRET")
    if not secret:
        try:
            import streamlit as st
            secret = str(st.secrets["auth"]["cookie_secret"]).strip()
        except Exception:
            secret = ""
    if len(secret) < MIN_SECRET_LENGTH:
        raise RuntimeError(
            f"Token signing secret is missing or shorter than {MIN_SECRET_LENGTH} characters. "
            "Set [auth] cookie_secret (or APP_AUTH_SECRET) in Streamlit secrets."
        )
    return secret


def create_access_token(subject: str, email: str = None, name: str = None) -> str:
    """Create a short-lived token for the logged-in Streamlit user."""
    now = int(time.time())
    claims = {
        "sub": subject,
        "email": email,
        "name": name,
        "iss": TOKEN_ISSUER,
        "aud": TOKEN_AUDIENCE,
        "iat": now,
        "exp": now + TOKEN_TTL_SECONDS,
    }
    return jwt.encode(claims, get_signing_secret(), algorithm="HS256")


def decode_access_token(token: str) -> dict:
    """Verify signature, issuer, audience and expiry. Raises jwt.InvalidTokenError if invalid."""
    claims = jwt.decode(
        token,
        get_signing_secret(),
        algorithms=["HS256"],
        audience=TOKEN_AUDIENCE,
        issuer=TOKEN_ISSUER,
        options={"require": ["exp", "iat", "sub", "iss", "aud"]},
        leeway=30,
    )
    if not isinstance(claims.get("sub"), str) or not claims["sub"]:
        raise jwt.InvalidTokenError("Missing subject")
    return claims
