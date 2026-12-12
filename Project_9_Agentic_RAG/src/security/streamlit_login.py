"""Streamlit built-in login (st.login / st.user / st.logout) for the Streamlit UI.

Required Streamlit secrets (OpenID Connect provider, e.g. Google):

    [auth]
    redirect_uri = "https://<your-app>.streamlit.app/oauth2callback"
    cookie_secret = "<long random string, at least 32 characters>"
    client_id = "<OAuth client ID>"
    client_secret = "<OAuth client secret>"
    server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
"""
import time

import streamlit as st

from src.security.tokens import TOKEN_TTL_SECONDS, create_access_token

REQUIRED_AUTH_SETTINGS = ("redirect_uri", "cookie_secret", "client_id", "client_secret", "server_metadata_url")


def _missing_auth_settings() -> list:
    try:
        auth_section = st.secrets.get("auth", {})
    except Exception:
        # No secrets.toml at all (e.g. local run without .streamlit/secrets.toml)
        auth_section = {}
    return [name for name in REQUIRED_AUTH_SETTINGS if not auth_section.get(name)]


def require_login() -> str:
    """Ensure a user is logged in and return a signed access token for the FastAPI backend."""
    missing = _missing_auth_settings()
    if missing:
        st.error("🔒 Login is not configured. Missing setting(s) in the [auth] section: " + ", ".join(missing))
        st.info("Add them in Streamlit Cloud → Manage app → Settings → Secrets "
                "(or in .streamlit/secrets.toml when running locally), then reload the app.")
        st.stop()

    if not st.user.is_logged_in:
        st.title("Sign in to Agentic RAG")
        st.write("Please sign in to continue.")
        st.button("Sign in with Google", on_click=st.login, type="primary")
        st.stop()

    subject = st.user.get("sub")
    if not subject:
        st.error("Login provider did not return a user ID. Please log out and sign in again.")
        st.button("Log out", on_click=st.logout)
        st.stop()

    # Prefix with the issuer so IDs from different providers can never collide.
    issuer = st.user.get("iss")
    subject = f"{issuer}|{subject}" if issuer else str(subject)

    # Reuse the token while it is valid; create a new one shortly before it expires.
    token = st.session_state.get("access_token")
    expires_at = st.session_state.get("access_token_expires_at", 0)
    if not token or time.time() > expires_at - 60 or st.session_state.get("access_token_sub") != subject:
        token = create_access_token(subject, st.user.get("email"), st.user.get("name"))
        st.session_state["access_token"] = token
        st.session_state["access_token_expires_at"] = time.time() + TOKEN_TTL_SECONDS
        st.session_state["access_token_sub"] = subject

    return token


def render_logout_control() -> None:
    """Render the signed-in user and a logout button in the Streamlit sidebar."""
    email = st.user.get("email") if st.user.is_logged_in else None
    if email:
        st.caption(f"👤 Signed in as {email}")
    if st.button("Log out", use_container_width=True):
        st.session_state.clear()
        st.logout()
