"""Auth0 Authorization Code + PKCE login helper for the existing Streamlit UI.

Required Streamlit secrets (or environment variables):
AUTH0_DOMAIN, AUTH0_CLIENT_ID, AUTH0_CLIENT_SECRET, AUTH0_AUDIENCE,
AUTH0_REDIRECT_URI. The client secret stays on the Streamlit server.
"""
import base64
import hashlib
import hmac
import os
import secrets
import time
from urllib.parse import urlencode

import requests
import streamlit as st


def _setting(name: str) -> str:
    try:
        value = st.secrets.get(name) if name in st.secrets else os.getenv(name)
    except Exception:
        # No secrets.toml available; fall back to environment variables (.env)
        value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing Auth0 setting: {name}")
    return str(value).strip()


REQUIRED_AUTH0_SETTINGS = ("AUTH0_DOMAIN", "AUTH0_CLIENT_ID", "AUTH0_CLIENT_SECRET", "AUTH0_AUDIENCE", "AUTH0_REDIRECT_URI")


def _missing_settings() -> list:
    missing = []
    for name in REQUIRED_AUTH0_SETTINGS:
        try:
            value = st.secrets.get(name) if name in st.secrets else os.getenv(name)
        except Exception:
            # No secrets.toml at all (e.g. local run without .streamlit/secrets.toml)
            value = os.getenv(name)
        if not value:
            missing.append(name)
    return missing


def require_auth0_login() -> str:
    """Ensure a user is logged in and return an Auth0 API access token."""
    # Show a clear setup message instead of crashing when Auth0 is not configured.
    missing = _missing_settings()
    if missing:
        st.error("🔒 Authentication is not configured. Missing setting(s): " + ", ".join(missing))
        st.info("Add them in Streamlit Cloud → Manage app → Settings → Secrets "
                "(or in your local .env / .streamlit/secrets.toml), then reload the app.")
        st.stop()

    domain = _setting("AUTH0_DOMAIN").replace("https://", "").rstrip("/")
    client_id = _setting("AUTH0_CLIENT_ID")
    client_secret = _setting("AUTH0_CLIENT_SECRET")
    audience = _setting("AUTH0_AUDIENCE")
    redirect_uri = _setting("AUTH0_REDIRECT_URI")
    base_url = f"https://{domain}"

    # Refresh a token before expiry when Auth0 returned a refresh token.
    expires_at = st.session_state.get("auth0_expires_at", 0)
    access_token = st.session_state.get("auth0_access_token")
    if access_token and time.time() < expires_at:
        return access_token
    refresh_token = st.session_state.get("auth0_refresh_token")
    if refresh_token:
        refresh_response = requests.post(
            f"{base_url}/oauth/token",
            json={
                "grant_type": "refresh_token",
                "client_id": client_id,
                "client_secret": client_secret,
                "refresh_token": refresh_token,
            },
            timeout=15,
        )
        if refresh_response.ok:
            token_data = refresh_response.json()
            st.session_state["auth0_access_token"] = token_data["access_token"]
            st.session_state["auth0_expires_at"] = time.time() + int(token_data.get("expires_in", 3600)) - 60
            if token_data.get("refresh_token"):
                st.session_state["auth0_refresh_token"] = token_data["refresh_token"]
            return st.session_state["auth0_access_token"]
        st.session_state.pop("auth0_access_token", None)
        st.session_state.pop("auth0_refresh_token", None)

    # Handle Auth0's authorization-code callback.
    query = st.query_params
    code = query.get("code")
    returned_state = query.get("state")
    if code:
        expected_state = st.session_state.get("auth0_oauth_state", "")
        verifier = st.session_state.get("auth0_code_verifier", "")
        if not expected_state or not returned_state or not hmac.compare_digest(expected_state, returned_state):
            raise RuntimeError("Auth0 login state validation failed. Please restart login.")
        token_response = requests.post(
            f"{base_url}/oauth/token",
            json={
                "grant_type": "authorization_code",
                "client_id": client_id,
                "client_secret": client_secret,
                "code": code,
                "redirect_uri": redirect_uri,
                "code_verifier": verifier,
            },
            timeout=20,
        )
        if not token_response.ok:
            raise RuntimeError("Auth0 token exchange failed. Check Auth0 callback and token endpoint settings.")
        token_data = token_response.json()
        st.session_state["auth0_access_token"] = token_data["access_token"]
        st.session_state["auth0_expires_at"] = time.time() + int(token_data.get("expires_in", 3600)) - 60
        if token_data.get("refresh_token"):
            st.session_state["auth0_refresh_token"] = token_data["refresh_token"]
        st.session_state.pop("auth0_oauth_state", None)
        st.session_state.pop("auth0_code_verifier", None)
        st.query_params.clear()
        st.rerun()

    # Start Authorization Code Flow with PKCE (S256).
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    state = secrets.token_urlsafe(32)
    st.session_state["auth0_code_verifier"] = verifier
    st.session_state["auth0_oauth_state"] = state
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "scope": "openid profile email offline_access",
        "audience": audience,
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    authorization_url = f"{base_url}/authorize?{urlencode(params)}"
    st.title("Sign in to Agentic RAG")
    st.markdown(f'<a href="{authorization_url}" target="_self">Continue with Auth0</a>', unsafe_allow_html=True)
    st.stop()
    return ""  # Streamlit stops execution above.


def logout_url() -> str:
    domain = _setting("AUTH0_DOMAIN").replace("https://", "").rstrip("/")
    client_id = _setting("AUTH0_CLIENT_ID")
    return_to = _setting("AUTH0_REDIRECT_URI")
    return f"https://{domain}/v2/logout?{urlencode({'client_id': client_id, 'returnTo': return_to})}"


def render_logout_control() -> None:
    """Render a logout control in the Streamlit sidebar."""
    if st.button("Log out", use_container_width=True):
        target = logout_url()
        st.session_state.clear()
        st.markdown(f'<meta http-equiv="refresh" content="0;url={target}">', unsafe_allow_html=True)
        st.stop()
