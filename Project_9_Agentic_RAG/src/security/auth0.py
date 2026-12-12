"""Auth0 JWT verification and authenticated-user dependencies for FastAPI."""
import os
import uuid
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import PyJWKClient
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.security.database import get_db
from src.security.models import User, UserRole, Role
from src.security.rbac import assign_role, get_user_permissions, get_user_roles, user_has_permission

def _config(name: str, default: str = "") -> str:
    """Read a setting from environment variables, falling back to Streamlit secrets (Streamlit Cloud)."""
    value = os.getenv(name, "")
    if not value:
        try:
            import streamlit as st
            value = st.secrets.get(name, "")
        except Exception:
            value = ""
    return str(value or default).strip()


AUTH0_DOMAIN = _config("AUTH0_DOMAIN").replace("https://", "").rstrip("/")
AUTH0_AUDIENCE = _config("AUTH0_AUDIENCE")
AUTH0_ISSUER = f"https://{AUTH0_DOMAIN}/" if AUTH0_DOMAIN else ""
JWKS_URL = f"https://{AUTH0_DOMAIN}/.well-known/jwks.json" if AUTH0_DOMAIN else ""
bearer_scheme = HTTPBearer(auto_error=False)

EMAIL_CLAIM = _config("AUTH0_EMAIL_CLAIM", "https://agentic-rag.example.com/email")
NAME_CLAIM = _config("AUTH0_NAME_CLAIM", "https://agentic-rag.example.com/name")


@lru_cache(maxsize=1)
def get_jwks_client() -> PyJWKClient:
    if not AUTH0_DOMAIN:
        raise RuntimeError("AUTH0_DOMAIN is not configured")
    return PyJWKClient(JWKS_URL, cache_keys=True, lifespan=3600)


@dataclass(frozen=True)
class CurrentUser:
    id: str
    auth0_sub: str
    email: Optional[str]
    display_name: Optional[str]
    is_active: bool


def verify_access_token(token: str) -> dict:
    if not AUTH0_DOMAIN or not AUTH0_AUDIENCE:
        raise HTTPException(status_code=503, detail="Auth0 API configuration is missing")
    try:
        signing_key = get_jwks_client().get_signing_key_from_jwt(token)
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            audience=AUTH0_AUDIENCE,
            issuer=AUTH0_ISSUER,
            options={"require": ["exp", "iat", "sub", "iss", "aud"]},
            leeway=30,
        )
        if not isinstance(claims.get("sub"), str) or not claims["sub"]:
            raise jwt.InvalidTokenError("Missing subject")
        return claims
    except Exception as exc:
        # Do not expose token details or cryptographic error internals to clients.
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired access token", headers={"WWW-Authenticate": "Bearer"}) from exc


def get_current_user(
    token: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> CurrentUser:
    # HTTPBearer returns an HTTPAuthorizationCredentials object.
    if token is None or not token.credentials:
        raise HTTPException(status_code=401, detail="Bearer access token required", headers={"WWW-Authenticate": "Bearer"})
    claims = verify_access_token(token.credentials)
    auth0_sub = claims["sub"]
    email = claims.get(EMAIL_CLAIM) or claims.get("email")
    display_name = claims.get(NAME_CLAIM) or claims.get("name")

    user = db.scalar(select(User).where(User.auth0_sub == auth0_sub))
    if user is None:
        user = User(id=str(uuid.uuid4()), auth0_sub=auth0_sub, email=email, display_name=display_name, is_active=True)
        db.add(user)
        try:
            db.commit()
            db.refresh(user)
        except IntegrityError:
            db.rollback()
            user = db.scalar(select(User).where(User.auth0_sub == auth0_sub))
    else:
        changed = False
        if email and user.email != email:
            user.email = email
            changed = True
        if display_name and user.display_name != display_name:
            user.display_name = display_name
            changed = True
        if changed:
            db.commit()

    if user is None or not user.is_active:
        raise HTTPException(status_code=403, detail="User account is disabled")

    # Every newly registered Auth0 identity gets the least-privileged role.
    if not get_user_roles(db, user.id):
        assign_role(db, user.id, "user")

    return CurrentUser(id=user.id, auth0_sub=user.auth0_sub, email=user.email, display_name=user.display_name, is_active=user.is_active)


def require_permission(permission_code: str):
    def dependency(current_user: CurrentUser = Depends(get_current_user), db: Session = Depends(get_db)) -> CurrentUser:
        if not user_has_permission(db, current_user.id, permission_code):
            raise HTTPException(status_code=403, detail="You do not have permission to perform this action")
        return current_user
    return dependency


def current_user_profile(current_user: CurrentUser, db: Session) -> dict:
    return {
        "id": current_user.id,
        "auth0_sub": current_user.auth0_sub,
        "email": current_user.email,
        "display_name": current_user.display_name,
        "roles": get_user_roles(db, current_user.id),
        "permissions": get_user_permissions(db, current_user.id),
    }
