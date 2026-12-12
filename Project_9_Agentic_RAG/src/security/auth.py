"""Authentication and authorization dependencies for FastAPI.

Authentication: users sign in with Streamlit's built-in login (st.login).
The UI sends a signed token (src/security/tokens.py) as a Bearer token.
Authorization / RBAC: roles and permissions are stored in PostgreSQL (rbac.py).
"""
import uuid
from dataclasses import dataclass
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.security.database import get_db
from src.security.models import User
from src.security.rbac import (
    assign_role,
    get_user_permissions,
    get_user_roles,
    initialize_database,
    user_has_permission,
)
from src.security.tokens import decode_access_token

bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class CurrentUser:
    id: str
    auth_sub: str
    email: Optional[str]
    display_name: Optional[str]
    is_active: bool


def verify_access_token(token: str) -> dict:
    try:
        return decode_access_token(token)
    except RuntimeError as exc:
        # Signing secret is not configured on the server.
        raise HTTPException(status_code=503, detail="Authentication is not configured on the server") from exc
    except Exception as exc:
        # Do not expose token details or cryptographic error internals to clients.
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def get_current_user(
    token: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> CurrentUser:
    if token is None or not token.credentials:
        raise HTTPException(status_code=401, detail="Bearer access token required", headers={"WWW-Authenticate": "Bearer"})
    claims = verify_access_token(token.credentials)
    auth_sub = claims["sub"]
    email = claims.get("email")
    display_name = claims.get("name")

    # The DB column keeps its original name (auth0_sub) so existing tables keep working.
    user = db.scalar(select(User).where(User.auth0_sub == auth_sub))
    if user is None:
        user = User(id=str(uuid.uuid4()), auth0_sub=auth_sub, email=email, display_name=display_name, is_active=True)
        db.add(user)
        try:
            db.commit()
            db.refresh(user)
        except IntegrityError:
            db.rollback()
            user = db.scalar(select(User).where(User.auth0_sub == auth_sub))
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

    # Every newly registered user gets the least-privileged role.
    if not get_user_roles(db, user.id):
        try:
            assign_role(db, user.id, "user")
        except ValueError:
            # Roles were not seeded (e.g. DB was unreachable at startup) - seed now and retry.
            db.rollback()
            initialize_database()
            assign_role(db, user.id, "user")

    return CurrentUser(id=user.id, auth_sub=user.auth0_sub, email=user.email, display_name=user.display_name, is_active=user.is_active)


def require_permission(permission_code: str):
    def dependency(current_user: CurrentUser = Depends(get_current_user), db: Session = Depends(get_db)) -> CurrentUser:
        if not user_has_permission(db, current_user.id, permission_code):
            raise HTTPException(status_code=403, detail="You do not have permission to perform this action")
        return current_user
    return dependency


def current_user_profile(current_user: CurrentUser, db: Session) -> dict:
    return {
        "id": current_user.id,
        "auth_sub": current_user.auth_sub,
        "email": current_user.email,
        "display_name": current_user.display_name,
        "roles": get_user_roles(db, current_user.id),
        "permissions": get_user_permissions(db, current_user.id),
    }
