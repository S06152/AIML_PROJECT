"""Workspace ownership checks. Client-provided workspace IDs are never trusted."""
import uuid
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session
from src.security.auth0 import CurrentUser
from src.security.models import Workspace, WorkspaceMember


def ensure_workspace_for_upload(db: Session, workspace_id: str, user: CurrentUser) -> None:
    workspace = db.get(Workspace, workspace_id)
    if workspace is None:
        workspace = Workspace(id=workspace_id, owner_id=user.id, name="My workspace")
        db.add(workspace)
        db.flush()
        db.add(WorkspaceMember(id=str(uuid.uuid4()), workspace_id=workspace_id, user_id=user.id, member_role="owner"))
        db.commit()
        return

    membership = db.scalar(select(WorkspaceMember).where(
        WorkspaceMember.workspace_id == workspace_id,
        WorkspaceMember.user_id == user.id,
    ))
    if membership is None or membership.member_role not in {"owner", "editor"}:
        raise HTTPException(status_code=403, detail="You cannot upload documents to this workspace")


def require_workspace_query_access(db: Session, workspace_id: str, user: CurrentUser) -> None:
    workspace = db.get(Workspace, workspace_id)
    if workspace is None:
        raise HTTPException(status_code=404, detail="Workspace not found")
    membership = db.scalar(select(WorkspaceMember).where(
        WorkspaceMember.workspace_id == workspace_id,
        WorkspaceMember.user_id == user.id,
    ))
    if membership is None or membership.member_role not in {"owner", "editor", "viewer"}:
        raise HTTPException(status_code=403, detail="You cannot access this workspace")
