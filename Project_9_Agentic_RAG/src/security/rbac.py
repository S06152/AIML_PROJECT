"""RBAC seeding and permission checks. PostgreSQL is the source of truth."""
import uuid
from sqlalchemy import select
from sqlalchemy.orm import Session
from src.security.database import Base, engine
from src.security.models import Permission, Role, RolePermission, UserRole

PERMISSIONS = {
    "documents:upload": "Upload and index documents",
    "documents:query": "Run RAG queries",
    "workspaces:read": "Read an authorized workspace",
    "workspaces:manage": "Manage workspaces",
    "users:manage": "Manage users and assign roles",
}
ROLE_PERMISSIONS = {
    "user": {"documents:upload", "documents:query", "workspaces:read"},
    "admin": set(PERMISSIONS),
}


def initialize_database() -> None:
    # create_all is convenient for first local startup. Use Alembic migrations
    # for controlled production schema changes.
    Base.metadata.create_all(bind=engine)
    with Session(engine) as db:
        permission_rows = {}
        for code, description in PERMISSIONS.items():
            row = db.scalar(select(Permission).where(Permission.code == code))
            if row is None:
                row = Permission(id=str(uuid.uuid4()), code=code, description=description)
                db.add(row)
            permission_rows[code] = row
        role_rows = {}
        for name in ROLE_PERMISSIONS:
            row = db.scalar(select(Role).where(Role.name == name))
            if row is None:
                row = Role(id=str(uuid.uuid4()), name=name, description=f"{name.title()} role")
                db.add(row)
            role_rows[name] = row
        db.flush()
        for role_name, permission_codes in ROLE_PERMISSIONS.items():
            role = role_rows[role_name]
            existing = {rp.permission.code for rp in role.role_permissions}
            for code in permission_codes - existing:
                db.add(RolePermission(id=str(uuid.uuid4()), role_id=role.id, permission_id=permission_rows[code].id))
        db.commit()


def assign_role(db: Session, user_id: str, role_name: str) -> None:
    role = db.scalar(select(Role).where(Role.name == role_name))
    if role is None:
        raise ValueError(f"Unknown role: {role_name}")
    existing = db.scalar(select(UserRole).where(UserRole.user_id == user_id, UserRole.role_id == role.id))
    if existing is None:
        db.add(UserRole(id=str(uuid.uuid4()), user_id=user_id, role_id=role.id))
        db.commit()


def user_has_permission(db: Session, user_id: str, permission_code: str) -> bool:
    stmt = (
        select(Permission.id)
        .join(RolePermission, RolePermission.permission_id == Permission.id)
        .join(UserRole, UserRole.role_id == RolePermission.role_id)
        .where(UserRole.user_id == user_id, Permission.code == permission_code)
    )
    return db.scalar(stmt) is not None


def get_user_roles(db: Session, user_id: str) -> list[str]:
    stmt = select(Role.name).join(UserRole, UserRole.role_id == Role.id).where(UserRole.user_id == user_id)
    return list(db.scalars(stmt).all())


def get_user_permissions(db: Session, user_id: str) -> list[str]:
    stmt = (
        select(Permission.code)
        .join(RolePermission, RolePermission.permission_id == Permission.id)
        .join(UserRole, UserRole.role_id == RolePermission.role_id)
        .where(UserRole.user_id == user_id)
    )
    return sorted(set(db.scalars(stmt).all()))
