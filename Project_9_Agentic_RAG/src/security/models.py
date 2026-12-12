"""Database models for users, RBAC and workspace-level access."""
from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, ForeignKey, String, UniqueConstraint
from sqlalchemy.orm import relationship
from src.security.database import Base


def utcnow():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "app_users"
    id = Column(String(36), primary_key=True)
    auth0_sub = Column(String(255), nullable=False, unique=True, index=True)
    email = Column(String(320), nullable=True, index=True)
    display_name = Column(String(255), nullable=True)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)
    user_roles = relationship("UserRole", back_populates="user", cascade="all, delete-orphan")


class Role(Base):
    __tablename__ = "rbac_roles"
    id = Column(String(36), primary_key=True)
    name = Column(String(80), nullable=False, unique=True)
    description = Column(String(255), nullable=True)
    user_roles = relationship("UserRole", back_populates="role", cascade="all, delete-orphan")
    role_permissions = relationship("RolePermission", back_populates="role", cascade="all, delete-orphan")


class Permission(Base):
    __tablename__ = "rbac_permissions"
    id = Column(String(36), primary_key=True)
    code = Column(String(120), nullable=False, unique=True)
    description = Column(String(255), nullable=True)
    role_permissions = relationship("RolePermission", back_populates="permission", cascade="all, delete-orphan")


class UserRole(Base):
    __tablename__ = "user_roles"
    __table_args__ = (UniqueConstraint("user_id", "role_id", name="uq_user_role"),)
    id = Column(String(36), primary_key=True)
    user_id = Column(String(36), ForeignKey("app_users.id", ondelete="CASCADE"), nullable=False, index=True)
    role_id = Column(String(36), ForeignKey("rbac_roles.id", ondelete="CASCADE"), nullable=False, index=True)
    user = relationship("User", back_populates="user_roles")
    role = relationship("Role", back_populates="user_roles")


class RolePermission(Base):
    __tablename__ = "role_permissions"
    __table_args__ = (UniqueConstraint("role_id", "permission_id", name="uq_role_permission"),)
    id = Column(String(36), primary_key=True)
    role_id = Column(String(36), ForeignKey("rbac_roles.id", ondelete="CASCADE"), nullable=False, index=True)
    permission_id = Column(String(36), ForeignKey("rbac_permissions.id", ondelete="CASCADE"), nullable=False, index=True)
    role = relationship("Role", back_populates="role_permissions")
    permission = relationship("Permission", back_populates="role_permissions")


class Workspace(Base):
    __tablename__ = "workspaces"
    id = Column(String(128), primary_key=True)
    owner_id = Column(String(36), ForeignKey("app_users.id", ondelete="CASCADE"), nullable=False, index=True)
    name = Column(String(255), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)


class WorkspaceMember(Base):
    __tablename__ = "workspace_members"
    __table_args__ = (UniqueConstraint("workspace_id", "user_id", name="uq_workspace_member"),)
    id = Column(String(36), primary_key=True)
    workspace_id = Column(String(128), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False, index=True)
    user_id = Column(String(36), ForeignKey("app_users.id", ondelete="CASCADE"), nullable=False, index=True)
    # owner: upload/query/manage; editor: upload/query; viewer: query only
    member_role = Column(String(30), nullable=False, default="owner")
    created_at = Column(DateTime(timezone=True), nullable=False, default=utcnow)
