"""Promote an already-registered application user to admin.
Run: python -m src.security.promote_admin user@example.com
"""
import sys
from sqlalchemy import select
from src.security.database import SessionLocal
from src.security.models import User
from src.security.rbac import assign_role


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m src.security.promote_admin <email>")
    email = sys.argv[1].strip().lower()
    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.email == email))
        if user is None:
            raise SystemExit("User not found. The user must sign in once before promotion.")
        assign_role(db, user.id, "admin")
        print(f"Promoted {email} (user_id={user.id}) to admin.")


if __name__ == "__main__":
    main()
