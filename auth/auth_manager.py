"""auth/auth_manager.py — JWT authentication + RBAC."""
import jwt, uuid, time
from datetime import datetime, timedelta
from typing import Optional, Dict, List
from functools import wraps
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import API_CONFIG
from utils.logger import get_logger
log = get_logger(__name__)

SECRET_KEY    = API_CONFIG["secret_key"]
JWT_ALGORITHM = "HS256"
JWT_EXPIRY_H  = API_CONFIG["jwt_expiry_hours"]

PERMISSIONS: Dict[str, List[str]] = {
    "admin"  : ["predict","batch_predict","view_transactions","view_predictions",
                "view_metrics","train_model","manage_users","view_audit_log",
                "view_alerts","manage_alerts"],
    "analyst": ["predict","batch_predict","view_transactions","view_predictions",
                "view_metrics","view_alerts"],
    "viewer" : ["view_transactions","view_predictions","view_metrics","view_alerts"],
}

def create_token(user: Dict) -> str:
    now = datetime.utcnow()
    payload = {"sub": user["id"], "username": user["username"], "role": user["role"],
               "iat": now, "exp": now + timedelta(hours=JWT_EXPIRY_H),
               "jti": str(uuid.uuid4())}
    token = jwt.encode(payload, SECRET_KEY, algorithm=JWT_ALGORITHM)
    log.info(f"  Token issued for {user['username']} (role={user['role']})")
    return token

def verify_token(token: str) -> Optional[Dict]:
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        log.warning("Token expired"); return None
    except jwt.InvalidTokenError as e:
        log.warning(f"Invalid token: {e}"); return None

def extract_token_from_header(auth_header: str) -> Optional[str]:
    if not auth_header: return None
    parts = auth_header.split()
    return parts[1] if len(parts) == 2 and parts[0].lower() == "bearer" else None


class AuthManager:
    def __init__(self):
        from database.db_manager import get_db
        self.db = get_db()

    def login(self, username: str, password: str) -> Dict:
        user = self.db.authenticate_user(username, password)
        if user is None:
            self.db.log_event("login_failed", endpoint="/auth/login",
                              payload={"username": username})
            raise ValueError("Invalid username or password")
        token = create_token(user)
        self.db.log_event("login_success", user_id=user["id"], endpoint="/auth/login")
        return {"access_token": token, "token_type": "bearer",
                "expires_in": JWT_EXPIRY_H * 3600,
                "user": {"id": user["id"], "username": user["username"],
                         "email": user["email"], "role": user["role"]}}

    def register(self, username, email, password, role="analyst", requester_role="admin") -> Dict:
        if len(password) < 8:
            raise ValueError("Password must be at least 8 characters")
        if role == "admin" and requester_role != "admin":
            raise ValueError("Only admins can create admin accounts")
        if role not in PERMISSIONS:
            raise ValueError(f"Invalid role. Choose from: {list(PERMISSIONS)}")
        try:
            user_id = self.db.create_user(username, email, password, role)
        except Exception as e:
            if "UNIQUE" in str(e): raise ValueError("Username or email already exists")
            raise
        self.db.log_event("user_registered", endpoint="/auth/register",
                          payload={"username": username, "role": role})
        return {"message": f"User '{username}' created successfully", "user_id": user_id}

    def get_current_user(self, token: str) -> Optional[Dict]:
        payload = verify_token(token)
        return self.db.get_user(payload["sub"]) if payload else None

    def has_permission(self, role: str, permission: str) -> bool:
        return permission in PERMISSIONS.get(role, [])

    def list_users(self, requester_role: str) -> List[Dict]:
        if requester_role != "admin": raise PermissionError("Only admins can list users")
        return self.db.list_users()

    def change_password(self, user_id, old_password, new_password):
        user = self.db.get_user(user_id)
        if not user: raise ValueError("User not found")
        if self.db.authenticate_user(user["username"], old_password) is None:
            raise ValueError("Current password is incorrect")
        if len(new_password) < 8: raise ValueError("New password must be at least 8 characters")
        import secrets, hashlib
        salt = secrets.token_hex(32)
        pwd_hash = hashlib.pbkdf2_hmac("sha256", new_password.encode(),
                                        salt.encode(), iterations=260_000).hex()
        self.db._exec("UPDATE users SET password_hash=?, salt=? WHERE id=?",
                      (pwd_hash, salt, user_id))
        self.db.log_event("password_changed", user_id=user_id)


def require_auth(permission: str = None):
    def decorator(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            try:
                from flask import request, jsonify
            except ImportError:
                return f(None, *args, **kwargs)
            token = extract_token_from_header(request.headers.get("Authorization", ""))
            if not token:
                return jsonify({"error": "Missing authentication token"}), 401
            payload = verify_token(token)
            if payload is None:
                return jsonify({"error": "Invalid or expired token"}), 401
            if permission and permission not in PERMISSIONS.get(payload.get("role",""), []):
                return jsonify({"error": f"Permission denied: requires '{permission}'"}), 403
            current_user = {"id": payload["sub"], "username": payload["username"],
                            "role": payload["role"]}
            return f(current_user, *args, **kwargs)
        return wrapper
    return decorator


_auth_manager: Optional[AuthManager] = None

def get_auth() -> AuthManager:
    global _auth_manager
    if _auth_manager is None:
        _auth_manager = AuthManager()
    return _auth_manager


if __name__ == "__main__":
    auth = get_auth()
    result = auth.login("admin", "admin123")
    print("Login:", result["user"])
    print("Has train_model:", auth.has_permission("admin", "train_model"))
