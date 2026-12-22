"""Local authentication, password hashing, RBAC and signed sessions."""

from __future__ import annotations

import argparse
import base64
import getpass
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USERS_PATH = ROOT / ".local-data" / "users.json"
SECRET_PATH = ROOT / ".local-data" / "web_secret.key"
ROLE_LEVEL = {"student": 1, "editor": 2, "admin": 3}
ALLOWED_ROLES = set(ROLE_LEVEL)
USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,64}$")
PBKDF2_ITERATIONS = 120_000
SESSION_TTL_SECONDS = 8 * 60 * 60


class AuthError(ValueError):
    """Raised for invalid user/session input."""


def read_password(prompt: str, *, visible: bool = False) -> str:
    """Read a password without echoing it, with a visible-input fallback.

    Some terminals (IDE consoles, redirected stdin, minimal Windows shells)
    cannot provide hidden input. In that case we must not leave the user with
    a prompt that silently accepts nothing: fall back to visible input and
    explain why.
    """
    if visible:
        return input(prompt)
    if not sys.stdin.isatty():
        print(
            "Внимание: терминал не поддерживает скрытый ввод; "
            "пароль будет виден при наборе.",
            file=sys.stderr,
        )
        return input(prompt)
    try:
        print(
            "Символы пароля не отображаются — это нормально.",
            file=sys.stderr,
        )
        return getpass.getpass(prompt)
    except (EOFError, OSError) as exc:
        print(
            f"Скрытый ввод недоступен ({exc}); "
            "пароль будет виден при наборе.",
            file=sys.stderr,
        )
        return input(prompt)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _b64encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _b64decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def hash_password(password: str, *, salt: bytes | None = None) -> str:
    if not isinstance(password, str) or len(password) < 8:
        raise AuthError("Пароль должен содержать не менее 8 символов.")
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    )
    return (
        f"pbkdf2_sha256${PBKDF2_ITERATIONS}$"
        f"{_b64encode(salt)}${_b64encode(digest)}"
    )


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iterations, salt_b64, digest_b64 = stored.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        salt = _b64decode(salt_b64)
        expected = _b64decode(digest_b64)
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, int(iterations)
        )
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def _resolve_users_path(path: str | Path | None) -> Path:
    return Path(path) if path else USERS_PATH


def load_users(path: str | Path | None = None) -> list[dict]:
    users_path = _resolve_users_path(path)
    if not users_path.is_file():
        return []
    try:
        data = json.loads(users_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AuthError(f"Could not read users file {users_path}: {exc}") from exc
    users = data.get("users", []) if isinstance(data, dict) else []
    return [user for user in users if isinstance(user, dict)]


def save_users(users: list[dict], path: str | Path | None = None) -> Path:
    users_path = _resolve_users_path(path)
    users_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": 1, "users": users}
    temporary = users_path.with_name(users_path.name + ".tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, users_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return users_path


def safe_user(user: dict) -> dict:
    return {
        "username": user.get("username", ""),
        "display_name": user.get("display_name", "") or user.get("username", ""),
        "role": user.get("role", "student"),
        "created_at": user.get("created_at", ""),
    }


def list_users(path: str | Path | None = None) -> list[dict]:
    return [safe_user(user) for user in load_users(path)]


def create_user(
    username: str,
    password: str,
    role: str,
    *,
    display_name: str = "",
    path: str | Path | None = None,
) -> dict:
    username = (username or "").strip()
    if not USERNAME_RE.match(username):
        raise AuthError(
            "Логин: 3–64 символа, только латинские буквы, цифры, точка, дефис и _."
        )
    if role not in ALLOWED_ROLES:
        raise AuthError(f"Неизвестная роль: {role!r}.")
    users = load_users(path)
    if any(user.get("username") == username for user in users):
        raise AuthError(f"Пользователь уже существует: {username}")
    user = {
        "username": username,
        "display_name": (display_name or username).strip(),
        "role": role,
        "password_hash": hash_password(password),
        "created_at": _utc_now(),
    }
    users.append(user)
    save_users(users, path)
    return safe_user(user)


def set_password(
    username: str, password: str, path: str | Path | None = None
) -> dict:
    users = load_users(path)
    for user in users:
        if user.get("username") == username:
            user["password_hash"] = hash_password(password)
            save_users(users, path)
            return safe_user(user)
    raise AuthError(f"Пользователь не найден: {username}")


def delete_user(username: str, path: str | Path | None = None) -> None:
    users = load_users(path)
    remaining = [user for user in users if user.get("username") != username]
    if len(remaining) == len(users):
        raise AuthError(f"Пользователь не найден: {username}")
    save_users(remaining, path)


def authenticate(
    username: str, password: str, path: str | Path | None = None
) -> dict | None:
    for user in load_users(path):
        if user.get("username") == username and verify_password(
            password, user.get("password_hash", "")
        ):
            return safe_user(user)
    return None


def has_role(user: dict | None, required: str) -> bool:
    if not user:
        return False
    return ROLE_LEVEL.get(user.get("role", ""), 0) >= ROLE_LEVEL.get(required, 99)


class SessionManager:
    """HMAC-signed cookie sessions with CSRF tokens, no external dependencies."""

    def __init__(self, secret_path: str | Path | None = None):
        self.secret_path = Path(secret_path) if secret_path else SECRET_PATH
        self._secret = self._load_or_create_secret()

    def _load_or_create_secret(self) -> bytes:
        if self.secret_path.is_file():
            value = self.secret_path.read_text(encoding="utf-8").strip()
            if value:
                try:
                    return bytes.fromhex(value)
                except ValueError:
                    return value.encode("utf-8")
        secret = secrets.token_bytes(32)
        self.secret_path.parent.mkdir(parents=True, exist_ok=True)
        self.secret_path.write_text(secret.hex() + "\n", encoding="utf-8")
        return secret

    def _sign(self, payload_b64: str) -> str:
        signature = hmac.new(
            self._secret, payload_b64.encode("ascii"), hashlib.sha256
        ).digest()
        return _b64encode(signature)

    def create_session(
        self,
        user: dict,
        *,
        ttl_seconds: int = SESSION_TTL_SECONDS,
    ) -> str:
        payload = {
            "u": user.get("username", ""),
            "n": user.get("display_name", "") or user.get("username", ""),
            "r": user.get("role", "student"),
            "c": secrets.token_urlsafe(24),
            "exp": int(time.time()) + ttl_seconds,
        }
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        payload_b64 = _b64encode(raw)
        return f"{payload_b64}.{self._sign(payload_b64)}"

    def create_anonymous_session(self) -> str:
        payload = {
            "u": "",
            "n": "",
            "r": "anonymous",
            "c": secrets.token_urlsafe(24),
            "exp": int(time.time()) + 24 * 60 * 60,
        }
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        payload_b64 = _b64encode(raw)
        return f"{payload_b64}.{self._sign(payload_b64)}"

    def read_session(self, token: str | None) -> dict | None:
        if not token or "." not in token:
            return None
        payload_b64, signature = token.rsplit(".", 1)
        expected = self._sign(payload_b64)
        if not hmac.compare_digest(signature, expected):
            return None
        try:
            payload = json.loads(_b64decode(payload_b64).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        try:
            expires_at = int(payload.get("exp", 0))
        except (TypeError, ValueError):
            return None
        if expires_at < int(time.time()):
            return None
        return payload

    @staticmethod
    def is_authenticated(session: dict | None) -> bool:
        return bool(session and session.get("u"))

    @staticmethod
    def session_user(session: dict | None) -> dict | None:
        if not session or not session.get("u"):
            return None
        return {
            "username": session.get("u", ""),
            "display_name": session.get("n", "") or session.get("u", ""),
            "role": session.get("r", "student"),
        }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    add_parser = subparsers.add_parser("add-user", help="Create a local user")
    add_parser.add_argument("username")
    add_parser.add_argument("--role", choices=sorted(ALLOWED_ROLES), default="student")
    add_parser.add_argument("--display-name", default="")
    add_parser.add_argument("--password", help="Не рекомендуется: пароль виден в истории")
    add_parser.add_argument(
        "--visible-password",
        action="store_true",
        help="Показывать пароль при вводе, если скрытый ввод не работает",
    )
    reset_parser = subparsers.add_parser("reset-password", help="Change user password")
    reset_parser.add_argument("username")
    reset_parser.add_argument("--password", help="Не рекомендуется: пароль виден в истории")
    reset_parser.add_argument(
        "--visible-password",
        action="store_true",
        help="Показывать пароль при вводе, если скрытый ввод не работает",
    )
    delete_parser = subparsers.add_parser("delete-user", help="Delete a local user")
    delete_parser.add_argument("username")
    subparsers.add_parser("list-users", help="List local users")
    args = parser.parse_args()

    if args.command == "list-users":
        users = list_users()
        if not users:
            print("No local users.")
        for user in users:
            print(
                f"{user['username']}: role={user['role']} "
                f"display_name={user['display_name']} created={user['created_at']}"
            )
        return
    if args.command in {"add-user", "reset-password"}:
        if args.password is not None:
            password = args.password
        else:
            password = read_password(
                "Пароль (не менее 8 символов): ",
                visible=args.visible_password,
            )
        if args.password is None:
            confirmation = read_password(
                "Повторите пароль: ",
                visible=args.visible_password,
            )
            if password != confirmation:
                print("Пароли не совпадают.")
                raise SystemExit(1)
        try:
            if args.command == "add-user":
                user = create_user(
                    args.username,
                    password,
                    args.role,
                    display_name=args.display_name,
                )
                print(f"Создан пользователь {user['username']} ({user['role']}).")
            else:
                user = set_password(args.username, password)
                print(f"Пароль пользователя {user['username']} обновлён.")
        except AuthError as exc:
            print(f"Ошибка: {exc}")
            raise SystemExit(1) from exc
        return
    if args.command == "delete-user":
        try:
            delete_user(args.username)
        except AuthError as exc:
            print(f"Ошибка: {exc}")
            raise SystemExit(1) from exc
        print(f"Пользователь {args.username} удалён.")


if __name__ == "__main__":
    main()
