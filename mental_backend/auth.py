from __future__ import annotations

from starlette.requests import Request

from .config import settings


class AuthError(Exception):
    def __init__(self, message: str = "未登录或登录过期"):
        super().__init__(message)


def _bearer_token(request: Request) -> str | None:
    header = request.headers.get("authorization", "")
    if not header.lower().startswith("bearer "):
        return None
    return header.split(" ", 1)[1].strip()


def require_family_access(request: Request) -> None:
    token = _bearer_token(request)
    if token != settings.family_api_token:
        raise AuthError()


def require_internal_access(request: Request) -> None:
    token = _bearer_token(request)
    internal_header = request.headers.get("x-internal-token")
    if token == settings.internal_api_token or internal_header == settings.internal_api_token:
        return
    raise AuthError("无权限访问内部心理分析接口")

