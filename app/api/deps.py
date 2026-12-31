"""Shared FastAPI dependencies: the service container and the signed-in user."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.exceptions import AuthenticationError
from app.services.container import ServiceContainer

_bearer = HTTPBearer(auto_error=False)


def get_container(request: Request) -> ServiceContainer:
    return request.app.state.container


def get_token(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]) -> str:
    if credentials is None or not credentials.credentials:
        raise AuthenticationError("Please sign in to continue.")
    return credentials.credentials


def get_current_user(
    token: Annotated[str, Depends(get_token)],
    container: Annotated[ServiceContainer, Depends(get_container)],
) -> dict[str, Any]:
    return container.auth.authenticate(token)


Container = Annotated[ServiceContainer, Depends(get_container)]
CurrentUser = Annotated[dict[str, Any], Depends(get_current_user)]
Token = Annotated[str, Depends(get_token)]
