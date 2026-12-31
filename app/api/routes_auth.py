"""Sign-up, sign-in, sign-out."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response

from app.api.deps import Container, CurrentUser, Token
from app.models.schemas import AuthResponse, LoginRequest, RegisterRequest, UserOut
from app.services.auth_service import public_user

router = APIRouter(prefix="/auth", tags=["auth"])


def _client_id(request: Request) -> str:
    return request.client.host if request.client else "unknown"


@router.post("/register", response_model=AuthResponse, status_code=201)
def register(body: RegisterRequest, container: Container) -> AuthResponse:
    user, token, expires = container.auth.register(body.email, body.name, body.password)
    return AuthResponse(token=token, expires_at=expires, user=UserOut(**public_user(user)))


@router.post("/login", response_model=AuthResponse)
def login(body: LoginRequest, request: Request, container: Container) -> AuthResponse:
    user, token, expires = container.auth.login(body.email, body.password, _client_id(request))
    return AuthResponse(token=token, expires_at=expires, user=UserOut(**public_user(user)))


@router.post("/logout", status_code=204)
def logout(token: Token, container: Container) -> Response:
    container.auth.logout(token)
    return Response(status_code=204)


@router.get("/me", response_model=UserOut)
def me(user: CurrentUser) -> UserOut:
    return UserOut(**public_user(user))
