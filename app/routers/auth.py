from fastapi import APIRouter, Request, Depends, HTTPException, status, Form
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from typing import Optional

from app.database import get_db
from app.services.auth_service import AuthService
from app.models.user import User
from jose import JWTError
import json

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")
auth_service = AuthService()


# Middleware-like dependency to get current user
async def get_current_user(request: Request, db: Session = Depends(get_db)) -> Optional[User]:
    """Получение текущего пользователя из cookie"""
    token = request.cookies.get("access_token")
    if not token:
        return None

    try:
        # Убираем префикс Bearer если есть
        if token.startswith("Bearer "):
            token = token.split(" ")[1]

        user = auth_service.get_current_user(db, token)
        return user
    except (JWTError, HTTPException):
        return None


async def require_auth(request: Request, db: Session = Depends(get_db)) -> User:
    """Требование аутентификации"""
    user = await get_current_user(request, db)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required"
        )
    return user


@router.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    """Страница входа"""
    return templates.TemplateResponse("auth/login.html", {
        "request": request,
        "error": None
    })


@router.post("/login")
async def login(
        request: Request,
        username: str = Form(...),
        password: str = Form(...),
        db: Session = Depends(get_db)
):
    """Обработка входа"""
    user = auth_service.authenticate_user(db, username, password)

    if not user:
        return templates.TemplateResponse("auth/login.html", {
            "request": request,
            "error": "Invalid username or password"
        })

    # Создание токенов
    access_token = auth_service.create_access_token(
        data={"sub": user.username, "user_id": user.id}
    )
    refresh_token = auth_service.create_refresh_token(
        data={"sub": user.username, "user_id": user.id}
    )

    # Обновление времени последнего входа
    from datetime import datetime
    user.last_login = datetime.utcnow()
    db.commit()

    response = RedirectResponse(url="/projects", status_code=status.HTTP_302_FOUND)

    # Установка cookie
    response.set_cookie(
        key="access_token",
        value=f"Bearer {access_token}",
        httponly=True,
        max_age=60 * 60,  # 1 час
        samesite="lax",
        secure=False  # True в production с HTTPS
    )

    response.set_cookie(
        key="refresh_token",
        value=refresh_token,
        httponly=True,
        max_age=60 * 60 * 24 * 7,  # 7 дней
        samesite="lax",
        secure=False
    )

    return response


@router.get("/register", response_class=HTMLResponse)
async def register_page(request: Request):
    """Страница регистрации"""
    return templates.TemplateResponse("auth/register.html", {
        "request": request,
        "error": None
    })


@router.post("/register")
async def register(
        request: Request,
        username: str = Form(...),
        email: str = Form(...),
        password: str = Form(...),
        confirm_password: str = Form(...),
        full_name: str = Form(None),
        db: Session = Depends(get_db)
):
    """Обработка регистрации"""
    # Валидация
    errors = []

    if password != confirm_password:
        errors.append("Passwords do not match")

    if len(password) < 8:
        errors.append("Password must be at least 8 characters")

    if len(username) < 3:
        errors.append("Username must be at least 3 characters")

    if errors:
        return templates.TemplateResponse("auth/register.html", {
            "request": request,
            "error": ". ".join(errors),
            "username": username,
            "email": email,
            "full_name": full_name
        })

    try:
        user = auth_service.register_user(
            db=db,
            username=username,
            email=email,
            password=password,
            full_name=full_name
        )

        # Автоматический вход после регистрации
        access_token = auth_service.create_access_token(
            data={"sub": user.username, "user_id": user.id}
        )

        response = RedirectResponse(url="/projects", status_code=status.HTTP_302_FOUND)
        response.set_cookie(
            key="access_token",
            value=f"Bearer {access_token}",
            httponly=True,
            max_age=60 * 60
        )

        return response

    except HTTPException as e:
        return templates.TemplateResponse("auth/register.html", {
            "request": request,
            "error": e.detail,
            "username": username,
            "email": email,
            "full_name": full_name
        })


@router.get("/logout")
async def logout():
    """Выход из системы"""
    response = RedirectResponse(url="/auth/login")
    response.delete_cookie("access_token")
    response.delete_cookie("refresh_token")
    return response


@router.get("/profile", response_class=HTMLResponse)
async def profile_page(
        request: Request,
        user: User = Depends(require_auth)
):
    """Страница профиля"""
    return templates.TemplateResponse("auth/profile.html", {
        "request": request,
        "user": user
    })


@router.post("/change-password")
async def change_password(
        request: Request,
        current_password: str = Form(...),
        new_password: str = Form(...),
        confirm_password: str = Form(...),
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Смена пароля"""
    if new_password != confirm_password:
        return JSONResponse(
            status_code=400,
            content={"error": "New passwords do not match"}
        )

    try:
        auth_service.change_password(db, user, current_password, new_password)
        return JSONResponse(
            content={"message": "Password changed successfully"}
        )
    except HTTPException as e:
        return JSONResponse(
            status_code=400,
            content={"error": e.detail}
        )