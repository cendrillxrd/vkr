from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException
from app.database import init_db, SessionLocal
from app.config import get_settings
from app.routers import auth, projects, datasets, eda, analysis
import os
import traceback

settings = get_settings()

# Создание приложения
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Web application for automated regression analysis"
)

# Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Создаем директории для статики
os.makedirs("static/css", exist_ok=True)
os.makedirs("static/js", exist_ok=True)
os.makedirs("static/img", exist_ok=True)

# Монтируем статические файлы
app.mount("/static", StaticFiles(directory="static"), name="static")

# Шаблоны
templates = Jinja2Templates(directory="app/templates")

# Подключаем роутеры
app.include_router(auth.router, prefix="/auth", tags=["Authentication"])
app.include_router(projects.router, prefix="/projects", tags=["Projects"])
app.include_router(datasets.router, prefix="/datasets", tags=["Datasets"])
app.include_router(eda.router, prefix="/eda", tags=["EDA"])
app.include_router(analysis.router, prefix="/analysis", tags=["Analysis"])


@app.on_event("startup")
async def startup_event():
    """Инициализация при старте"""
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    os.makedirs(settings.MODELS_DIR, exist_ok=True)

    # Создаем директории для шаблонов
    for dir_name in ["errors", "auth", "projects", "datasets", "eda", "analysis"]:
        os.makedirs(f"app/templates/{dir_name}", exist_ok=True)

    # Инициализируем БД
    try:
        init_db()
        print("✅ Database initialized successfully")
    except Exception as e:
        print(f"⚠️ Database initialization error: {e}")

    print(f"✅ Application {settings.APP_NAME} v{settings.APP_VERSION} started")


async def get_current_user_from_cookie(request: Request):
    """Получение пользователя из cookie"""
    token = request.cookies.get("access_token")
    if not token:
        return None

    try:
        from app.services.auth_service import AuthService
        auth_service = AuthService()
        db = SessionLocal()

        if token.startswith("Bearer "):
            token = token.split(" ")[1]

        user = auth_service.get_current_user(db, token)
        db.close()
        return user
    except Exception:
        return None


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Главная страница"""
    try:
        user = await get_current_user_from_cookie(request)

        if user:
            return RedirectResponse(url="/projects", status_code=302)

        return templates.TemplateResponse("index.html", {
            "request": request,
            "user": user
        })
    except Exception:
        return HTMLResponse(content="""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Regression Analysis App</title>
            <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        </head>
        <body>
            <div class="container mt-5 text-center">
                <h1>Regression Analysis App</h1>
                <p class="lead">Welcome!</p>
                <a href="/auth/login" class="btn btn-primary me-2">Login</a>
                <a href="/auth/register" class="btn btn-outline-primary">Register</a>
            </div>
        </body>
        </html>
        """)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    """Обработчик HTTP исключений"""
    if exc.status_code == 404:
        try:
            return templates.TemplateResponse("errors/404.html", {"request": request}, status_code=404)
        except:
            pass

    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc.detail)})


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Обработчик всех исключений"""
    print(f"❌ Error: {exc}")
    print(traceback.format_exc())

    try:
        return templates.TemplateResponse("errors/500.html", {"request": request}, status_code=500)
    except:
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})