from fastapi import APIRouter, Request, Depends, HTTPException, status, Form
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from typing import List, Optional
from app.database import get_db
from app.models.user import User
from app.models.project import Project, Dataset, TrainedModel
from app.routers.auth import require_auth
from datetime import datetime

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")


@router.get("", response_class=HTMLResponse)  # Было "/" - измените на ""
async def projects_list(
        request: Request,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Список проектов"""
    projects = db.query(Project).filter(
        Project.owner_id == user.id,
        Project.is_active == True
    ).order_by(Project.updated_at.desc()).all()

    return templates.TemplateResponse("projects/list.html", {
        "request": request,
        "user": user,
        "projects": projects
    })


@router.get("/create", response_class=HTMLResponse)
async def create_project_page(
        request: Request,
        user: User = Depends(require_auth)
):
    """Страница создания проекта"""
    return templates.TemplateResponse("projects/create.html", {
        "request": request,
        "user": user
    })


@router.post("/create")
async def create_project(
        request: Request,
        name: str = Form(...),
        description: str = Form(None),
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Создание нового проекта"""
    project = Project(
        name=name,
        description=description,
        owner_id=user.id
    )

    db.add(project)
    db.commit()
    db.refresh(project)

    return RedirectResponse(
        url=f"/projects/{project.id}",
        status_code=status.HTTP_302_FOUND
    )


@router.get("/{project_id}", response_class=HTMLResponse)
async def project_detail(
        request: Request,
        project_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Детали проекта"""
    project = db.query(Project).filter(
        Project.id == project_id,
        Project.owner_id == user.id
    ).first()

    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    datasets = db.query(Dataset).filter(
        Dataset.project_id == project_id
    ).order_by(Dataset.created_at.desc()).all()

    return templates.TemplateResponse("projects/detail.html", {
        "request": request,
        "user": user,
        "project": project,
        "datasets": datasets
    })


@router.get("/{project_id}/edit", response_class=HTMLResponse)
async def edit_project_page(
        request: Request,
        project_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Страница редактирования проекта"""
    project = db.query(Project).filter(
        Project.id == project_id,
        Project.owner_id == user.id
    ).first()

    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    return templates.TemplateResponse("projects/edit.html", {
        "request": request,
        "user": user,
        "project": project
    })


@router.post("/{project_id}/edit")
async def update_project(
        request: Request,
        project_id: int,
        name: str = Form(...),
        description: str = Form(None),
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Обновление проекта"""
    project = db.query(Project).filter(
        Project.id == project_id,
        Project.owner_id == user.id
    ).first()

    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    project.name = name
    project.description = description
    project.updated_at = datetime.utcnow()

    db.commit()

    return RedirectResponse(
        url=f"/projects/{project_id}",
        status_code=status.HTTP_302_FOUND
    )


@router.post("/{project_id}/delete")
async def delete_project(
        request: Request,
        project_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Удаление проекта"""
    project = db.query(Project).filter(
        Project.id == project_id,
        Project.owner_id == user.id
    ).first()

    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Мягкое удаление
    project.is_active = False
    db.commit()

    return RedirectResponse(url="/projects", status_code=status.HTTP_302_FOUND)