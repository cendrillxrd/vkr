from fastapi import APIRouter, Request, Depends, HTTPException, status
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from typing import Dict, Any, List, Optional
from app.database import get_db
from app.models.user import User
from app.models.project import Project, Dataset
from app.routers.auth import require_auth
from app.services.data_service import DataService
from app.services.eda_service import EDAService
import pandas as pd
import json
import numpy as np

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")
data_service = DataService()
eda_service = EDAService()


class NumpyEncoder(json.JSONEncoder):
    """Кастомный JSON энкодер для numpy типов"""

    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        return super(NumpyEncoder, self).default(obj)


@router.get("/{dataset_id}/overview", response_class=HTMLResponse)
async def eda_overview(
        request: Request,
        dataset_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Страница обзора EDA"""
    dataset = db.query(Dataset).join(Project).filter(
        Dataset.id == dataset_id,
        Project.owner_id == user.id
    ).first()

    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    try:
        # Загружаем данные
        df = data_service.load_dataframe(dataset.file_path, dataset.file_format)

        # Получаем информацию
        data_info = data_service.get_data_summary(df)
        statistics = data_service.get_statistics(df)
        outliers = data_service.detect_outliers(df, method='iqr')

        # Считаем общее количество выбросов
        total_outliers = 0
        if outliers:
            total_outliers = sum(len(v) for v in outliers.values() if isinstance(v, list))

        # Разделяем колонки по типам
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_columns = df.select_dtypes(include=['object', 'category']).columns.tolist()

        return templates.TemplateResponse("eda/overview.html", {
            "request": request,
            "user": user,
            "dataset": dataset,
            "data_info": data_info,
            "statistics": statistics,
            "outliers": outliers,
            "total_outliers": total_outliers,
            "numeric_columns": numeric_columns,
            "categorical_columns": categorical_columns,
            "all_columns": df.columns.tolist()
        })

    except Exception as e:
        import traceback
        print(f"Error in EDA overview: {e}")
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Error processing data: {str(e)}")

@router.get("/{dataset_id}/visualization", response_class=HTMLResponse)
async def visualization_page(
        request: Request,
        dataset_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Страница визуализации данных"""
    dataset = db.query(Dataset).join(Project).filter(
        Dataset.id == dataset_id,
        Project.owner_id == user.id
    ).first()

    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    df = data_service.load_dataframe(dataset.file_path, dataset.file_format)

    return templates.TemplateResponse("eda/visualization.html", {
        "request": request,
        "user": user,
        "dataset": dataset,
        "numeric_columns": df.select_dtypes(include=[np.number]).columns.tolist(),
        "all_columns": df.columns.tolist()
    })


@router.post("/{dataset_id}/generate-plot")
async def generate_plot(
        request: Request,
        dataset_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Генерация графиков"""
    dataset = db.query(Dataset).join(Project).filter(
        Dataset.id == dataset_id,
        Project.owner_id == user.id
    ).first()

    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    try:
        data = await request.json()
        plot_type = data.get("plot_type")
        params = data.get("params", {})

        df = data_service.load_dataframe(dataset.file_path, dataset.file_format)

        img_base64 = None

        if plot_type == "scatter":
            if params.get("x_col") and params.get("y_col"):
                img_base64 = eda_service.create_scatter_plot(
                    df, params["x_col"], params["y_col"],
                    hue_col=params.get("hue_col"),
                    title=params.get("title")
                )

        elif plot_type == "boxplot":
            if params.get("column"):
                img_base64 = eda_service.create_boxplot(
                    df, params["column"],
                    group_by=params.get("group_by"),
                    title=params.get("title")
                )

        elif plot_type == "histogram":
            if params.get("column"):
                img_base64 = eda_service.create_histogram(
                    df, params["column"],
                    bins=params.get("bins", 30),
                    kde=params.get("kde", True),
                    title=params.get("title")
                )

        elif plot_type == "correlation_heatmap":
            img_base64 = eda_service.create_correlation_heatmap(
                df,
                title=params.get("title")
            )

        elif plot_type == "pairplot":
            columns = params.get("columns", [])
            if not columns:
                # Если колонки не указаны, берем первые 5 числовых
                numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                columns = numeric_cols[:min(5, len(numeric_cols))]

            if columns:
                img_base64 = eda_service.create_pairplot(
                    df, columns,
                    hue_col=params.get("hue_col")
                )

        elif plot_type == "distribution":
            if params.get("column"):
                img_base64 = eda_service.create_distribution_plots(
                    df, params["column"]
                )

        elif plot_type == "violin":
            if params.get("column"):
                img_base64 = eda_service.create_violin_plot(
                    df, params["column"],
                    group_by=params.get("group_by"),
                    title=params.get("title")
                )

        elif plot_type == "bar":
            if params.get("x_col") and params.get("y_col"):
                img_base64 = eda_service.create_bar_plot(
                    df, params["x_col"], params["y_col"],
                    title=params.get("title"),
                    horizontal=params.get("horizontal", False)
                )

        elif plot_type == "line":
            if params.get("x_col") and params.get("y_col"):
                img_base64 = eda_service.create_line_plot(
                    df, params["x_col"], params["y_col"],
                    title=params.get("title")
                )

        elif plot_type == "missing_values":
            img_base64 = eda_service.create_missing_values_plot(df)

        else:
            raise ValueError(f"Unknown plot type: {plot_type}")

        if img_base64:
            return JSONResponse(content={"image": img_base64})
        else:
            raise ValueError("Could not generate plot")

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{dataset_id}/statistics", response_class=HTMLResponse)
async def statistics_page(
        request: Request,
        dataset_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Страница статистического анализа"""
    dataset = db.query(Dataset).join(Project).filter(
        Dataset.id == dataset_id,
        Project.owner_id == user.id
    ).first()

    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    df = data_service.load_dataframe(dataset.file_path, dataset.file_format)

    # Расширенная статистика
    statistics = data_service.get_statistics(df)

    # Корреляции
    numeric_df = df.select_dtypes(include=[np.number])
    correlations = numeric_df.corr().to_dict() if not numeric_df.empty else {}

    # Топ корреляций
    top_correlations = []
    if not numeric_df.empty:
        corr_pairs = []
        for i, col1 in enumerate(numeric_df.columns):
            for j, col2 in enumerate(numeric_df.columns):
                if i < j:
                    corr = numeric_df[col1].corr(numeric_df[col2])
                    corr_pairs.append({
                        "feature1": col1,
                        "feature2": col2,
                        "correlation": round(corr, 3),
                        "abs_correlation": abs(corr)
                    })

        # Сортируем по абсолютному значению корреляции
        corr_pairs.sort(key=lambda x: x["abs_correlation"], reverse=True)
        top_correlations = corr_pairs[:20]  # Топ-20 корреляций

    return templates.TemplateResponse("eda/statistics.html", {
        "request": request,
        "user": user,
        "dataset": dataset,
        "statistics": statistics,
        "correlations": correlations,
        "top_correlations": top_correlations,
        "numeric_columns": numeric_df.columns.tolist()
    })


@router.get("/{dataset_id}/missing-values", response_class=HTMLResponse)
async def missing_values_page(
        request: Request,
        dataset_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Страница анализа пропущенных значений"""
    dataset = db.query(Dataset).join(Project).filter(
        Dataset.id == dataset_id,
        Project.owner_id == user.id
    ).first()

    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    df = data_service.load_dataframe(dataset.file_path, dataset.file_format)

    # Анализ пропусков
    missing_info = []
    for col in df.columns:
        missing_count = int(df[col].isnull().sum())
        missing_pct = round((missing_count / len(df)) * 100, 2)
        missing_info.append({
            "column": col,
            "missing_count": missing_count,
            "missing_percentage": missing_pct,
            "dtype": str(df[col].dtype)
        })

    # Сортируем по проценту пропусков
    missing_info.sort(key=lambda x: x["missing_percentage"], reverse=True)

    # Генерация графика пропусков если есть пропуски
    missing_plot = None
    if any(m["missing_count"] > 0 for m in missing_info):
        try:
            missing_plot = eda_service.create_missing_values_plot(df)
        except:
            pass

    return templates.TemplateResponse("eda/missing_values.html", {
        "request": request,
        "user": user,
        "dataset": dataset,
        "missing_info": missing_info,
        "missing_plot": missing_plot,
        "total_rows": len(df),
        "total_missing": sum(m["missing_count"] for m in missing_info)
    })


@router.post("/{dataset_id}/remove-outliers")
async def remove_outliers(
        request: Request,
        dataset_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Удаление выбросов"""
    dataset = db.query(Dataset).join(Project).filter(
        Dataset.id == dataset_id,
        Project.owner_id == user.id
    ).first()

    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    try:
        data = await request.json()
        columns = data.get("columns", [])
        method = data.get("method", "iqr")
        threshold = data.get("threshold", 1.5)

        df = data_service.load_dataframe(dataset.file_path, dataset.file_format)

        original_rows = len(df)
        df = data_service.remove_outliers(df, columns, method, threshold)
        removed_rows = original_rows - len(df)

        # Сохраняем изменения
        data_service.save_dataframe(df, dataset.file_path)

        # Обновляем информацию в БД
        dataset.rows_count = len(df)
        dataset.columns_info = data_service._get_columns_info(df)
        db.commit()

        return JSONResponse(content={
            "status": "success",
            "original_rows": original_rows,
            "removed_rows": removed_rows,
            "remaining_rows": len(df),
            "message": f"Removed {removed_rows} rows with outliers"
        })

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))