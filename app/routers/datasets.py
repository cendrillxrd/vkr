from fastapi import APIRouter, Request, Depends, HTTPException, status, Form, UploadFile, File, Query
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session
from typing import List, Optional, Dict, Any
from app.database import get_db
from app.models.user import User
from app.models.project import Project, Dataset
from app.routers.auth import require_auth
from app.services.data_service import DataService
import json
import pandas as pd
import numpy as np
import os

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")
data_service = DataService()

# Временное хранилище для отфильтрованных данных (в production нужно использовать БД или кэш)
temp_datasets = {}


@router.get("/{project_id}/upload", response_class=HTMLResponse)
async def upload_dataset_page(
        request: Request,
        project_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Страница загрузки датасета"""
    project = db.query(Project).filter(
        Project.id == project_id,
        Project.owner_id == user.id
    ).first()

    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    return templates.TemplateResponse("datasets/upload.html", {
        "request": request,
        "user": user,
        "project": project
    })


@router.post("/{project_id}/upload")
async def upload_dataset(
        request: Request,
        project_id: int,
        file: UploadFile = File(...),
        dataset_name: str = Form(None),
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Загрузка файла датасета"""
    project = db.query(Project).filter(
        Project.id == project_id,
        Project.owner_id == user.id
    ).first()

    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    try:
        # Сохранение файла
        file_info = await data_service.save_uploaded_file(file, user.id)

        # Создание записи в БД
        if not dataset_name:
            dataset_name = file_info['original_filename']

        dataset = Dataset(
            name=dataset_name,
            original_filename=file_info['original_filename'],
            file_path=file_info['file_path'],
            file_format=file_info['file_format'],
            file_size=file_info['file_size'],
            rows_count=file_info['rows_count'],
            columns_count=file_info['columns_count'],
            columns_info=file_info['columns_info'],
            project_id=project_id
        )

        db.add(dataset)
        db.commit()
        db.refresh(dataset)

        return RedirectResponse(
            url=f"/projects/{project_id}",
            status_code=status.HTTP_302_FOUND
        )

    except HTTPException as e:
        return templates.TemplateResponse("datasets/upload.html", {
            "request": request,
            "user": user,
            "project": project,
            "error": e.detail
        })


@router.get("/{dataset_id}/view", response_class=HTMLResponse)
async def view_dataset(
        request: Request,
        dataset_id: int,
        page: int = Query(1, ge=1),
        per_page: int = Query(100, ge=10, le=500),
        sort_column: str = Query(None),
        sort_direction: str = Query("asc"),
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Просмотр датасета с сортировкой"""
    dataset = db.query(Dataset).join(Project).filter(
        Dataset.id == dataset_id,
        Project.owner_id == user.id
    ).first()

    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    try:
        df = data_service.load_dataframe(dataset.file_path, dataset.file_format)

        # Применяем сортировку если указана
        if sort_column and sort_column in df.columns:
            ascending = sort_direction.lower() == "asc"
            df = df.sort_values(by=sort_column, ascending=ascending)

        # Пагинация
        offset = (page - 1) * per_page
        preview = data_service.get_data_preview(df, rows=per_page, offset=offset)

        total_pages = max(1, (preview['total_rows'] + per_page - 1) // per_page)

        # Определяем типы колонок для фронтенда
        column_types = {}
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                column_types[col] = "numeric"
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                column_types[col] = "datetime"
            elif pd.api.types.is_bool_dtype(df[col]):
                column_types[col] = "boolean"
            else:
                column_types[col] = "text"

        return templates.TemplateResponse("datasets/view.html", {
            "request": request,
            "user": user,
            "dataset": dataset,
            "data": preview['data'],
            "columns": preview['columns'],
            "column_types": column_types,
            "total_rows": preview['total_rows'],
            "current_page": page,
            "total_pages": total_pages,
            "per_page": per_page,
            "sort_column": sort_column,
            "sort_direction": sort_direction
        })

    except Exception as e:
        print(f"Error viewing dataset: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/{dataset_id}/filter")
async def filter_dataset(
        request: Request,
        dataset_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Фильтрация и сортировка датасета"""
    dataset = db.query(Dataset).join(Project).filter(
        Dataset.id == dataset_id,
        Project.owner_id == user.id
    ).first()

    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    try:
        data = await request.json()
        filters = data.get("filters", [])
        sort_config = data.get("sort", [])
        page = data.get("page", 1)
        per_page = data.get("per_page", 100)

        print(f"Filters: {filters}")
        print(f"Sort: {sort_config}")

        df = data_service.load_dataframe(dataset.file_path, dataset.file_format)

        # Применяем фильтры
        if filters:
            df = data_service.filter_data(df, filters)

        # Применяем сортировку
        if sort_config:
            df = data_service.sort_data(df, sort_config)

        # Сохраняем отфильтрованные данные во временное хранилище
        temp_key = f"user_{user.id}_dataset_{dataset_id}"
        temp_datasets[temp_key] = df

        offset = (page - 1) * per_page
        preview = data_service.get_data_preview(df, rows=per_page, offset=offset)

        # Определяем типы колонок
        column_types = {}
        for col in df.columns:
            if pd.api.types.is_integer_dtype(df[col]):
                column_types[col] = "integer"
            elif pd.api.types.is_float_dtype(df[col]):
                column_types[col] = "numeric"
            elif pd.api.types.is_bool_dtype(df[col]):
                column_types[col] = "boolean"
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                column_types[col] = "datetime"
            else:
                column_types[col] = "text"

        result = {
            "data": preview['data'],
            "columns": preview['columns'],
            "column_types": column_types,  # Добавляем типы
            "total_rows": preview['total_rows'],
            "shown_rows": preview['shown_rows'],
            "status": "success"
        }

        return JSONResponse(content=result)

    except Exception as e:
        print(f"Error filtering dataset: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{dataset_id}/update-cell")
async def update_cell(
        request: Request,
        dataset_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Обновление значения ячейки с проверкой типа данных"""
    dataset = db.query(Dataset).join(Project).filter(
        Dataset.id == dataset_id,
        Project.owner_id == user.id
    ).first()

    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    try:
        data = await request.json()
        row_index = data.get("row_index")
        column = data.get("column")
        new_value = data.get("value")

        print(f"Update cell: row={row_index}, col={column}, value={new_value}")

        # Загружаем данные
        df = data_service.load_dataframe(dataset.file_path, dataset.file_format)

        # Проверяем существование колонки
        if column not in df.columns:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "detail": f"Column '{column}' not found"}
            )

        # Проверяем индекс строки
        if row_index < 0 or row_index >= len(df):
            return JSONResponse(
                status_code=400,
                content={"status": "error", "detail": f"Row index {row_index} out of bounds"}
            )

        # Получаем текущий тип данных колонки
        current_dtype = df[column].dtype
        original_value = df.at[row_index, column]

        # Валидация нового значения в зависимости от типа
        try:
            validated_value = validate_value(new_value, current_dtype, column)
        except ValueError as e:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "detail": str(e)}
            )

        # Обновляем ячейку
        df.at[row_index, column] = validated_value

        # Сохраняем изменения в файл
        data_service.save_dataframe(df, dataset.file_path)

        # Обновляем информацию о датасете в БД
        dataset.rows_count = len(df)
        dataset.columns_info = data_service._get_columns_info(df)
        db.commit()

        return JSONResponse(content={
            "status": "success",
            "message": f"Cell updated successfully",
            "new_value": str(validated_value) if validated_value is not None else None,
            "original_value": str(original_value) if original_value is not None else None
        })

    except Exception as e:
        print(f"Error updating cell: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=str(e))


def validate_value(value: Any, dtype, column_name: str) -> Any:
    """Валидация значения в зависимости от типа колонки"""

    # Если значение пустое или None
    if value is None or value == '' or value == 'null' or value == 'None':
        if pd.api.types.is_numeric_dtype(dtype):
            return np.nan
        return None

    # Числовые типы
    if pd.api.types.is_integer_dtype(dtype):
        try:
            return int(float(value))
        except (ValueError, TypeError):
            raise ValueError(f"Value '{value}' is not a valid integer for column '{column_name}'")

    if pd.api.types.is_float_dtype(dtype):
        try:
            return float(value)
        except (ValueError, TypeError):
            raise ValueError(f"Value '{value}' is not a valid number for column '{column_name}'")

    # Булевый тип
    if pd.api.types.is_bool_dtype(dtype):
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            value_lower = value.lower().strip()
            if value_lower in ['true', '1', 'yes', 'y']:
                return True
            elif value_lower in ['false', '0', 'no', 'n', '']:
                return False
        raise ValueError(f"Value '{value}' is not a valid boolean for column '{column_name}'")

    # Дата/время
    if pd.api.types.is_datetime64_any_dtype(dtype):
        try:
            return pd.to_datetime(value)
        except:
            raise ValueError(f"Value '{value}' is not a valid datetime for column '{column_name}'")

    # Строковый тип - возвращаем как есть
    return str(value) if value is not None else None


@router.post("/{dataset_id}/handle-missing")
async def handle_missing_values(
        request: Request,
        dataset_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Обработка пропущенных значений"""
    dataset = db.query(Dataset).join(Project).filter(
        Dataset.id == dataset_id,
        Project.owner_id == user.id
    ).first()

    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    try:
        data = await request.json()
        strategy = data.get("strategy", {})

        print(f"Handle missing values: {strategy}")

        df = data_service.load_dataframe(dataset.file_path, dataset.file_format)
        original_rows = len(df)

        df = data_service.handle_missing_values(df, strategy)

        # Сохраняем изменения
        data_service.save_dataframe(df, dataset.file_path)

        # Обновляем информацию в БД
        dataset.rows_count = len(df)
        dataset.columns_info = data_service._get_columns_info(df)
        db.commit()

        message = f"Processed missing values. Rows: {original_rows} → {len(df)}"
        print(message)

        return JSONResponse(content={
            "status": "success",
            "message": message,
            "original_rows": original_rows,
            "new_rows": len(df)
        })

    except Exception as e:
        print(f"Error handling missing values: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{dataset_id}/delete")
async def delete_dataset(
        request: Request,
        dataset_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Удаление датасета"""
    dataset = db.query(Dataset).join(Project).filter(
        Dataset.id == dataset_id,
        Project.owner_id == user.id
    ).first()

    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    project_id = dataset.project_id

    # Удаление файла
    if os.path.exists(dataset.file_path):
        os.remove(dataset.file_path)

    db.delete(dataset)
    db.commit()

    return RedirectResponse(
        url=f"/projects/{project_id}",
        status_code=status.HTTP_302_FOUND
    )


@router.get("/{dataset_id}/summary")
async def dataset_summary(
        request: Request,
        dataset_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Получение сводки о датасете (API)"""
    dataset = db.query(Dataset).join(Project).filter(
        Dataset.id == dataset_id,
        Project.owner_id == user.id
    ).first()

    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    df = data_service.load_dataframe(dataset.file_path, dataset.file_format)
    summary = data_service.get_data_summary(df)

    return JSONResponse(content=summary)


@router.post("/{dataset_id}/encode")
async def encode_categorical_columns(
        request: Request,
        dataset_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Преобразование категориальных колонок в числовые"""
    print(f"=== ENCODE called for dataset {dataset_id} ===")

    dataset = db.query(Dataset).join(Project).filter(
        Dataset.id == dataset_id,
        Project.owner_id == user.id
    ).first()

    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    try:
        data = await request.json()
        columns = data.get("columns", None)
        method = data.get("method", "onehot")

        print(f"Columns to encode: {columns}")
        print(f"Method: {method}")

        # Загружаем данные
        df = data_service.load_dataframe(dataset.file_path, dataset.file_format)
        print(f"Original data shape: {df.shape}")
        print(f"Column dtypes:\n{df.dtypes}")

        # Определяем категориальные колонки (более широкий поиск)
        available_categorical = []
        for col in df.columns:
            dtype = df[col].dtype
            print(f"Column '{col}': dtype={dtype}, nunique={df[col].nunique()}")

            # Проверяем разные типы
            is_object = dtype == 'object'
            is_string = pd.api.types.is_string_dtype(df[col])
            is_categorical = isinstance(dtype, pd.CategoricalDtype)
            is_text = is_object or is_string

            if is_text or is_categorical:
                # Проверяем количество уникальных значений
                unique_count = df[col].nunique()
                total_count = len(df[col].dropna())

                # Кодируем если:
                # - Уникальных значений меньше 100
                # - И это не числовая колонка в объектном типе
                if unique_count < 100 and unique_count > 1:
                    # Проверяем, не числа ли это в строковом формате
                    sample = df[col].dropna().head(10)
                    numeric_count = 0
                    for val in sample:
                        try:
                            float(str(val).replace(',', '.'))
                            numeric_count += 1
                        except (ValueError, TypeError):
                            pass

                    # Если больше 80% значений - числа, то это не категориальная
                    if len(sample) > 0 and numeric_count / len(sample) < 0.8:
                        available_categorical.append(col)
                        print(
                            f"  -> Added as categorical (unique={unique_count}, numeric_ratio={numeric_count / len(sample) if len(sample) > 0 else 0:.2f})")

        print(f"Available categorical columns: {available_categorical}")

        if not available_categorical:
            # Если колонки были указаны явно, пробуем кодировать их принудительно
            if columns:
                available_categorical = [c for c in columns if c in df.columns]
                print(f"Force encoding requested columns: {available_categorical}")

            if not available_categorical:
                return JSONResponse(
                    status_code=400,
                    content={
                        "status": "error",
                        "detail": "No categorical columns found. All columns appear to be numeric or have too many unique values.",
                        "column_info": {col: str(df[col].dtype) for col in df.columns[:20]}
                    }
                )

        # Если колонки не указаны, кодируем все найденные
        if not columns:
            columns = available_categorical
        else:
            # Фильтруем только существующие
            columns = [c for c in columns if c in df.columns]

        if not columns:
            return JSONResponse(
                status_code=400,
                content={
                    "status": "error",
                    "detail": "No valid columns to encode"
                }
            )

        print(f"Encoding columns: {columns}")

        # Кодируем
        df_encoded, encoded_info = data_service.encode_categorical(df, columns, method)
        print(f"Encoded data shape: {df_encoded.shape}")

        # Сохраняем новый файл
        base_path = dataset.file_path.rsplit('.', 1)[0]
        new_file_path = base_path + '_encoded.csv'

        data_service.save_dataframe(df_encoded, new_file_path)
        print(f"Saved to: {new_file_path}")

        # Создаем новый датасет
        new_dataset = Dataset(
            name=f"{dataset.name} (encoded)",
            original_filename=dataset.original_filename,
            file_path=new_file_path,
            file_format='csv',
            file_size=os.path.getsize(new_file_path) if os.path.exists(new_file_path) else 0,
            rows_count=len(df_encoded),
            columns_count=len(df_encoded.columns),
            columns_info=data_service._get_columns_info(df_encoded),
            project_id=dataset.project_id
        )

        db.add(new_dataset)
        db.commit()
        db.refresh(new_dataset)

        print(f"New dataset created: id={new_dataset.id}")

        return JSONResponse(content={
            "status": "success",
            "dataset_id": new_dataset.id,
            "new_rows": len(df_encoded),
            "new_columns": len(df_encoded.columns),
            "new_columns_list": df_encoded.columns.tolist()[:50],  # Ограничиваем вывод
            "encoded_columns": columns,
            "method": method,
            "message": f"Successfully encoded {len(columns)} columns using {method}. Created new dataset: '{new_dataset.name}'"
        })

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error in encode: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))