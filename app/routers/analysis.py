import io
import os
import time

import numpy as np
from fastapi import APIRouter, Request, Depends, HTTPException, status, Form
from fastapi.responses import HTMLResponse, RedirectResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from sklearn.model_selection import train_test_split
from sqlalchemy.orm import Session
from typing import Dict, Any, List, Optional
from app.database import get_db
from app.models.user import User
from app.models.project import Project, Dataset, TrainedModel, ModelPrediction
from app.routers.auth import require_auth
from app.services.data_service import DataService
from app.services.regression_service import RegressionService
import pandas as pd
import json

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")
data_service = DataService()
regression_service = RegressionService()


@router.get("/{dataset_id}/train", response_class=HTMLResponse)
async def train_model_page(
        request: Request,
        dataset_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Страница обучения модели"""
    dataset = db.query(Dataset).join(Project).filter(
        Dataset.id == dataset_id,
        Project.owner_id == user.id
    ).first()

    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    df = data_service.load_dataframe(dataset.file_path, dataset.file_format)

    # Все колонки
    all_columns = df.columns.tolist()

    # Определяем типы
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

    return templates.TemplateResponse("analysis/train.html", {
        "request": request,
        "user": user,
        "dataset": dataset,
        "all_columns": all_columns,  # Все колонки
        "numeric_columns": df.select_dtypes(include=['float64', 'int64']).columns.tolist(),
        # Для обратной совместимости
        "column_types": column_types  # Типы колонок
    })


import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@router.post("/{dataset_id}/train")
async def train_model(
        request: Request,
        dataset_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Обучение модели"""
    print("=" * 50)
    print(f"TRAIN MODEL CALLED for dataset {dataset_id}")
    print("=" * 50)

    dataset = db.query(Dataset).join(Project).filter(
        Dataset.id == dataset_id,
        Project.owner_id == user.id
    ).first()

    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    try:
        data = await request.json()
        print(f"Request data: {data}")

        model_type = data.get("model_type", "linear")
        target = data.get("target")
        features = data.get("features", [])
        model_name = data.get("model_name", f"model_{dataset_id}")
        test_size = data.get("test_size", 0.2)
        parameters = data.get("parameters", {})

        if not target or not features:
            raise HTTPException(status_code=400, detail="Target and features are required")

        # Загружаем данные
        df = data_service.load_dataframe(dataset.file_path, dataset.file_format)
        print(f"Original data shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        print(f"Dtypes:\n{df.dtypes}")

        # Проверяем колонки
        for col in features + [target]:
            if col not in df.columns:
                raise HTTPException(status_code=400, detail=f"Column '{col}' not found in data")

        # Подготавливаем копию для обучения
        df_train = df[features + [target]].copy()

        # Конвертируем текстовые колонки в числовые
        encoded_cols = []
        for col in features + [target]:
            if df_train[col].dtype == 'object' or pd.api.types.is_string_dtype(df_train[col]):
                try:
                    # Пробуем конвертировать в числа
                    numeric_vals = pd.to_numeric(df_train[col], errors='coerce')
                    non_null_before = df_train[col].notna().sum()
                    non_null_after = numeric_vals.notna().sum()

                    if non_null_after > non_null_before * 0.5:
                        # Большинство значений можно конвертировать в числа
                        df_train[col] = numeric_vals
                        print(f"Converted '{col}' to numeric ({non_null_after}/{non_null_before} values)")
                    else:
                        # Это категориальная колонка - используем label encoding
                        from sklearn.preprocessing import LabelEncoder
                        le = LabelEncoder()
                        mask = df_train[col].notna()
                        df_train.loc[mask, col] = le.fit_transform(df_train.loc[mask, col].astype(str))
                        df_train[col] = pd.to_numeric(df_train[col], errors='coerce')
                        encoded_cols.append(col)
                        print(f"Label encoded '{col}' ({len(le.classes_)} unique values)")
                except Exception as e:
                    print(f"Could not convert '{col}': {e}")
                    raise HTTPException(
                        status_code=400,
                        detail=f"Column '{col}' is text/categorical and cannot be auto-converted. Please encode it first."
                    )

        # Удаляем строки с NaN
        before_rows = len(df_train)
        df_train = df_train.dropna()
        after_rows = len(df_train)
        print(f"Rows after dropping NaN: {after_rows} (removed {before_rows - after_rows})")

        if len(df_train) < 10:
            raise HTTPException(status_code=400,
                                detail=f"Not enough data after cleaning. Only {len(df_train)} rows left. Need at least 10.")

        # Разделяем на X и y
        X = df_train[features]
        y = df_train[target]

        print(f"X shape: {X.shape}, y shape: {y.shape}")

        # Разделяем на train/test
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

        # Обучаем модель
        model = None
        metrics = {}

        if model_type == "linear":
            model, metrics = regression_service.train_linear_regression(X_train, X_test, y_train, y_test)
        elif model_type == "ridge":
            alpha = parameters.get("alpha", 1.0)
            model, metrics = regression_service.train_ridge_regression(X_train, X_test, y_train, y_test, alpha)
        elif model_type == "lasso":
            alpha = parameters.get("alpha", 1.0)
            model, metrics = regression_service.train_lasso_regression(X_train, X_test, y_train, y_test, alpha)
        elif model_type == "polynomial":
            degree = parameters.get("degree", 2)
            model, metrics = regression_service.train_polynomial_regression(X_train, X_test, y_train, y_test, degree)
        else:
            raise HTTPException(status_code=400, detail=f"Unknown model type: {model_type}")

        print(f"Metrics: {metrics}")

        # Сохраняем модель
        model_path = regression_service.save_model(model, f"{dataset_id}_{model_name}")

        # Сохраняем в БД
        trained_model = TrainedModel(
            name=model_name,
            model_type=model_type,
            target_column=target,
            feature_columns=features,
            parameters=parameters,
            metrics=metrics,
            model_path=model_path,
            dataset_id=dataset_id,
            test_size=test_size
        )

        db.add(trained_model)
        db.commit()
        db.refresh(trained_model)

        # Графики
        y_pred = regression_service.make_prediction(model, X_test, features)
        residuals_plot = regression_service.plot_residuals(y_test, y_pred, model_name)

        feature_importance_plot = None
        if 'coefficients' in metrics:
            feature_importance_plot = regression_service.plot_feature_importance(
                metrics['coefficients'], model_name
            )

        message = f"Model trained. R² = {metrics.get('r2', 0):.4f}"
        if encoded_cols:
            message += f". Auto-encoded columns: {', '.join(encoded_cols)}"

        return JSONResponse(content={
            "status": "success",
            "model_id": trained_model.id,
            "metrics": metrics,
            "residuals_plot": residuals_plot,
            "feature_importance_plot": feature_importance_plot,
            "encoded_columns": encoded_cols,
            "message": message
        })

    except HTTPException:
        raise
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/{model_id}", response_class=HTMLResponse)
async def model_detail(
        request: Request,
        model_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Детали обученной модели"""
    print(f"\n{'=' * 50}")
    print(f"MODEL DETAIL called for model {model_id}")

    model = db.query(TrainedModel).join(Dataset).join(Project).filter(
        TrainedModel.id == model_id,
        Project.owner_id == user.id
    ).first()

    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    dataset = model.dataset
    print(f"Dataset: {dataset.name}, file: {dataset.file_path}")
    print(f"Model type: {model.model_type}")
    print(f"Target: {model.target_column}")
    print(f"Features: {model.feature_columns}")
    print(f"Metrics: {model.metrics}")

    residuals_plot = None
    feature_importance_plot = None

    try:
        # Загружаем данные
        df = data_service.load_dataframe(dataset.file_path, dataset.file_format)
        print(f"Data loaded: {df.shape}")
        print(f"Columns: {df.columns.tolist()[:10]}...")

        features = model.feature_columns
        target = model.target_column

        # Проверяем колонки
        available_features = [f for f in features if f in df.columns]
        print(f"Available features: {available_features}")
        print(f"Target exists: {target in df.columns}")

        if target not in df.columns:
            print(f"ERROR: Target '{target}' not in columns!")
        elif not available_features:
            print(f"ERROR: No features available!")
        else:
            df_clean = df[available_features + [target]].copy()
            print(f"Clean data shape: {df_clean.shape}")
            print(f"Dtypes before encoding:\n{df_clean.dtypes}")

            # Кодируем текстовые колонки
            for col in available_features + [target]:
                if df_clean[col].dtype == 'object':
                    print(f"Encoding column '{col}'...")
                    try:
                        numeric_vals = pd.to_numeric(df_clean[col], errors='coerce')
                        non_null = numeric_vals.notna().sum()
                        if non_null > len(df_clean) * 0.5:
                            df_clean[col] = numeric_vals
                            print(f"  -> Converted to numeric ({non_null} values)")
                        else:
                            from sklearn.preprocessing import LabelEncoder
                            le = LabelEncoder()
                            mask = df_clean[col].notna()
                            df_clean.loc[mask, col] = le.fit_transform(df_clean.loc[mask, col].astype(str))
                            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
                            print(f"  -> Label encoded ({len(le.classes_)} classes)")
                    except Exception as e:
                        print(f"  -> Encoding failed: {e}")

            # Удаляем NaN
            before = len(df_clean)
            df_clean = df_clean.dropna()
            print(f"Rows after dropna: {len(df_clean)} (removed {before - len(df_clean)})")

            if len(df_clean) >= 10:
                X = df_clean[available_features]
                y = df_clean[target]
                print(f"X: {X.shape}, y: {y.shape}")

                # Загружаем модель
                if model.model_path and os.path.exists(model.model_path):
                    print(f"Loading model from: {model.model_path}")
                    loaded_model = regression_service.load_model(model.model_path)
                    print(f"Model loaded: {type(loaded_model)}")

                    try:
                        y_pred = regression_service.make_prediction(loaded_model, X, available_features)
                        print(f"Predictions: {y_pred[:5]}")

                        # График остатков
                        residuals_plot = regression_service.plot_residuals(y, y_pred, model.name)
                        print(
                            f"Residuals plot: {'OK' if residuals_plot else 'FAILED'} (len={len(residuals_plot) if residuals_plot else 0})")
                    except Exception as e:
                        print(f"Prediction error: {e}")
                        import traceback
                        traceback.print_exc()
                else:
                    print(f"Model file not found: {model.model_path}")

                # График важности
                if model.metrics and model.metrics.get('coefficients'):
                    try:
                        feature_importance_plot = regression_service.plot_feature_importance(
                            model.metrics['coefficients'], model.name
                        )
                        print(f"Feature importance plot: {'OK' if feature_importance_plot else 'FAILED'}")
                    except Exception as e:
                        print(f"Feature importance error: {e}")
                else:
                    print("No coefficients in metrics")
            else:
                print(f"Not enough data: {len(df_clean)} rows (need >= 10)")
    except Exception as e:
        print(f"GLOBAL ERROR: {e}")
        import traceback
        traceback.print_exc()

    print(f"Residuals plot: {'Yes' if residuals_plot else 'No'}")
    print(f"Feature importance plot: {'Yes' if feature_importance_plot else 'No'}")
    print(f"{'=' * 50}\n")

    return templates.TemplateResponse("analysis/model_detail.html", {
        "request": request,
        "user": user,
        "model": model,
        "dataset": dataset,
        "metrics": model.metrics,
        "residuals_plot": residuals_plot,
        "feature_importance_plot": feature_importance_plot
    })


@router.get("/{dataset_id}/models", response_class=HTMLResponse)
async def models_list(
        request: Request,
        dataset_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Список моделей для датасета"""
    dataset = db.query(Dataset).join(Project).filter(
        Dataset.id == dataset_id,
        Project.owner_id == user.id
    ).first()

    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    models = db.query(TrainedModel).filter(
        TrainedModel.dataset_id == dataset_id
    ).order_by(TrainedModel.created_at.desc()).all()

    return templates.TemplateResponse("analysis/models_list.html", {
        "request": request,
        "user": user,
        "dataset": dataset,
        "models": models
    })


@router.post("/models/{model_id}/predict")
async def make_prediction(
        request: Request,
        model_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Создание предсказания"""
    model = db.query(TrainedModel).join(Dataset).join(Project).filter(
        TrainedModel.id == model_id,
        Project.owner_id == user.id
    ).first()

    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    try:
        data = await request.json()
        input_data = data.get("data", {})

        # Создаем DataFrame из входных данных
        input_df = pd.DataFrame([input_data])

        # Загружаем модель
        loaded_model = regression_service.load_model(model.model_path)

        # Делаем предсказание
        prediction = regression_service.make_prediction(
            loaded_model, input_df, model.feature_columns
        )

        # Сохраняем предсказание в БД
        prediction_record = ModelPrediction(
            model_id=model_id,
            dataset_id=model.dataset_id,
            prediction_data=input_data,
            prediction_result={"prediction": float(prediction[0])}
        )

        db.add(prediction_record)
        db.commit()

        return JSONResponse(content={
            "status": "success",
            "prediction": float(prediction[0]),
            "input_data": input_data
        })

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/models/{model_id}/delete")
async def delete_model(
        request: Request,
        model_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Удаление модели"""
    model = db.query(TrainedModel).join(Dataset).join(Project).filter(
        TrainedModel.id == model_id,
        Project.owner_id == user.id
    ).first()

    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    dataset_id = model.dataset_id

    # Удаляем файл модели
    import os
    if model.model_path and os.path.exists(model.model_path):
        os.remove(model.model_path)

    db.delete(model)
    db.commit()

    return RedirectResponse(
        url=f"/analysis/{dataset_id}/models",
        status_code=status.HTTP_302_FOUND
    )


@router.get("/{dataset_id}/test-train", response_class=HTMLResponse)
async def test_train_page(
        request: Request,
        dataset_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Тестовая страница (с авторизацией)"""
    dataset = db.query(Dataset).join(Project).filter(
        Dataset.id == dataset_id,
        Project.owner_id == user.id
    ).first()

    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    df = data_service.load_dataframe(dataset.file_path, dataset.file_format)
    numeric_columns = df.select_dtypes(include=['float64', 'int64']).columns.tolist()

    return templates.TemplateResponse("analysis/test_train.html", {
        "request": request,
        "user": user,
        "dataset": dataset,
        "numeric_columns": numeric_columns
    })


@router.get("/models/{model_id}/predict", response_class=HTMLResponse)
async def predict_page(
        request: Request,
        model_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Страница для создания предсказаний"""
    model = db.query(TrainedModel).join(Dataset).join(Project).filter(
        TrainedModel.id == model_id,
        Project.owner_id == user.id
    ).first()

    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    return templates.TemplateResponse("analysis/predict.html", {
        "request": request,
        "user": user,
        "model": model
    })

@router.post("/models/{model_id}/batch-predict")
async def batch_predict(
        request: Request,
        model_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Пакетное предсказание из CSV файла"""
    model = db.query(TrainedModel).join(Dataset).join(Project).filter(
        TrainedModel.id == model_id,
        Project.owner_id == user.id
    ).first()

    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    try:
        form = await request.form()
        file = form.get("file")

        if not file:
            raise HTTPException(status_code=400, detail="No file uploaded")

        # Читаем CSV
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))

        # Проверяем наличие нужных колонок
        missing = [f for f in model.feature_columns if f not in df.columns]
        if missing:
            raise HTTPException(status_code=400, detail=f"Missing columns: {missing}")

        # Загружаем модель
        loaded_model = regression_service.load_model(model.model_path)

        # Делаем предсказания
        X = df[model.feature_columns].fillna(0)
        predictions = loaded_model.predict(X)

        results = []
        for i, pred in enumerate(predictions):
            results.append({
                "input": df.iloc[i][model.feature_columns].to_dict(),
                "prediction": float(pred)
            })

        return JSONResponse(content={
            "status": "success",
            "predictions": results,
            "columns": model.feature_columns,
            "count": len(results)
        })

    except Exception as e:
        print(f"Batch prediction error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


from app.services.auto_ml_service import AutoMLService

auto_ml_service = AutoMLService()


@router.get("/{dataset_id}/auto-train", response_class=HTMLResponse)
async def auto_train_page(
        request: Request,
        dataset_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Страница автоматического обучения"""
    dataset = db.query(Dataset).join(Project).filter(
        Dataset.id == dataset_id,
        Project.owner_id == user.id
    ).first()

    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    df = data_service.load_dataframe(dataset.file_path, dataset.file_format)
    all_columns = df.columns.tolist()

    # Типы колонок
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

    # Рекомендуем числовые колонки как целевую переменную
    numeric_cols = [c for c in all_columns if column_types.get(c) in ['numeric', 'integer']]

    return templates.TemplateResponse("analysis/auto_train.html", {
        "request": request,
        "user": user,
        "dataset": dataset,
        "all_columns": all_columns,
        "numeric_columns": numeric_cols,
        "column_types": column_types
    })


@router.post("/{dataset_id}/auto-train")
async def execute_auto_train(
        request: Request,
        dataset_id: int,
        user: User = Depends(require_auth),
        db: Session = Depends(get_db)
):
    """Запуск автоматического обучения"""
    print("=" * 60)
    print(f"AUTO ML started for dataset {dataset_id}")
    print("=" * 60)

    dataset = db.query(Dataset).join(Project).filter(
        Dataset.id == dataset_id,
        Project.owner_id == user.id
    ).first()

    if not dataset:
        raise HTTPException(status_code=404, detail="Dataset not found")

    try:
        data = await request.json()
        target = data.get("target")
        features = data.get("features", [])
        test_size = data.get("test_size", 0.2)

        if not target:
            raise HTTPException(status_code=400, detail="Выберите целевую переменную")

        print(f"Target: {target}")
        print(f"Features selected: {len(features)}")

        # Загружаем данные
        df = data_service.load_dataframe(dataset.file_path, dataset.file_format)
        print(f"Data loaded: {df.shape}")

        # Если признаки не выбраны — используем все числовые кроме target
        if not features:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            features = [c for c in numeric_cols if c != target]
            print(f"Auto-selected features: {features}")

        if not features:
            raise HTTPException(status_code=400, detail="Нет признаков для обучения")

        # Шаг 1: Автоматическая подготовка данных
        print("\n=== Step 1: Data Preparation ===")
        X, y, prep_report = auto_ml_service.auto_prepare_data(df, target, features)
        print(f"Prepared: X={X.shape}, y={y.shape}")

        # Шаг 2: Разделение на train/test
        print("\n=== Step 2: Train/Test Split ===")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        print(f"Train: {X_train.shape}, Test: {X_test.shape}")

        # Шаг 3: Обучение всех моделей
        print("\n=== Step 3: Training Models ===")
        all_results = auto_ml_service.train_all_models(
            X_train, X_test, y_train, y_test, features
        )
        print(f"Trained {len(all_results)} models")

        if not all_results:
            raise HTTPException(status_code=500, detail="Не удалось обучить ни одну модель")

        # Шаг 4: Выбор лучшей модели
        print("\n=== Step 4: Selecting Best Model ===")
        best_model = auto_ml_service.get_best_model(all_results, metric='r2')
        print(f"Best model: {best_model['model_name']} (R²={best_model['metrics']['r2']:.4f})")

        # Шаг 5: Генерация сравнительной таблицы
        comparison_df = auto_ml_service.generate_comparison_table(all_results)
        comparison_html = comparison_df.to_html(
            classes='table table-striped table-hover table-sm',
            index=False,
            escape=False
        )

        # Шаг 6: Сохранение лучшей модели
        model_path = auto_ml_service.save_best_model(
            best_model['model'],
            best_model['model_name'].replace(' ', '_'),
            dataset_id
        )

        # Сохраняем в БД
        trained_model = TrainedModel(
            name=f"Auto: {best_model['model_name']}",
            model_type=best_model['model_type'],
            target_column=target,
            feature_columns=features,
            parameters=best_model.get('parameters', {}),
            metrics=best_model['metrics'],
            model_path=model_path,
            dataset_id=dataset_id,
            test_size=test_size
        )

        db.add(trained_model)
        db.commit()
        db.refresh(trained_model)

        # Подготовка результатов
        response = {
            "status": "success",
            "model_id": trained_model.id,
            "best_model": {
                "name": best_model['model_name'],
                "type": best_model['model_type'],
                "metrics": best_model['metrics'],
                "coefficients": best_model.get('coefficients', {}),
                "intercept": best_model.get('intercept', 0)
            },
            "all_models": [
                {
                    "name": r['model_name'],
                    "type": r['model_type'],
                    "metrics": r['metrics'],
                    "parameters": r.get('parameters', {})
                }
                for r in all_results
            ],
            "comparison_table": comparison_html,
            "preprocessing_report": prep_report,
            "total_models_trained": len(all_results),
            "message": f"Обучено {len(all_results)} моделей. Лучшая: {best_model['model_name']} (R² = {best_model['metrics']['r2']:.4f})"
        }

        print("\n=== Auto ML Complete ===")
        print(f"Best R²: {best_model['metrics']['r2']:.4f}")

        return JSONResponse(content=response)

    except HTTPException:
        raise
    except Exception as e:
        print(f"Auto ML error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
