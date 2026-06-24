"""
Сервис автоматического машинного обучения.
Выполняет полный цикл: очистка данных → кодирование → обучение нескольких моделей → выбор лучшей.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler, LabelEncoder, PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline
from typing import Dict, Any, List, Tuple, Optional
import joblib
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')


class AutoMLService:
    """Сервис автоматической подготовки данных и обучения моделей"""

    def __init__(self):
        self.models_dir = Path("trained_models")
        self.models_dir.mkdir(exist_ok=True)
        self.preprocessing_log = []

    def auto_prepare_data(self, df: pd.DataFrame, target: str,
                          features: List[str]) -> Tuple[pd.DataFrame, pd.Series, Dict]:
        """
        Автоматическая подготовка данных:
        1. Удаление дубликатов
        2. Обработка пропусков (медиана для чисел, мода для категорий)
        3. Удаление выбросов (IQR)
        4. Кодирование категориальных признаков (Label Encoding)
        5. Масштабирование числовых признаков (StandardScaler)

        Returns:
            X_processed, y_processed, report
        """
        report = {
            "original_shape": df.shape,
            "steps": []
        }

        # Копируем данные
        data = df[features + [target]].copy()

        # Шаг 1: Удаление дубликатов
        before = len(data)
        data = data.drop_duplicates()
        removed_duplicates = before - len(data)
        if removed_duplicates > 0:
            report["steps"].append({
                "step": "Удаление дубликатов",
                "description": f"Удалено {removed_duplicates} повторяющихся строк",
                "before": before,
                "after": len(data)
            })

        # Шаг 2: Обработка пропущенных значений
        missing_before = data.isnull().sum().sum()
        if missing_before > 0:
            for col in data.columns:
                if data[col].isnull().sum() > 0:
                    if pd.api.types.is_numeric_dtype(data[col]):
                        # Числовые - заполняем медианой
                        median_val = data[col].median()
                        data[col].fillna(median_val, inplace=True)
                    else:
                        # Категориальные - заполняем модой
                        mode_val = data[col].mode()
                        if not mode_val.empty:
                            data[col].fillna(mode_val[0], inplace=True)
                        else:
                            data[col].fillna("Unknown", inplace=True)

            report["steps"].append({
                "step": "Обработка пропусков",
                "description": f"Заполнено {missing_before} пропущенных значений (медиана для чисел, мода для категорий)",
                "missing_count": int(missing_before)
            })

        # Шаг 3: Удаление выбросов (только для числовых колонок)
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        if target in numeric_cols:
            numeric_cols.remove(target)  # Не трогаем целевую переменную

        outliers_removed = 0
        for col in numeric_cols:
            Q1 = data[col].quantile(0.25)
            Q3 = data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            before = len(data)
            data = data[(data[col] >= lower) & (data[col] <= upper)]
            outliers_removed += before - len(data)

        if outliers_removed > 0:
            report["steps"].append({
                "step": "Удаление выбросов",
                "description": f"Удалено {outliers_removed} строк с выбросами (метод IQR)",
                "outliers_removed": int(outliers_removed)
            })

        # Шаг 4: Кодирование категориальных признаков
        encoded_cols = []
        for col in data.columns:
            if col == target:
                continue
            if not pd.api.types.is_numeric_dtype(data[col]):
                le = LabelEncoder()
                mask = data[col].notna()
                data.loc[mask, col] = le.fit_transform(data.loc[mask, col].astype(str))
                encoded_cols.append({
                    "column": col,
                    "unique_values": len(le.classes_),
                    "method": "Label Encoding"
                })

        if encoded_cols:
            report["steps"].append({
                "step": "Кодирование категориальных признаков",
                "description": f"Закодировано {len(encoded_cols)} категориальных признаков",
                "details": encoded_cols
            })

        # Кодируем целевую переменную если нужно
        if not pd.api.types.is_numeric_dtype(data[target]):
            le_target = LabelEncoder()
            data[target] = le_target.fit_transform(data[target].astype(str))
            report["steps"].append({
                "step": "Кодирование целевой переменной",
                "description": f"Целевая переменная '{target}' закодирована (Label Encoding)"
            })

        # Шаг 5: Масштабирование
        scaler = StandardScaler()
        feature_cols = [c for c in data.columns if c != target]
        data[feature_cols] = scaler.fit_transform(data[feature_cols])

        report["steps"].append({
            "step": "Масштабирование признаков",
            "description": "Признаки приведены к единому масштабу (StandardScaler: mean=0, std=1)"
        })

        # Финальный отчет
        report["final_shape"] = data.shape
        report["rows_removed"] = report["original_shape"][0] - data.shape[0]
        report["rows_remaining"] = data.shape[0]

        # Разделяем X и y
        X = data[[c for c in data.columns if c != target]]
        y = data[target]

        return X, y, report

    def train_all_models(self, X_train, X_test, y_train, y_test,
                         features: List[str]) -> List[Dict]:
        """
        Обучение нескольких моделей и сравнение результатов.
        Модели: Linear, Ridge (3 alpha), Lasso (3 alpha), Polynomial (2 степени)
        """
        results = []

        # 1. Линейная регрессия
        try:
            model = LinearRegression()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            results.append({
                "model_name": "Линейная регрессия",
                "model_type": "linear",
                "model": model,
                "parameters": {},
                "metrics": {
                    "r2": float(r2_score(y_test, y_pred)),
                    "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
                    "mae": float(mean_absolute_error(y_test, y_pred)),
                    "mse": float(mean_squared_error(y_test, y_pred))
                },
                "coefficients": dict(zip(features, model.coef_.tolist())) if len(features) == len(model.coef_) else {},
                "intercept": float(model.intercept_)
            })
        except Exception as e:
            print(f"Linear regression failed: {e}")

        # 2. Ridge регрессия с разными alpha
        for alpha in [0.01, 0.1, 1.0, 10.0]:
            try:
                model = Ridge(alpha=alpha)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

                results.append({
                    "model_name": f"Ridge регрессия (α={alpha})",
                    "model_type": "ridge",
                    "model": model,
                    "parameters": {"alpha": alpha},
                    "metrics": {
                        "r2": float(r2_score(y_test, y_pred)),
                        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
                        "mae": float(mean_absolute_error(y_test, y_pred)),
                        "mse": float(mean_squared_error(y_test, y_pred))
                    },
                    "coefficients": dict(zip(features, model.coef_.tolist())) if len(features) == len(
                        model.coef_) else {},
                    "intercept": float(model.intercept_)
                })
            except Exception as e:
                print(f"Ridge (alpha={alpha}) failed: {e}")

        # 3. Lasso регрессия с разными alpha
        for alpha in [0.001, 0.01, 0.1, 1.0]:
            try:
                model = Lasso(alpha=alpha, max_iter=5000)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)

                results.append({
                    "model_name": f"Lasso регрессия (α={alpha})",
                    "model_type": "lasso",
                    "model": model,
                    "parameters": {"alpha": alpha},
                    "metrics": {
                        "r2": float(r2_score(y_test, y_pred)),
                        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
                        "mae": float(mean_absolute_error(y_test, y_pred)),
                        "mse": float(mean_squared_error(y_test, y_pred))
                    },
                    "coefficients": dict(zip(features, model.coef_.tolist())) if len(features) == len(
                        model.coef_) else {},
                    "intercept": float(model.intercept_)
                })
            except Exception as e:
                print(f"Lasso (alpha={alpha}) failed: {e}")

        # 4. Полиномиальная регрессия (только если признаков <= 10)
        if len(features) <= 10:
            for degree in [2]:
                try:
                    poly = PolynomialFeatures(degree=degree, include_bias=False)
                    X_train_poly = poly.fit_transform(X_train)
                    X_test_poly = poly.transform(X_test)

                    model = LinearRegression()
                    model.fit(X_train_poly, y_train)
                    y_pred = model.predict(X_test_poly)

                    # Агрегируем важность признаков
                    poly_names = poly.get_feature_names_out(features)
                    importance = {f: 0.0 for f in features}
                    for name, coef in zip(poly_names, model.coef_):
                        for feat in features:
                            if feat in name:
                                importance[feat] += abs(coef)

                    total = sum(importance.values()) or 1
                    importance = {k: v / total for k, v in importance.items()}

                    results.append({
                        "model_name": f"Полиномиальная регрессия (степень={degree})",
                        "model_type": "polynomial",
                        "model": Pipeline([('poly', poly), ('model', model)]),
                        "parameters": {"degree": degree},
                        "metrics": {
                            "r2": float(r2_score(y_test, y_pred)),
                            "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
                            "mae": float(mean_absolute_error(y_test, y_pred)),
                            "mse": float(mean_squared_error(y_test, y_pred))
                        },
                        "coefficients": importance,
                        "intercept": float(model.intercept_),
                        "num_poly_features": len(poly_names)
                    })
                except Exception as e:
                    print(f"Polynomial (degree={degree}) failed: {e}")

        return results

    def get_best_model(self, results: List[Dict], metric: str = 'r2') -> Dict:
        """
        Выбор лучшей модели по заданной метрике.
        Для R² — чем больше, тем лучше.
        Для RMSE, MAE, MSE — чем меньше, тем лучше.
        """
        if not results:
            return None

        if metric in ['r2']:
            return max(results, key=lambda x: x['metrics'].get(metric, -float('inf')))
        else:
            return min(results, key=lambda x: x['metrics'].get(metric, float('inf')))

    def generate_comparison_table(self, results: List[Dict]) -> pd.DataFrame:
        """Генерация сравнительной таблицы моделей"""
        rows = []
        for i, r in enumerate(results):
            rows.append({
                "№": i + 1,
                "Модель": r['model_name'],
                "Тип": r['model_type'],
                "R²": f"{r['metrics']['r2']:.4f}",
                "RMSE": f"{r['metrics']['rmse']:.4f}",
                "MAE": f"{r['metrics']['mae']:.4f}",
                "Параметры": str(r.get('parameters', {}))
            })

        df = pd.DataFrame(rows)
        # Сортируем по R² по убыванию
        df['R²_sort'] = [r['metrics']['r2'] for r in results]
        df = df.sort_values('R²_sort', ascending=False).drop(columns=['R²_sort'])
        return df

    def save_best_model(self, model, model_name: str, dataset_id: int) -> str:
        """Сохранение лучшей модели"""
        model_path = self.models_dir / f"auto_best_{dataset_id}_{model_name}.joblib"
        joblib.dump(model, model_path)
        return str(model_path)