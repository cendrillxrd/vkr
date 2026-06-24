import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
from io import BytesIO
import base64
from typing import Dict, Any, List, Tuple
import joblib
from pathlib import Path


class RegressionService:
    def __init__(self):
        self.models_dir = Path("trained_models")
        self.models_dir.mkdir(exist_ok=True)
        plt.switch_backend('Agg')

    def _figure_to_base64(self, fig) -> str:
        """Конвертация matplotlib фигуры в base64"""
        buf = BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
        return img_base64

    def prepare_data(self, df: pd.DataFrame, target: str,
                     features: List[str], test_size: float = 0.2) -> tuple:
        """Подготовка данных для обучения"""
        print(f"Preparing data - target: {target}, features: {features}")

        # Проверяем, что все колонки существуют
        missing_cols = [col for col in features + [target] if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Columns not found in dataset: {missing_cols}")

        # Выбираем нужные колонки
        X = df[features].copy()
        y = df[target].copy()

        # Удаляем строки с пропущенными значениями
        valid_indices = X.notna().all(axis=1) & y.notna()
        X = X[valid_indices]
        y = y[valid_indices]

        print(f"After removing NaN: X shape={X.shape}, y shape={y.shape}")

        if len(X) == 0:
            raise ValueError("No valid data after removing missing values")

        if len(X) < 10:
            raise ValueError("Not enough data for training (need at least 10 samples)")

        # Заполняем оставшиеся пропуски средними значениями
        X = X.fillna(X.mean())

        # Разделяем на train и test
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )

        print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

        return X_train, X_test, y_train, y_test

    def train_linear_regression(self, X_train, X_test, y_train, y_test) -> Dict:
        """Обучение линейной регрессии"""
        model = LinearRegression()
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        metrics = {
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred),
            'coefficients': dict(zip(X_train.columns, model.coef_)),
            'intercept': model.intercept_
        }

        return model, metrics

    def train_ridge_regression(self, X_train, X_test, y_train, y_test, alpha=1.0) -> Dict:
        """Обучение Ridge регрессии"""
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = Ridge(alpha=alpha)
        model.fit(X_train_scaled, y_train)

        y_pred = model.predict(X_test_scaled)

        metrics = {
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred),
            'coefficients': dict(zip(X_train.columns, model.coef_)),
            'intercept': model.intercept_
        }

        pipeline = Pipeline([
            ('scaler', scaler),
            ('model', model)
        ])

        return pipeline, metrics

    def train_lasso_regression(self, X_train, X_test, y_train, y_test, alpha=1.0) -> Dict:
        """Обучение Lasso регрессии"""
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = Lasso(alpha=alpha)
        model.fit(X_train_scaled, y_train)

        y_pred = model.predict(X_test_scaled)

        metrics = {
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred),
            'coefficients': dict(zip(X_train.columns, model.coef_)),
            'intercept': model.intercept_
        }

        pipeline = Pipeline([
            ('scaler', scaler),
            ('model', model)
        ])

        return pipeline, metrics

    def train_polynomial_regression(self, X_train, X_test, y_train, y_test, degree=2) -> Dict:
        """Обучение полиномиальной регрессии"""
        poly = PolynomialFeatures(degree=degree)
        X_train_poly = poly.fit_transform(X_train)
        X_test_poly = poly.transform(X_test)

        model = LinearRegression()
        model.fit(X_train_poly, y_train)

        y_pred = model.predict(X_test_poly)

        metrics = {
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
            'r2': r2_score(y_test, y_pred)
        }

        pipeline = Pipeline([
            ('poly', poly),
            ('model', model)
        ])

        return pipeline, metrics

    def plot_residuals(self, y_test, y_pred, model_name: str) -> str:
        """Построение графиков остатков"""
        residuals = y_test - y_pred

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Residuals vs Predicted
        axes[0, 0].scatter(y_pred, residuals, alpha=0.5)
        axes[0, 0].axhline(y=0, color='r', linestyle='--')
        axes[0, 0].set_xlabel('Predicted Values')
        axes[0, 0].set_ylabel('Residuals')
        axes[0, 0].set_title(f'Residuals vs Predicted - {model_name}')

        # Q-Q plot of residuals
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[0, 1])
        axes[0, 1].set_title('Q-Q Plot of Residuals')

        # Histogram of residuals
        axes[1, 0].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        axes[1, 0].axvline(x=0, color='r', linestyle='--')
        axes[1, 0].set_xlabel('Residuals')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].set_title('Distribution of Residuals')

        # Actual vs Predicted
        axes[1, 1].scatter(y_test, y_pred, alpha=0.5)
        axes[1, 1].plot([y_test.min(), y_test.max()],
                        [y_test.min(), y_test.max()], 'r--', lw=2)
        axes[1, 1].set_xlabel('Actual Values')
        axes[1, 1].set_ylabel('Predicted Values')
        axes[1, 1].set_title('Actual vs Predicted Values')

        plt.tight_layout()
        return self._figure_to_base64(fig)

    def plot_feature_importance(self, coefficients: Dict, model_name: str) -> str:
        """Визуализация важности признаков"""
        features = list(coefficients.keys())
        coef_values = list(coefficients.values())

        # Сортировка по абсолютному значению
        sorted_indices = np.argsort(np.abs(coef_values))
        sorted_features = [features[i] for i in sorted_indices]
        sorted_coefs = [coef_values[i] for i in sorted_indices]

        fig, ax = plt.subplots(figsize=(10, max(6, len(features) * 0.4)))

        colors = ['red' if c < 0 else 'blue' for c in sorted_coefs]
        ax.barh(sorted_features, sorted_coefs, color=colors)
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        ax.set_xlabel('Coefficient Value')
        ax.set_title(f'Feature Importance - {model_name}')

        plt.tight_layout()
        return self._figure_to_base64(fig)

    def save_model(self, model, model_name: str) -> str:
        """Сохранение обученной модели"""
        model_path = self.models_dir / f"{model_name}.joblib"
        joblib.dump(model, model_path)
        return str(model_path)

    def load_model(self, model_path: str):
        """Загрузка обученной модели"""
        return joblib.load(model_path)

    def make_prediction(self, model, data: pd.DataFrame, features: List[str]) -> np.ndarray:
        """Создание прогнозов"""
        X = data[features].fillna(data[features].mean())
        return model.predict(X)