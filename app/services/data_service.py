import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Union
from pathlib import Path
import json
from datetime import datetime
import hashlib
from fastapi import UploadFile, HTTPException, status
import os
import io


class DataService:
    def __init__(self):
        self.upload_dir = Path("data_uploads")
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.max_file_size = 100 * 1024 * 1024  # 100 MB

    async def save_uploaded_file(self, file: UploadFile, user_id: int = None) -> Dict[str, Any]:
        """Асинхронное сохранение загруженного файла"""
        # Проверка размера файла
        content = await file.read()
        file_size = len(content)

        if file_size > self.max_file_size:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File too large. Maximum size: {self.max_file_size / (1024 * 1024):.1f} MB"
            )

        # Определение формата файла
        filename = file.filename
        file_ext = os.path.splitext(filename)[1].lower()

        if file_ext not in ['.csv', '.xlsx', '.xls']:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file format: {file_ext}"
            )

        # Создание уникального имени файла
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_hash = hashlib.md5(f"{user_id}_{filename}_{timestamp}".encode()).hexdigest()[:10]
        new_filename = f"{timestamp}_{unique_hash}_{filename}"

        # Создание директории пользователя если нужно
        if user_id:
            user_dir = self.upload_dir / str(user_id)
            user_dir.mkdir(exist_ok=True)
            file_path = user_dir / new_filename
        else:
            file_path = self.upload_dir / new_filename

        # Сохранение файла
        with open(file_path, 'wb') as out_file:
            out_file.write(content)

        # Базовая информация о данных
        try:
            df = self.load_dataframe(str(file_path), file_ext)
            rows_count = len(df)
            columns_count = len(df.columns)
            columns_info = self._get_columns_info(df)
        except Exception as e:
            # Удаляем файл если не можем прочитать
            if file_path.exists():
                file_path.unlink()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Error reading file: {str(e)}"
            )

        return {
            "file_path": str(file_path),
            "original_filename": filename,
            "file_format": file_ext[1:],  # убираем точку
            "file_size": file_size,
            "rows_count": rows_count,
            "columns_count": columns_count,
            "columns_info": columns_info
        }

    def load_dataframe(self, file_path: str, file_format: str = None) -> pd.DataFrame:
        """Загрузка датафрейма из файла"""
        if not file_format:
            file_format = os.path.splitext(file_path)[1].lower()

        # Убираем точку если есть
        file_format = file_format.replace('.', '')

        try:
            if file_format == 'csv':
                # Пробуем разные кодировки
                for encoding in ['utf-8', 'latin1', 'cp1251', 'iso-8859-1']:
                    try:
                        return pd.read_csv(file_path, encoding=encoding)
                    except UnicodeDecodeError:
                        continue
                raise ValueError("Could not read CSV with any encoding")

            elif file_format in ['xlsx', 'xls']:
                return pd.read_excel(file_path, engine='openpyxl')
            else:
                raise ValueError(f"Unsupported file format: {file_format}")
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Error loading file: {str(e)}"
            )

    def _get_columns_info(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Получение информации о колонках"""
        columns_info = {}

        for col in df.columns:
            col_data = df[col]

            # Определяем тип данных
            if pd.api.types.is_numeric_dtype(col_data):
                col_type = "numeric"
            elif pd.api.types.is_datetime64_any_dtype(col_data):
                col_type = "datetime"
            elif pd.api.types.is_bool_dtype(col_data):
                col_type = "boolean"
            else:
                col_type = "categorical" if col_data.nunique() < 50 else "text"

            info = {
                "dtype": str(col_data.dtype),
                "type": col_type,
                "unique_values": int(col_data.nunique()),
                "missing_count": int(col_data.isnull().sum()),
                "missing_percentage": float(round((col_data.isnull().sum() / len(df)) * 100, 2)),
                "memory_usage": int(col_data.memory_usage(deep=True))
            }

            if col_type == "numeric":
                try:
                    info.update({
                        "min": float(col_data.min()) if not pd.isna(col_data.min()) else None,
                        "max": float(col_data.max()) if not pd.isna(col_data.max()) else None,
                        "mean": float(col_data.mean()) if not pd.isna(col_data.mean()) else None,
                        "median": float(col_data.median()) if not pd.isna(col_data.median()) else None,
                        "std": float(col_data.std()) if not pd.isna(col_data.std()) else None,
                        "q25": float(col_data.quantile(0.25)),
                        "q75": float(col_data.quantile(0.75)),
                        "skewness": float(col_data.skew()) if len(col_data.dropna()) > 0 else None,
                        "kurtosis": float(col_data.kurtosis()) if len(col_data.dropna()) > 0 else None
                    })
                except:
                    pass
            elif col_type in ["categorical", "text", "boolean"]:
                # Топ-10 значений
                try:
                    value_counts = col_data.value_counts().head(10).to_dict()
                    info["top_values"] = {str(k): int(v) for k, v in value_counts.items()}
                except:
                    info["top_values"] = {}

            columns_info[col] = info

        return columns_info

    def get_data_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Получение сводки о данных"""
        # Информация о пропущенных значениях
        missing = df.isnull().sum()
        missing_pct = (missing / len(df)) * 100

        # Дубликаты
        duplicates = df.duplicated().sum()

        # Информация о колонках
        columns_info = {}
        for col in df.columns:
            col_data = df[col]
            dtype = str(col_data.dtype)

            if pd.api.types.is_numeric_dtype(col_data):
                col_type = "numeric"
            elif pd.api.types.is_datetime64_any_dtype(col_data):
                col_type = "datetime"
            else:
                col_type = "categorical" if col_data.nunique() < 50 else "text"

            columns_info[col] = {
                "dtype": dtype,
                "type": col_type,
                "unique_values": int(col_data.nunique()),
                "missing_count": int(col_data.isnull().sum()),
                "missing_percentage": float(round((col_data.isnull().sum() / len(df)) * 100, 2))
            }

        return {
            "shape": {"rows": len(df), "columns": len(df.columns)},
            "memory_usage": int(df.memory_usage(deep=True).sum()),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "missing_data": {
                "total": int(missing.sum()),
                "percentage": float(round((missing.sum() / (len(df) * len(df.columns))) * 100, 2)),
                "by_column": {
                    col: {
                        "count": int(missing[col]),
                        "percentage": float(round(missing_pct[col], 2))
                    }
                    for col in df.columns
                }
            },
            "duplicates": {
                "count": int(duplicates),
                "percentage": float(round((duplicates / len(df)) * 100, 2)) if len(df) > 0 else 0
            },
            "columns": columns_info
        }

    def get_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Получение статистических метрик"""
        numeric_df = df.select_dtypes(include=[np.number])

        stats = {}
        if not numeric_df.empty:
            # Основные статистики
            describe = numeric_df.describe()
            stats['numeric_stats'] = {
                metric: {
                    col: float(val) if not pd.isna(val) else None
                    for col, val in describe.loc[metric].items()
                }
                for metric in describe.index
            }

            # Асимметрия и эксцесс
            try:
                stats['skewness'] = {
                    col: float(val) if not pd.isna(val) else None
                    for col, val in numeric_df.skew().items()
                }
            except:
                stats['skewness'] = {}

            try:
                stats['kurtosis'] = {
                    col: float(val) if not pd.isna(val) else None
                    for col, val in numeric_df.kurtosis().items()
                }
            except:
                stats['kurtosis'] = {}

            # Корреляционная матрица
            try:
                corr_matrix = numeric_df.corr()
                stats['correlation'] = {
                    col1: {
                        col2: float(val) if not pd.isna(val) else None
                        for col2, val in corr_matrix[col1].items()
                    }
                    for col1 in corr_matrix.columns
                }
            except:
                stats['correlation'] = {}

        return stats

    def detect_outliers(self, df: pd.DataFrame, method: str = 'iqr') -> Dict[str, List]:
        """Обнаружение выбросов"""
        numeric_df = df.select_dtypes(include=[np.number])
        outliers = {}

        for col in numeric_df.columns:
            col_data = numeric_df[col].dropna()

            if len(col_data) == 0:
                outliers[col] = []
                continue

            try:
                if method == 'iqr':
                    Q1 = col_data.quantile(0.25)
                    Q3 = col_data.quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR

                    outlier_mask = (numeric_df[col] < lower_bound) | (numeric_df[col] > upper_bound)
                    outliers[col] = numeric_df[outlier_mask].index.tolist()

                elif method == 'zscore':
                    from scipy import stats
                    z_scores = np.abs(stats.zscore(col_data))
                    outlier_mask = pd.Series(False, index=numeric_df.index)
                    outlier_mask[col_data.index] = z_scores > 3
                    outliers[col] = numeric_df[outlier_mask].index.tolist()
                else:
                    outliers[col] = []
            except:
                outliers[col] = []

        return outliers

    def encode_categorical(self, df: pd.DataFrame, columns: List[str] = None,
                           method: str = 'onehot') -> pd.DataFrame:
        """
        Преобразование категориальных данных в числовые

        Args:
            df: Исходный датафрейм
            columns: Список колонок для преобразования (если None - все текстовые)
            method: Метод кодирования ('onehot', 'label', 'ordinal')

        Returns:
            Преобразованный датафрейм
        """
        result_df = df.copy()

        # Если колонки не указаны, берем все текстовые/категориальные
        if columns is None:
            columns = []
            for col in result_df.columns:
                if result_df[col].dtype == 'object' or pd.api.types.is_categorical_dtype(result_df[col]):
                    if result_df[col].nunique() < 100:  # Не кодируем колонки с >100 уникальных значений
                        columns.append(col)

        print(f"Encoding columns: {columns}")
        print(f"Method: {method}")

        encoded_info = {}

        for col in columns:
            if col not in result_df.columns:
                continue

            try:
                if method == 'onehot':
                    # One-hot encoding
                    dummies = pd.get_dummies(result_df[col], prefix=col, drop_first=True)
                    result_df = pd.concat([result_df, dummies], axis=1)
                    result_df = result_df.drop(columns=[col])
                    encoded_info[col] = {
                        'method': 'onehot',
                        'new_columns': dummies.columns.tolist(),
                        'original_values': result_df[col].unique().tolist() if col in result_df.columns else []
                    }

                elif method == 'label':
                    # Label encoding (каждое уникальное значение → число)
                    from sklearn.preprocessing import LabelEncoder
                    le = LabelEncoder()
                    result_df[col + '_encoded'] = le.fit_transform(result_df[col].astype(str))
                    encoded_info[col] = {
                        'method': 'label',
                        'mapping': dict(zip(le.classes_, le.transform(le.classes_).tolist())),
                        'new_column': col + '_encoded'
                    }

                elif method == 'ordinal':
                    # Ordinal encoding (частотное кодирование)
                    value_counts = result_df[col].value_counts()
                    result_df[col + '_freq'] = result_df[col].map(value_counts)
                    result_df[col + '_freq'] = result_df[col + '_freq'].fillna(0)
                    encoded_info[col] = {
                        'method': 'ordinal',
                        'new_column': col + '_freq',
                        'value_counts': value_counts.to_dict()
                    }

            except Exception as e:
                print(f"Error encoding column {col}: {e}")
                continue

        return result_df, encoded_info

    def filter_data(self, df: pd.DataFrame, filters: List[Dict[str, Any]]) -> pd.DataFrame:
        """Фильтрация данных"""
        result_df = df.copy()

        for filter_item in filters:
            column = filter_item.get("column")
            operation = filter_item.get("operation")
            value = filter_item.get("value")

            if column not in result_df.columns:
                print(f"Column '{column}' not found, skipping filter")
                continue

            print(f"Applying filter: column={column}, op={operation}, value={value}")
            print(f"Column dtype: {result_df[column].dtype}")
            print(f"Sample values: {result_df[column].head(3).tolist()}")

            try:
                if operation == "equals":
                    # Приводим значение к строке для сравнения если колонка текстовая
                    if pd.api.types.is_string_dtype(result_df[column]) or result_df[column].dtype == 'object':
                        result_df = result_df[result_df[column].astype(str).str.strip() == str(value).strip()]
                    elif pd.api.types.is_numeric_dtype(result_df[column]):
                        try:
                            num_val = float(value)
                            result_df = result_df[result_df[column] == num_val]
                        except ValueError:
                            result_df = result_df[result_df[column].astype(str) == str(value)]
                    else:
                        result_df = result_df[result_df[column] == value]

                elif operation == "not_equals":
                    if pd.api.types.is_string_dtype(result_df[column]) or result_df[column].dtype == 'object':
                        result_df = result_df[result_df[column].astype(str).str.strip() != str(value).strip()]
                    elif pd.api.types.is_numeric_dtype(result_df[column]):
                        try:
                            num_val = float(value)
                            result_df = result_df[result_df[column] != num_val]
                        except ValueError:
                            result_df = result_df[result_df[column].astype(str) != str(value)]
                    else:
                        result_df = result_df[result_df[column] != value]

                elif operation == "greater_than":
                    num_val = float(value)
                    result_df = result_df[pd.to_numeric(result_df[column], errors='coerce') > num_val]

                elif operation == "less_than":
                    num_val = float(value)
                    result_df = result_df[pd.to_numeric(result_df[column], errors='coerce') < num_val]

                elif operation == "greater_equal":
                    num_val = float(value)
                    result_df = result_df[pd.to_numeric(result_df[column], errors='coerce') >= num_val]

                elif operation == "less_equal":
                    num_val = float(value)
                    result_df = result_df[pd.to_numeric(result_df[column], errors='coerce') <= num_val]

                elif operation == "between":
                    min_val, max_val = value
                    numeric_col = pd.to_numeric(result_df[column], errors='coerce')
                    result_df = result_df[(numeric_col >= float(min_val)) & (numeric_col <= float(max_val))]

                elif operation == "contains":
                    result_df = result_df[result_df[column].astype(str).str.contains(str(value), na=False, case=False)]

                elif operation == "not_contains":
                    result_df = result_df[~result_df[column].astype(str).str.contains(str(value), na=False, case=False)]

                elif operation == "starts_with":
                    result_df = result_df[result_df[column].astype(str).str.startswith(str(value), na=False)]

                elif operation == "ends_with":
                    result_df = result_df[result_df[column].astype(str).str.endswith(str(value), na=False)]

                elif operation == "is_null":
                    result_df = result_df[result_df[column].isnull()]

                elif operation == "not_null":
                    result_df = result_df[result_df[column].notnull()]

                elif operation == "in_list":
                    if isinstance(value, str):
                        value = [v.strip() for v in value.split(',')]
                    result_df = result_df[result_df[column].astype(str).isin([str(v) for v in value])]

                elif operation == "not_in_list":
                    if isinstance(value, str):
                        value = [v.strip() for v in value.split(',')]
                    result_df = result_df[~result_df[column].astype(str).isin([str(v) for v in value])]

                print(f"Rows after filter: {len(result_df)}")

            except Exception as e:
                print(f"Error applying filter on column {column}: {e}")
                import traceback
                traceback.print_exc()
                continue

        return result_df

    def sort_data(self, df: pd.DataFrame, sort_config: List[Dict[str, Any]]) -> pd.DataFrame:
        """Сортировка данных"""
        if not sort_config:
            return df

        columns = []
        ascending = []

        for sort_item in sort_config:
            col = sort_item.get("column")
            asc = sort_item.get("ascending", True)

            if col in df.columns:
                columns.append(col)
                ascending.append(asc)

        if columns:
            return df.sort_values(by=columns, ascending=ascending)

        return df

    def update_cell(self, df: pd.DataFrame, row_index: int, column: str, new_value: Any) -> pd.DataFrame:
        """Обновление значения в ячейке"""
        if column not in df.columns:
            raise ValueError(f"Column '{column}' not found")

        if row_index < 0 or row_index >= len(df):
            raise ValueError(f"Row index {row_index} out of bounds")

        # Пытаемся привести значение к нужному типу
        try:
            current_dtype = df[column].dtype
            if pd.api.types.is_numeric_dtype(current_dtype):
                if new_value == '' or new_value is None:
                    new_value = np.nan
                else:
                    new_value = float(new_value)
            elif pd.api.types.is_integer_dtype(current_dtype):
                new_value = int(float(new_value))
        except (ValueError, TypeError):
            pass

        df.at[row_index, column] = new_value
        return df

    def save_dataframe(self, df: pd.DataFrame, file_path: str) -> None:
        """Сохранение датафрейма в файл"""
        try:
            if file_path.endswith('.csv'):
                df.to_csv(file_path, index=False, encoding='utf-8')
            elif file_path.endswith(('.xlsx', '.xls')):
                df.to_excel(file_path, index=False, engine='openpyxl')
            else:
                raise ValueError(f"Unsupported format for saving: {file_path}")
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error saving dataframe: {str(e)}"
            )

    def handle_missing_values(self, df: pd.DataFrame, strategy: Dict[str, Any]) -> pd.DataFrame:
        """Обработка пропущенных значений"""
        result_df = df.copy()

        columns_to_handle = strategy.get("columns", df.columns.tolist())
        method = strategy.get("method", "drop")

        if method == "drop":
            result_df = result_df.dropna(subset=columns_to_handle)
        elif method == "fill":
            fill_method = strategy.get("fill_method")
            fill_value = strategy.get("value")

            for col in columns_to_handle:
                if col not in result_df.columns:
                    continue

                if fill_method == "mean":
                    if pd.api.types.is_numeric_dtype(result_df[col]):
                        result_df[col] = result_df[col].fillna(result_df[col].mean())
                elif fill_method == "median":
                    if pd.api.types.is_numeric_dtype(result_df[col]):
                        result_df[col] = result_df[col].fillna(result_df[col].median())
                elif fill_method == "mode":
                    mode_val = result_df[col].mode()
                    if not mode_val.empty:
                        result_df[col] = result_df[col].fillna(mode_val[0])
                elif fill_method == "ffill":
                    result_df[col] = result_df[col].fillna(method='ffill')
                elif fill_method == "bfill":
                    result_df[col] = result_df[col].fillna(method='bfill')
                elif fill_value is not None:
                    result_df[col] = result_df[col].fillna(fill_value)
                else:
                    result_df[col] = result_df[col].fillna("N/A")

        return result_df

    def remove_outliers(self, df: pd.DataFrame, columns: List[str],
                        method: str = 'iqr', threshold: float = 1.5) -> pd.DataFrame:
        """Удаление выбросов"""
        result_df = df.copy()

        for col in columns:
            if col not in result_df.columns:
                continue

            if not pd.api.types.is_numeric_dtype(result_df[col]):
                continue

            col_data = result_df[col].dropna()
            if len(col_data) == 0:
                continue

            try:
                if method == 'iqr':
                    Q1 = col_data.quantile(0.25)
                    Q3 = col_data.quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - threshold * IQR
                    upper_bound = Q3 + threshold * IQR
                    result_df = result_df[
                        (result_df[col].isnull()) |
                        ((result_df[col] >= lower_bound) & (result_df[col] <= upper_bound))
                        ]
                elif method == 'zscore':
                    from scipy import stats
                    z_scores = np.abs(stats.zscore(col_data))
                    valid_indices = col_data.index[z_scores < threshold]
                    result_df = result_df.loc[result_df.index.isin(valid_indices) | result_df[col].isnull()]
            except Exception as e:
                print(f"Error removing outliers from {col}: {e}")
                continue

        return result_df

    def get_data_preview(self, df: pd.DataFrame, rows: int = 100, offset: int = 0,
                         columns: List[str] = None) -> Dict[str, Any]:
        """Получение предпросмотра данных"""
        if columns:
            valid_columns = [col for col in columns if col in df.columns]
            preview_df = df[valid_columns]
        else:
            preview_df = df

        # Применяем пагинацию
        total_rows = len(preview_df)
        start_idx = offset
        end_idx = min(offset + rows, total_rows)

        paginated_df = preview_df.iloc[start_idx:end_idx]

        # Конвертируем DataFrame в список словарей
        # Заменяем NaN на None для корректной JSON сериализации
        data = []
        for _, row in paginated_df.iterrows():
            row_dict = {}
            for col in paginated_df.columns:
                val = row[col]
                if pd.isna(val):
                    row_dict[col] = None
                elif isinstance(val, (np.integer,)):
                    row_dict[col] = int(val)
                elif isinstance(val, (np.floating,)):
                    row_dict[col] = float(val)
                elif isinstance(val, (pd.Timestamp,)):
                    row_dict[col] = val.isoformat()
                else:
                    row_dict[col] = val
            data.append(row_dict)

        return {
            "data": data,
            "total_rows": total_rows,
            "shown_rows": len(data),
            "columns": paginated_df.columns.tolist(),
            "offset": offset,
            "limit": rows
        }