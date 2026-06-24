from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


class ProjectBase(BaseModel):
    """Базовая схема проекта"""
    name: str = Field(..., min_length=1, max_length=200)
    description: Optional[str] = Field(None, max_length=5000)


class ProjectCreate(ProjectBase):
    """Схема для создания проекта"""
    pass


class ProjectUpdate(BaseModel):
    """Схема для обновления проекта"""
    name: Optional[str] = Field(None, min_length=1, max_length=200)
    description: Optional[str] = Field(None, max_length=5000)


class ProjectResponse(ProjectBase):
    """Схема ответа с информацией о проекте"""
    id: int
    owner_id: int
    is_active: bool
    created_at: datetime
    updated_at: Optional[datetime] = None
    datasets_count: Optional[int] = Field(0, description="Number of datasets in project")

    class Config:
        from_attributes = True


class ProjectDetail(ProjectResponse):
    """Детальная информация о проекте"""
    datasets: List['DatasetResponse'] = []
    models_count: Optional[int] = 0


class ColumnInfo(BaseModel):
    """Информация о колонке данных"""
    dtype: str
    type: str
    unique_values: int
    missing_count: int
    missing_percentage: float
    memory_usage: int
    min: Optional[float] = None
    max: Optional[float] = None
    mean: Optional[float] = None
    median: Optional[float] = None
    std: Optional[float] = None
    top_values: Optional[Dict[str, int]] = None


class DatasetBase(BaseModel):
    """Базовая схема датасета"""
    name: str = Field(..., min_length=1, max_length=200)


class DatasetCreate(DatasetBase):
    """Схема для создания датасета"""
    project_id: int


class DatasetResponse(DatasetBase):
    """Схема ответа с информацией о датасете"""
    id: int
    original_filename: str
    file_path: str
    file_format: str
    file_size: Optional[int] = None
    rows_count: Optional[int] = None
    columns_count: Optional[int] = None
    columns_info: Optional[Dict[str, ColumnInfo]] = None
    project_id: int
    created_at: datetime
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class DataFilter(BaseModel):
    """Схема фильтра данных"""
    column: str
    operation: str = Field(..., description="equals, not_equals, greater_than, less_than, etc.")
    value: Any
    logic: Optional[str] = Field("and", description="and/or for combining filters")


class DataSort(BaseModel):
    """Схема сортировки данных"""
    column: str
    ascending: bool = True


class DataQuery(BaseModel):
    """Схема запроса к данным"""
    filters: Optional[List[DataFilter]] = []
    sort: Optional[List[DataSort]] = []
    page: Optional[int] = Field(1, ge=1)
    per_page: Optional[int] = Field(100, ge=1, le=1000)
    columns: Optional[List[str]] = None


class CellUpdate(BaseModel):
    """Схема обновления ячейки"""
    row_index: int
    column: str
    value: Any


class MissingValuesStrategy(BaseModel):
    """Стратегия обработки пропущенных значений"""
    columns: Optional[List[str]] = None
    method: str = Field(..., description="drop, fill")
    fill_method: Optional[str] = Field(None, description="mean, median, mode, ffill, bfill")
    value: Optional[Any] = None


class ModelType(str, Enum):
    """Типы моделей"""
    LINEAR = "linear"
    RIDGE = "ridge"
    LASSO = "lasso"
    POLYNOMIAL = "polynomial"


class ModelTrainConfig(BaseModel):
    """Конфигурация для обучения модели"""
    model_type: ModelType
    target: str
    features: List[str]
    model_name: str = Field(..., min_length=1, max_length=200)
    test_size: float = Field(0.2, ge=0.1, le=0.5)
    parameters: Optional[Dict[str, Any]] = {}

    @validator('features')
    def check_features_not_empty(cls, v):
        if not v:
            raise ValueError('At least one feature must be selected')
        return v

    @validator('features')
    def check_target_not_in_features(cls, v, values):
        if 'target' in values and values['target'] in v:
            raise ValueError('Target variable cannot be in features')
        return v


class ModelMetrics(BaseModel):
    """Метрики модели"""
    mse: Optional[float] = None
    rmse: Optional[float] = None
    mae: Optional[float] = None
    r2: Optional[float] = None
    coefficients: Optional[Dict[str, float]] = None
    intercept: Optional[float] = None


class TrainedModelResponse(BaseModel):
    """Схема ответа с информацией о модели"""
    id: int
    name: str
    model_type: str
    target_column: str
    feature_columns: List[str]
    parameters: Optional[Dict[str, Any]] = None
    metrics: Optional[Dict[str, Any]] = None
    dataset_id: int
    test_size: float
    created_at: datetime

    class Config:
        from_attributes = True


class ModelPredictionRequest(BaseModel):
    """Схема запроса на предсказание"""
    data: Dict[str, Any]


class ModelPredictionResponse(BaseModel):
    """Схема ответа с предсказанием"""
    prediction: float
    input_data: Dict[str, Any]


class TrainModelResponse(BaseModel):
    """Схема ответа на обучение модели"""
    status: str = "success"
    model_id: int
    metrics: ModelMetrics
    residuals_plot: Optional[str] = None
    feature_importance_plot: Optional[str] = None
    message: str


class PlotRequest(BaseModel):
    """Схема запроса на генерацию графика"""
    plot_type: str
    params: Dict[str, Any] = {}


class PlotResponse(BaseModel):
    """Схема ответа с графиком"""
    image: str  # base64 encoded image


class OutlierRemovalRequest(BaseModel):
    """Схема запроса на удаление выбросов"""
    columns: List[str]
    method: str = Field("iqr", description="iqr or zscore")
    threshold: float = Field(1.5, ge=0.5, le=5.0)


class OutlierRemovalResponse(BaseModel):
    """Схема ответа на удаление выбросов"""
    status: str = "success"
    original_rows: int
    removed_rows: int
    remaining_rows: int
    message: str


class DataSummaryResponse(BaseModel):
    """Схема ответа со сводкой о данных"""
    shape: Dict[str, int]
    memory_usage: int
    dtypes: Dict[str, str]
    missing_data: Dict[str, Any]
    duplicates: Dict[str, Any]
    correlations: Optional[Dict[str, Dict[str, float]]] = None


class DataPreviewResponse(BaseModel):
    """Схема ответа с превью данных"""
    data: List[Dict[str, Any]]
    total_rows: int
    shown_rows: int
    columns: List[str]
    offset: int
    limit: int


# Обновление ссылок для избежания циклического импорта
ProjectDetail.update_forward_refs()