from sqlalchemy import Column, Integer, String, Boolean, DateTime, Float, Text, JSON, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from datetime import datetime
from app.database import Base


class Project(Base):
    __tablename__ = "projects"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), nullable=False)
    description = Column(Text)
    owner_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # Relationships
    owner = relationship("User", back_populates="projects")
    datasets = relationship("Dataset", back_populates="project", cascade="all, delete-orphan")


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), nullable=False)
    original_filename = Column(String(500), nullable=False)
    file_path = Column(String(1000), nullable=False)
    file_format = Column(String(10), nullable=False)  # csv, xlsx
    file_size = Column(Integer)  # in bytes
    rows_count = Column(Integer)
    columns_count = Column(Integer)
    columns_info = Column(JSON, nullable=True)  # информация о колонках
    statistics = Column(JSON, nullable=True)  # базовая статистика
    missing_values = Column(JSON, nullable=True)  # информация о пропусках
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # Relationships
    project = relationship("Project", back_populates="datasets")
    models = relationship("TrainedModel", back_populates="dataset", cascade="all, delete-orphan")
    predictions = relationship("ModelPrediction", back_populates="dataset", cascade="all, delete-orphan")


class TrainedModel(Base):
    __tablename__ = "trained_models"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(200), nullable=False)
    model_type = Column(String(50), nullable=False)  # linear, ridge, lasso, polynomial
    target_column = Column(String(200), nullable=False)
    feature_columns = Column(JSON, nullable=False)
    parameters = Column(JSON, nullable=True)  # параметры модели
    metrics = Column(JSON, nullable=True)  # метрики качества
    model_path = Column(String(1000))  # путь к файлу модели
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=False)
    test_size = Column(Float, default=0.2)
    random_state = Column(Integer, default=42)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    dataset = relationship("Dataset", back_populates="models")
    predictions = relationship("ModelPrediction", back_populates="model", cascade="all, delete-orphan")


class ModelPrediction(Base):
    __tablename__ = "model_predictions"

    id = Column(Integer, primary_key=True, index=True)
    model_id = Column(Integer, ForeignKey("trained_models.id"), nullable=False)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=False)
    prediction_data = Column(JSON, nullable=True)  # входные данные для предсказания
    prediction_result = Column(JSON, nullable=True)  # результаты предсказания
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Relationships
    model = relationship("TrainedModel", back_populates="predictions")
    dataset = relationship("Dataset", back_populates="predictions")