from sqlalchemy import Column, Integer, String, Boolean, DateTime, Float, Text, JSON, ForeignKey, Table
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from datetime import datetime
from app.database import Base


class Dataset(Base):
    """Модель датасета"""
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
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # Relationships
    project = relationship("Project", back_populates="datasets")
    models = relationship("TrainedModel", back_populates="dataset", cascade="all, delete-orphan")
    predictions = relationship("ModelPrediction", back_populates="dataset", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Dataset(name='{self.name}', rows={self.rows_count}, cols={self.columns_count})>"

    def to_dict(self):
        """Конвертация в словарь"""
        return {
            "id": self.id,
            "name": self.name,
            "original_filename": self.original_filename,
            "file_format": self.file_format,
            "file_size": self.file_size,
            "rows_count": self.rows_count,
            "columns_count": self.columns_count,
            "columns_info": self.columns_info,
            "project_id": self.project_id,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None
        }