"""Pydantic models: the shape of every API response."""
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_version: str
    model_file_present: bool
    device: str
    disclaimer: str


class PredictResponse(BaseModel):
    analysis_id: int
    predicted_class: str
    pattern_probability: float = Field(ge=0, le=1)
    probabilities: dict[str, float]
    model_version: str
    disclaimer: str


class ExplainResponse(BaseModel):
    pattern_probability: float = Field(ge=0, le=1)
    original_png_b64: str
    overlay_png_b64: str
    note: str
    disclaimer: str


class HistoryItem(BaseModel):
    id: int
    image_filename: str
    created_at: str
    predicted_class: str
    probabilities: dict[str, float]
    model_version: str
    status: str


class DeleteResponse(BaseModel):
    deleted: bool
    id: int