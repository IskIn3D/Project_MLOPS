from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: str = Field(
        min_length=1,
        max_length=10_000,
        description="Текст обращения в службу поддержки",
    )


class PredictResponse(BaseModel):
    prediction: str
    confidence: float = Field(ge=0.0, le=1.0)
    model_version: str
    request_id: str


class HealthResponse(BaseModel):
    status: Literal["healthy", "not_ready"]


class VersionResponse(BaseModel):
    app_name: str
    app_version: str
    model_name: str | None
    model_version: str | None
    model_status: Literal["ready", "not_ready"]
