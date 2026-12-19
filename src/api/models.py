from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class MealPlanRequest(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=False)

    goal: str = Field(min_length=1, max_length=1000)
    purpose: str = Field(min_length=1, max_length=500)
    thread_id: UUID | None = None

    @field_validator("goal", "purpose")
    @classmethod
    def require_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must not be blank.")
        return value


class ErrorResponse(BaseModel):
    error: str
    error_code: str
    run_id: str | None = None
    thread_id: str | None = None
