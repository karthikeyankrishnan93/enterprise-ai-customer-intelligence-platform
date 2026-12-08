from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

class CandidateAttributes(BaseModel):
    model_config = ConfigDict(extra="forbid")

    full_name: str | None = None
    email: str | None = None
    phone: str | None = None
    location: str | None = None
    current_role: str | None = None
    years_of_experience: float | None = Field(default=None, ge=0, le=80)
    skills: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)

class DocumentAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_type: Literal["resume", "evaluation", "other"]
    extracted_attributes: dict[str, str | int | float | bool | None] = Field(
        default_factory=dict
    )
    candidate_attributes: CandidateAttributes | None = None
    target_job_title: str | None = None
    suitability_score: float = Field(ge=0, le=100)
    strengths: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    reasoning: str = Field(min_length=10, max_length=5000)

    @field_validator("strengths", "gaps")
    @classmethod
    def validate_list_items(cls, items: list[str]) -> list[str]:
        cleaned = [item.strip() for item in items if item.strip()]
        return cleaned

class DocumentAnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_text: str = Field(min_length=50, max_length=100000)
    target_job_title: str | None = Field(default=None, max_length=200)
    job_description: str | None = Field(default=None, max_length=20000)
    temperature: float = Field(default=0.2, ge=0, le=2)
    top_p: float = Field(default=0.9, gt=0, le=1)

    @field_validator("document_text")
    @classmethod
    def validate_document_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Document text cannot be empty.")
        return value