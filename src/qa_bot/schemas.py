"""Output contracts for the Smart Q&A Bot (Section 2.5).

Every field is required and carries a description: descriptions are the model's
field-level instructions, and required-only schemas work with every provider's
strict mode. Range and length rules live in validators, not in JSON Schema
keywords, because providers differ in which keywords they enforce.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, ValidationInfo, field_validator

Category = Literal["factual", "how_to", "comparison", "opinion", "out_of_scope"]


class Triage(BaseModel):
    """Routing decision for one question."""

    category: Category = Field(description="Kind of question. out_of_scope questions are declined.")
    complexity: Literal["simple", "complex"] = Field(
        description="complex when a good answer needs multi-step reasoning or specialist knowledge."
    )
    language: str = Field(description="ISO 639-1 code of the question's language, such as 'en'.")

    @field_validator("language")
    @classmethod
    def _iso_639_1(cls, value: str) -> str:
        code = value.strip().lower()
        if len(code) != 2 or not code.isalpha():
            raise ValueError("language must be a two-letter ISO 639-1 code")
        return code


class QAAnswer(BaseModel):
    """A direct answer plus a self-assessment the bot can act on."""

    answer: str = Field(description="Direct answer in the user's language, at most six sentences.")
    key_points: list[str] = Field(description="Up to five short supporting points; may be empty.")
    confidence: float = Field(description="Probability from 0.0 to 1.0 that the answer is correct and complete.")
    caveats: list[str] = Field(description="Assumptions or limits the user should know; may be empty.")
    follow_up_questions: list[str] = Field(description="Up to three useful follow-up questions; may be empty.")

    @field_validator("answer")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("answer must not be empty")
        return value.strip()

    @field_validator("confidence")
    @classmethod
    def _probability(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")
        return value

    @field_validator("key_points", "follow_up_questions")
    @classmethod
    def _trim(cls, value: list[str], info: ValidationInfo) -> list[str]:
        limit = 5 if info.field_name == "key_points" else 3
        return [item.strip() for item in value if item.strip()][:limit]
