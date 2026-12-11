"""Contracts of the AI Research Assistant (Section 5.4)."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class Finding(BaseModel):
    claim: str = Field(description="One self-contained statement taken from the sources.")
    citations: list[int] = Field(description="Numbers of the sources that support the claim.")


class ResearchNotes(BaseModel):
    """What the answering model returns. Citation numbers refer to the numbered sources."""

    answer: str = Field(description="Two to five sentences that answer the question, with [n] after each claim.")
    findings: list[Finding] = Field(description="The key facts behind the answer, one claim each.")
    answerable: bool = Field(description="False when the sources do not answer the question.")
    follow_up_questions: list[str] = Field(default_factory=list,
                                           description="Up to three questions the sources could also answer.")

    @field_validator("follow_up_questions")
    @classmethod
    def _at_most_three(cls, value: list[str]) -> list[str]:
        return value[:3]

    def cited(self) -> set[int]:
        return {n for f in self.findings for n in f.citations}


class SourceRef(BaseModel):
    number: int
    source: str
    locator: str
    excerpt: str


class ResearchAnswer(BaseModel):
    """What callers receive: the notes with every citation resolved to a real source."""

    question: str
    standalone_question: str
    answer: str
    findings: list[Finding]
    sources: list[SourceRef]
    grounded: bool
    queries: list[str]
    chunks_considered: int
    follow_up_questions: list[str]
