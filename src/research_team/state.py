"""State and contracts of the Multi-Agent Research System (Section 7.6)."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from pydantic import BaseModel, Field


class Plan(BaseModel):
    subquestions: list[str] = Field(min_length=1, max_length=5,
                                    description="Independent questions that together answer the request.")


class Finding(BaseModel):
    subquestion: str = Field(description="The subquestion this finding answers, copied exactly.")
    answer: str = Field(description="What the documents say, in one or two sentences.")
    sources: list[str] = Field(description="Document locations exactly as the search tool printed them.")
    confidence: float = Field(ge=0, le=1, description="0 when the documents do not answer it.")


class Review(BaseModel):
    sufficient: bool = Field(description="True when the findings answer the original question.")
    gaps: list[str] = Field(default_factory=list, max_length=3,
                            description="Follow-up subquestions, only when not sufficient.")


class Section(BaseModel):
    heading: str
    body: str
    sources: list[str]


class Report(BaseModel):
    title: str
    summary: str = Field(description="Three sentences at most.")
    sections: list[Section]
    open_questions: list[str] = Field(default_factory=list)


def merge_findings(current: list[Finding], new: list[Finding]) -> list[Finding]:
    """One finding per subquestion; a later finding replaces an earlier one unless it is less confident."""
    merged = {f.subquestion: f for f in current}
    for finding in new:
        old = merged.get(finding.subquestion)
        if old is None or finding.confidence >= old.confidence:
            merged[finding.subquestion] = finding
    return list(merged.values())


class TeamState(TypedDict):
    question: str
    findings: Annotated[list[Finding], merge_findings]
    pending: list[str]  # subquestions for the next fan-out
    asked: Annotated[list[str], operator.add]  # every subquestion ever sent: no duplicate work
    rounds: int
    report: Report | None


class WorkerTask(TypedDict):  # what one Send delivers: a worker never sees the whole TeamState
    subquestion: str
