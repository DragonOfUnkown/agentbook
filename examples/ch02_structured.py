"""Section 2.5: three ways to get structure, partial streaming, and bounded repair."""

from __future__ import annotations

from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
from pydantic import BaseModel, Field

from agentbook.structured import structured_with_repair
from agentbook.testing import ScriptedChatModel, tool_reply


class Capital(BaseModel):
    """The capital city of a country."""

    city: str = Field(description="Name of the capital city.")
    confidence: float = Field(description="Probability from 0.0 to 1.0 that the city is right.")


def prompted_parser() -> None:
    """Generation 1: format instructions in the prompt, validation after the fact."""
    parser = PydanticOutputParser(pydantic_object=Capital)
    print(parser.get_format_instructions()[:110], "...")
    model = ScriptedChatModel.of('```json\n{"city": "Ottawa", "confidence": 0.97}\n```')
    print("parsed:", (model | parser).invoke("Capital of Canada? " + parser.get_format_instructions()))


def partial_json_stream() -> None:
    """JsonOutputParser re-parses the growing buffer and yields partial objects."""
    model = ScriptedChatModel.of('{"city": "Ottawa", "confidence": 0.97}')
    for partial in (model | JsonOutputParser()).stream("Capital of Canada as JSON"):
        print("partial:", partial)


def raw_and_error() -> None:
    """include_raw=True turns a parse failure into data instead of an exception."""
    model = ScriptedChatModel.of(tool_reply("Capital", {"city": "Ottawa"}))  # confidence missing
    result = model.with_structured_output(Capital, include_raw=True).invoke("Capital of Canada?")
    print("parsed:", result["parsed"], "| error:", type(result["parsing_error"]).__name__)


def repaired() -> None:
    """Bounded repair: the second attempt sees the first attempt's validation error."""
    model = ScriptedChatModel.of(
        tool_reply("Capital", {"city": "Ottawa"}),
        tool_reply("Capital", {"city": "Ottawa", "confidence": 0.97}),
    )
    print("repaired:", structured_with_repair(model, Capital).invoke("Capital of Canada?"))
    print("feedback sent:", model.received[1][-1].content[:90], "...")


if __name__ == "__main__":
    prompted_parser()
    partial_json_stream()
    raw_and_error()
    repaired()
