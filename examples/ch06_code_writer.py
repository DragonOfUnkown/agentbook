"""Section 6.5: a self-correcting code writer. Generate, test, reflect, fix, at most three attempts."""

from __future__ import annotations

import operator
import re
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agentbook.sandbox import RunResult, run_tests
from agentbook.testing import ScriptedChatModel

GENERATE = ChatPromptTemplate.from_messages([
    ("system", "Write Python that satisfies the spec and passes the tests. "
               "Reply with one ```python fenced block and nothing else."),
    ("human", "Spec:\n{spec}\n\nTests:\n{tests}\n\nReviewer notes so far:\n{feedback}"),
])
REFLECT = ChatPromptTemplate.from_messages([
    ("system", "The code failed its tests. In two sentences, name the bug and the fix. No code."),
    ("human", "Code:\n{code}\n\nTest output:\n{output}"),
])


class CodeState(TypedDict):
    spec: str
    tests: str
    code: str
    attempts: int
    result: RunResult | None
    feedback: Annotated[list[str], operator.add]


def extract_code(reply: str) -> str:
    match = re.search(r"```python\n(.*?)```", reply, re.S)
    return match.group(1) if match else reply


def build_code_writer(coder: BaseChatModel, reviewer: BaseChatModel, *, max_attempts: int = 3) -> CompiledStateGraph:
    generate_chain = GENERATE | coder | StrOutputParser() | extract_code
    reflect_chain = REFLECT | reviewer | StrOutputParser()

    def generate(state: CodeState) -> dict[str, Any]:
        notes = "\n".join(state["feedback"]) or "none"
        code = generate_chain.invoke({"spec": state["spec"], "tests": state["tests"], "feedback": notes})
        return {"code": code, "attempts": state["attempts"] + 1}

    def test(state: CodeState) -> dict[str, Any]:
        return {"result": run_tests(state["code"], state["tests"])}

    def next_step(state: CodeState) -> Literal["reflect", "__end__"]:
        result = state["result"]
        if (result is not None and result.passed) or state["attempts"] >= max_attempts:
            return END  # the attempt budget is part of correctness, not a tuning knob
        return "reflect"

    def reflect(state: CodeState) -> dict[str, Any]:
        assert state["result"] is not None
        return {"feedback": [reflect_chain.invoke({"code": state["code"], "output": state["result"].output})]}

    builder = StateGraph(CodeState)
    builder.add_node("generate", generate)
    builder.add_node("test", test)
    builder.add_node("reflect", reflect)
    builder.add_edge(START, "generate")
    builder.add_edge("generate", "test")
    builder.add_conditional_edges("test", next_step)
    builder.add_edge("reflect", "generate")
    return builder.compile(name="code_writer")


SPEC = "chunk(items, size) splits a list into consecutive lists of at most `size` items."
TESTS = """from solution import chunk


def test_even():
    assert chunk([1, 2, 3, 4], 2) == [[1, 2], [3, 4]]


def test_remainder():
    assert chunk([1, 2, 3], 2) == [[1, 2], [3]]


def test_empty():
    assert chunk([], 3) == []
"""
BUGGY = "def chunk(items, size):\n    return [items[i:i + size] for i in range(0, len(items) - 1, size)]\n"
FIXED = "def chunk(items, size):\n    return [items[i:i + size] for i in range(0, len(items), size)]\n"

if __name__ == "__main__":
    coder = ScriptedChatModel.of(f"```python\n{BUGGY}```", f"```python\n{FIXED}```")
    reviewer = ScriptedChatModel.of("range() stops at len(items) - 1, so a final one-item chunk is lost. "
                                    "Use range(0, len(items), size).")
    final = build_code_writer(coder, reviewer).invoke(
        {"spec": SPEC, "tests": TESTS, "code": "", "attempts": 0, "result": None, "feedback": []}
    )
    print("attempts:", final["attempts"], "| passed:", final["result"].passed)
    print("feedback:", final["feedback"])
    print("first failure:", [line for line in reviewer.received[0][-1].text.splitlines() if "assert" in line][-1])
