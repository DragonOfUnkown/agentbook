"""Section 2.3: messages, a tool-call round trip, and standard content blocks."""

from __future__ import annotations

from langchain.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain.tools import tool

from agentbook.testing import ScriptedChatModel

DEMO_RATES = {("EUR", "USD"): 1.08, ("USD", "EUR"): 0.93}


@tool
def convert_currency(amount: float, source: str, target: str) -> float:
    """Convert an amount between two ISO 4217 currencies at the demo rate."""
    return round(amount * DEMO_RATES[(source.upper(), target.upper())], 2)


def tool_round_trip() -> list[AnyMessage]:
    """System -> Human -> AI(tool_calls) -> Tool -> AI: the shape every agent loop repeats."""
    model = ScriptedChatModel.of(
        AIMessage(
            content="",
            tool_calls=[{
                "name": "convert_currency",
                "args": {"amount": 120, "source": "EUR", "target": "USD"},
                "id": "call_1",
                "type": "tool_call",
            }],
        ),
        AIMessage("120 EUR is 129.60 USD at the demo rate."),
    ).bind_tools([convert_currency])

    messages: list[AnyMessage] = [
        SystemMessage("Use the tools for any arithmetic on money."),
        HumanMessage("What is 120 EUR in USD?"),
    ]
    ai = model.invoke(messages)
    messages.append(ai)
    for call in ai.tool_calls:
        messages.append(convert_currency.invoke(call))  # ToolCall in, ToolMessage out
    messages.append(model.invoke(messages))
    return messages


def normalized_blocks() -> None:
    """Two providers, two native shapes, one standard view through .content_blocks."""
    from_anthropic = AIMessage(
        content=[
            {"type": "thinking", "thinking": "Convert, then round.", "signature": "sig"},
            {"type": "text", "text": "129.60 USD"},
        ],
        response_metadata={"model_provider": "anthropic"},
    )
    from_openai = AIMessage(
        content=[
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Convert, then round."}]},
            {"type": "text", "text": "129.60 USD"},
        ],
        response_metadata={"model_provider": "openai"},
    )
    for message in (from_anthropic, from_openai):
        blocks = message.content_blocks
        print([b["type"] for b in blocks], "| reasoning:", blocks[0]["reasoning"], "| text:", message.text)


def multimodal_input() -> HumanMessage:
    """Standard blocks also describe input; each provider package translates them."""
    return HumanMessage(content_blocks=[
        {"type": "text", "text": "Summarize the trend in this chart."},
        {"type": "image", "url": "https://example.com/q3-revenue.png"},
    ])


if __name__ == "__main__":
    for message in tool_round_trip():
        print(f"{message.type:>6}: {message.text or message.tool_calls}")
    normalized_blocks()
    print(multimodal_input().content_blocks[1])
