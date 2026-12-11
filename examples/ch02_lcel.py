"""Section 2.4: the Runnable protocol end to end, with a deterministic model."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Iterator

from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableGenerator, RunnableLambda

from agentbook.testing import ScriptedChatModel
from agentbook.tracing import TraceTreeHandler

CAPITALS = {
    "France": "Paris is the capital of France. It sits on the Seine.",
    "Japan": "Tokyo is the capital of Japan. Its metro area is the world's largest.",
    "Canada": "Ottawa is the capital of Canada. Many people guess Toronto!",
}


def reply(messages: list[BaseMessage]) -> str:
    country = messages[-1].text.rstrip("?").rsplit(" ", 1)[-1]
    return CAPITALS.get(country, "I don't know.")


prompt = ChatPromptTemplate.from_messages(
    [("system", "Answer in two short sentences."), ("human", "What is the capital of {country}?")]
)
model = ScriptedChatModel(responder=reply)
chain = (prompt | model | StrOutputParser()).with_config(run_name="capitals", tags=["demo"])

SENTENCE_END = re.compile(r"[.!?](?=\s)")


class SentenceBuffer:
    """Accumulates streamed text and releases it one complete sentence at a time."""

    def __init__(self) -> None:
        self._text = ""

    def feed(self, chunk: str) -> list[str]:
        self._text += chunk
        done: list[str] = []
        while match := SENTENCE_END.search(self._text):
            done.append(self._text[: match.end()].strip())
            self._text = self._text[match.end():]
        return done

    def flush(self) -> list[str]:
        rest, self._text = self._text.strip(), ""
        return [rest] if rest else []


def sentences(chunks: Iterator[str]) -> Iterator[str]:
    buffer = SentenceBuffer()
    for chunk in chunks:
        yield from buffer.feed(chunk)
    yield from buffer.flush()


async def asentences(chunks: AsyncIterator[str]) -> AsyncIterator[str]:
    buffer = SentenceBuffer()
    async for chunk in chunks:
        for sentence in buffer.feed(chunk):
            yield sentence
    for sentence in buffer.flush():
        yield sentence


speakable = chain | RunnableGenerator(sentences, asentences)  # streams, sync and async
shouting = chain | RunnableLambda(str.upper)  # blocks: needs the whole string first


async def token_events() -> list[str]:
    tokens: list[str] = []
    async for event in chain.astream_events({"country": "France"}, version="v2", include_types=["chat_model"]):
        if event["event"] == "on_chat_model_stream":
            tokens.append(event["data"]["chunk"].content)
    return tokens


async def async_sentences() -> list[str]:
    return [s async for s in speakable.astream({"country": "Japan"})]


def main() -> None:
    print("invoke:", chain.invoke({"country": "France"}, {"callbacks": [TraceTreeHandler()]}))
    print("batch:", chain.batch([{"country": c} for c in ("Japan", "Canada", "Mars")], {"max_concurrency": 2}))
    print("stream:", list(chain.stream({"country": "Japan"}))[:6], "...")
    print("sentences:", list(speakable.stream({"country": "Canada"})))
    print("chunks, streaming vs blocking:",
          len(list(chain.stream({"country": "Canada"}))), "vs", len(list(shouting.stream({"country": "Canada"}))))
    print("events:", asyncio.run(token_events())[:6], "...")
    print("async sentences:", asyncio.run(async_sentences()))
    print("input schema:", chain.get_input_jsonschema())
    print("output schema:", chain.get_output_jsonschema())
    chain.get_graph().print_ascii()


if __name__ == "__main__":
    main()
