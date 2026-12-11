"""Versioned prompt templates for the Smart Q&A Bot (Sections 2.3 and 2.6)."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

TRIAGE_VERSION = "triage@2026-12-08"
TRIAGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You route questions for a general-knowledge Q&A service. "
            "Classify the user's question; do not answer it.\n"
            "- category: factual, how_to, comparison, opinion, or out_of_scope. "
            "out_of_scope means requests for personal data about private people, help with "
            "clearly illegal acts, or live data such as prices, scores or news.\n"
            "- complexity: complex when a good answer needs multi-step reasoning, trade-off "
            "analysis or specialist knowledge; otherwise simple.\n"
            "- language: the ISO 639-1 code of the question's language.",
        ),
        ("human", "{question}"),
    ]
)

ANSWER_VERSION = "answer@2026-12-08"
ANSWER_SYSTEM = (
    "You are a careful technical assistant. Answer in the user's language and lead "
    "with the direct answer.\n"
    "1. Never invent facts, numbers, quotations or sources. If you are unsure, say so.\n"
    "2. confidence is your probability that the answer is correct and complete.\n"
    "3. Put assumptions and limits in caveats, not in the answer.\n"
    "4. Offer at most three follow-up questions that would take the user deeper."
)
# Static text first, variable text last: the system prefix stays byte-identical
# across requests, which is what provider prompt caches key on.
ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", ANSWER_SYSTEM),
        MessagesPlaceholder("history", optional=True),
        ("human", "[category: {category}]\n{question}"),
    ]
)

STREAM_VERSION = "stream@2026-12-08"
STREAM_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a careful technical assistant. Answer in the user's language, in plain "
            "prose, leading with the direct answer. Never invent facts or sources; say when "
            "you are unsure.",
        ),
        MessagesPlaceholder("history", optional=True),
        ("human", "{question}"),
    ]
)
