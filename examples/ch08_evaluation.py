"""Section 8.3: an experiment on the Chapter 5 RAG chain, a regressed candidate, and the gate that stops it."""

from __future__ import annotations

import os
import re
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage

from agentbook.bm25 import BM25Retriever
from agentbook.chunking import chunk_documents
from agentbook.evaluation import (cited, correctness, fit_threshold, llm_judge, load_cases, regressions,
                                  run_experiment)
from agentbook.ingest import iter_documents
from agentbook.rag import build_rag_chain
from agentbook.testing import ScriptedChatModel, tool_reply

DATA = Path(os.path.relpath(Path(__file__).parent / "data"))
# (self-reported confidence, judged correct) for 20 answers of the Chapter 2 bot. Illustrative numbers:
# replace them with your own labelled traffic.
LABELLED = [(0.97, True), (0.95, True), (0.94, True), (0.92, False), (0.91, True), (0.9, True), (0.88, True),
            (0.86, True), (0.85, False), (0.83, True), (0.8, True), (0.78, False), (0.75, True), (0.72, False),
            (0.7, True), (0.66, False), (0.62, True), (0.6, False), (0.55, False), (0.4, False)]
STOP = set("a an the is are be for of to in on and or what how who when which does do can we with at by it".split())


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9%]+", text.lower()) if w not in STOP}


def extractive(*, cite: bool = True, min_overlap: int = 2) -> ScriptedChatModel:
    """A deterministic stand-in for a model: answers with the source sentence closest to the question."""

    def reply(messages: list[BaseMessage]) -> AIMessage:
        prompt = messages[-1].text
        question = words(prompt.rsplit("Question:", 1)[1])
        best = (0, 0, "")
        for number, body in re.findall(r"\[(\d+)\][^\n]*\n(.*?)(?=\n\n\[\d+\]|\n</sources>)", prompt, re.S):
            for sentence in re.split(r"(?<=[.;])\s+", " ".join(body.split())):
                best = max(best, (len(question & words(sentence)), int(number), sentence))
        overlap, number, sentence = best
        if overlap < min_overlap:
            return tool_reply("GroundedAnswer", {"answer": "The sources do not cover this.", "citations": [],
                                                 "answerable": False})
        answer = f"{sentence} [{number}]" if cite else sentence
        return tool_reply("GroundedAnswer", {"answer": answer, "citations": [number], "answerable": True})

    return ScriptedChatModel(responder=reply)


def judge_model() -> ScriptedChatModel:
    """Scripted judge: full marks when every reference phrase appears in the answer."""

    def reply(messages: list[BaseMessage]) -> AIMessage:
        text = messages[-1].text
        reference = re.search(r"<reference>(.*?)</reference>", text, re.S).group(1)
        answer = re.search(r"<answer>(.*?)</answer>", text, re.S).group(1).lower()
        missing = [p for p in reference.split("; ") if p.lower() not in answer]
        return tool_reply("JudgeVerdict", {"supported": not missing, "score": 5 if not missing else 2,
                                           "reason": f"missing: {missing}" if missing else "all claims supported"})

    return ScriptedChatModel(responder=reply)


def target(model: ScriptedChatModel):
    chunks = list(chunk_documents(iter_documents([DATA / "handbook.md"])))
    chain = build_rag_chain(BM25Retriever(docs=chunks, k=3), [model])
    return lambda inputs: chain.invoke(inputs).model_dump()


if __name__ == "__main__":
    cases = load_cases(DATA / "regression.jsonl")
    evaluators = [correctness, cited, llm_judge([judge_model()])]
    baseline = run_experiment("rag-v1", target(extractive()), cases, evaluators)
    # The candidate "simplified the prompt": no inline citations, and it answers whatever it is asked.
    candidate = run_experiment("rag-v2", target(extractive(cite=False, min_overlap=0)), cases, evaluators)

    for experiment in (baseline, candidate):
        print(experiment.name, {k: round(v, 2) for k, v in experiment.means.items()})
    for row in candidate.rows:
        if row.scores.get("correct") != 1.0:
            print(f"  {row.case_id:<11} {row.scores} {row.comments}")
    problems = regressions(candidate, baseline, floors={"correct": 0.85, "cited": 0.8})
    print("ship rag-v2?", "no" if problems else "yes")
    for problem in problems:
        print("  -", problem)

    for target in (0.8, 0.9, 0.99):
        fit = fit_threshold(LABELLED, target_precision=target)
        print(f"precision >= {target}: " + ("no threshold reaches it" if fit is None else
              "threshold {:.2f} (precision {:.2f}, answers {:.0%} of questions)".format(*fit)))
