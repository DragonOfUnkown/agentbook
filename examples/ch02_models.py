"""Section 2.2: models from configuration, runtime switching, and per-call pricing."""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import ConfigurableField

from agentbook.config import Settings
from agentbook.llm import Tier, tier_models
from agentbook.pricing import CostTracker
from agentbook.testing import ScriptedChatModel


def show_routes(settings: Settings) -> None:
    """Same request for every route; the factory adapts it to each model's profile."""
    for tier in Tier:
        for model in tier_models(tier, settings=settings, effort="low", temperature=0.2):
            profile = model.profile or {}
            name = getattr(model, "model_name", None) or getattr(model, "model", "?")
            print(
                f"{tier.value:<9}{name:<20}"
                f"context={profile.get('max_input_tokens', 0):>9,}  "
                f"effort={model.reasoning_effort!s:<5}  temperature={model.temperature!s:<5}  "
                f"native_schema={profile.get('structured_output')}"
            )


def replying_as(model_name: str, text: str) -> ScriptedChatModel:
    usage = {"input_tokens": 1_200, "output_tokens": 300, "total_tokens": 1_500}

    def respond(_: list[BaseMessage]) -> AIMessage:
        return AIMessage(text, usage_metadata=usage, response_metadata={"model_name": model_name})

    return ScriptedChatModel(responder=respond)


def runtime_switch() -> None:
    """A closed set of alternatives, chosen per request through config."""
    fast = replying_as("gpt-6-luna", "fast answer")
    balanced = replying_as("claude-sonnet-5-5", "balanced answer")
    model = fast.configurable_alternatives(
        ConfigurableField(id="tier"), default_key="fast", balanced=balanced
    )
    tracker = CostTracker()
    print(model.invoke("q", {"callbacks": [tracker]}).text)
    print(model.invoke("q", {"callbacks": [tracker], "configurable": {"tier": "balanced"}}).text)
    for call in tracker.calls:
        print(f"  {call.model_name:<18} in={call.input_tokens} out={call.output_tokens} ${call.cost_usd:.6f}")
    print(f"  total ${tracker.total_usd:.6f}")


if __name__ == "__main__":
    # Dummy keys: building clients makes no network calls.
    show_routes(Settings(openai_api_key="sk-demo", anthropic_api_key="sk-ant-demo", _env_file=None))
    runtime_switch()
