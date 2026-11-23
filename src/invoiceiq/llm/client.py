"""LLM gateway (LiteLLM -> Anthropic) with a deterministic offline mode.

Every call site passes a `mock` callable that computes the answer deterministically from
the same structured inputs. In offline mode (no key, or LLM_MODE=mock) that callable *is*
the answer, so the whole system, its tests and its evals run with no network or keys.
In live mode the mock is also the safety net when the model output fails to parse.

All calls go through a usage ledger (contextvar) so the pipeline can report per-invoice
tokens, cost and latency. In offline mode the ledger records *projected* tokens
(prompt chars / 4) so the cost model can be estimated without spending money.
"""
from __future__ import annotations

import base64
import contextvars
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from invoiceiq.config import PRICING_PER_MTOK, get_settings

log = logging.getLogger(__name__)


@dataclass
class LLMCall:
    task: str
    model: str
    live: bool
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    fallback: bool = False


@dataclass
class Ledger:
    calls: list[LLMCall] = field(default_factory=list)

    @property
    def cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.calls)

    @property
    def tokens(self) -> int:
        return sum(c.input_tokens + c.output_tokens for c in self.calls)

    def summary(self) -> dict:
        return {"calls": len(self.calls), "tokens": self.tokens, "cost_usd": round(self.cost_usd, 6),
                "live_calls": sum(c.live for c in self.calls),
                "by_task": {c.task: c.model for c in self.calls}}


_ledger: contextvars.ContextVar[Ledger | None] = contextvars.ContextVar("llm_ledger", default=None)


def start_ledger() -> Ledger:
    led = Ledger()
    _ledger.set(led)
    return led


def _price(model: str, tin: int, tout: int) -> float:
    key = model.split("/")[-1]
    pin, pout = PRICING_PER_MTOK.get(key, (0.0, 0.0))
    return tin / 1e6 * pin + tout / 1e6 * pout


def _parse_json(text: str) -> dict:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start:end + 1])


_langfuse_configured = False


def _configure_tracing() -> None:
    global _langfuse_configured
    s = get_settings()
    if _langfuse_configured or not (s.langfuse_public_key and s.langfuse_secret_key):
        return
    import litellm

    litellm.success_callback = list({*litellm.success_callback, "langfuse"})
    litellm.failure_callback = list({*litellm.failure_callback, "langfuse"})
    _langfuse_configured = True


class LLMClient:
    def __init__(self):
        self.s = get_settings()

    def model_for(self, tier: str) -> str:
        return {"agent": self.s.llm_agent_model, "cheap": self.s.llm_cheap_model,
                "vlm": self.s.llm_vlm_model}[tier]

    @property
    def live(self) -> bool:
        return self.s.llm_live

    def complete_json(self, task: str, tier: str, system: str, user: str, mock: Callable[[], dict],
                      images: list[bytes] | None = None, max_tokens: int = 2000,
                      metadata: dict | None = None) -> dict[str, Any]:
        model = self.model_for(tier)
        t0 = time.perf_counter()
        if not self.live:
            data = mock()
            tin = (len(system) + len(user)) // 4 + (1600 * len(images or []))
            tout = len(json.dumps(data)) // 4
            self._record(LLMCall(task, model, False, tin, tout, _price(model, tin, tout),
                                 (time.perf_counter() - t0) * 1000))
            return data

        _configure_tracing()
        import litellm

        content: Any = user
        if images:
            content = [{"type": "text", "text": user}] + [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}}
                for b in images]
        try:
            resp = litellm.completion(
                model=model, max_tokens=max_tokens, timeout=self.s.llm_timeout_s,
                api_key=self.s.anthropic_api_key,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
                metadata={"task": task, **(metadata or {})},
            )
            text = resp.choices[0].message.content or ""
            data = _parse_json(text)
            u = getattr(resp, "usage", None)
            tin = getattr(u, "prompt_tokens", 0) or 0
            tout = getattr(u, "completion_tokens", 0) or 0
            self._record(LLMCall(task, model, True, tin, tout, _price(model, tin, tout),
                                 (time.perf_counter() - t0) * 1000))
            return data
        except Exception as e:  # network, rate limit, refusal, bad JSON -> deterministic path
            log.warning("LLM call %s failed (%s); using deterministic fallback", task, e)
            data = mock()
            self._record(LLMCall(task, model, True, 0, 0, 0.0, (time.perf_counter() - t0) * 1000, fallback=True))
            data["_llm_fallback"] = True
            return data

    @staticmethod
    def _record(call: LLMCall) -> None:
        led = _ledger.get()
        if led is not None:
            led.calls.append(call)


_client: LLMClient | None = None


def get_llm() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient()
    return _client
