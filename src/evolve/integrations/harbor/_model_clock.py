"""Main-agent experiment time, measured at the Harbor process boundary."""

import math
import time
from collections.abc import Callable
from typing import Any

MODE = "model-rate-v1"
# Frozen experiment constants, in generated tokens/second (reasoning included).
RATES = {
    ("deepseek-flash", "high"): 200,
    ("gpt-6-luna", "high"): 120,
    ("gpt-6.1-terra", "high"): 40,
    ("gpt-6.2-sol", "xhigh"): 50,
}
MAX_OUTPUT_TOKENS = {
    "deepseek-flash": 393_216,
    "gpt-6-luna": 128_000,
    "gpt-6.1-terra": 128_000,
    "gpt-6.2-sol": 128_000,
}


class ClockMeteringError(RuntimeError):
    """Infrastructure could not certify this trial's timing."""


class ClockExpired(RuntimeError):
    """The reference-time allowance was consumed."""


class ModelClock:
    def __init__(self, limit: float, model: str, effort: str, now: Callable[[], float] = time.monotonic):
        if not math.isfinite(limit) or limit <= 0:
            raise ValueError("model-rate evaluation requires a positive finite agent limit")
        self.model = model
        self.effort = effort
        self.rate = RATES[model, effort]
        self.limit = limit
        self.now = now
        self.started = self.updated = now()
        self.non_model = self.pure_wait = 0.0
        self.tokens = self.calls = 0
        self.pending = False
        self.final_message = False
        self.tools: set[str] = set()
        self.subagent_seen = False
        self.stopped: float | None = None
        self.error: ClockExpired | ClockMeteringError | None = None

    def tick(self) -> None:
        if self.stopped is not None:
            return
        at = self.now()
        if self.pending and not self.tools:
            self.pure_wait += at - self.updated
        else:
            self.non_model += at - self.updated
        self.updated = at

    @property
    def remaining(self) -> float:
        self.tick()
        return max(0.0, self.limit - self.non_model - self.tokens / self.rate)

    def stop(self) -> None:
        self.tick()
        self.stopped = self.updated

    def fail(self, message: str) -> None:
        if self.stopped is None:
            self.error = ClockMeteringError(message)
            self.stop()

    def expire(self) -> None:
        self.error = ClockExpired("main-agent reference-time budget exhausted")
        self.stop()
        raise self.error

    def check(self) -> None:
        if self.error:
            raise self.error
        if self.stopped is not None:
            raise ClockMeteringError("agent phase closed")
        if self.remaining <= 0:
            self.expire()

    def begin(self, body: dict[str, Any], ceiling: int) -> int:
        self.check()
        if self.pending:
            self.fail("overlapping model requests in a main-agent trial")
            self.check()
        if body.get("model") != self.model or (body.get("reasoning") or {}).get("effort") != self.effort:
            self.fail("request model or reasoning effort differs from the frozen profile")
            self.check()
        requested = body.get("max_output_tokens", ceiling)
        if type(requested) is not int or requested < 1:
            raise ClockMeteringError("invalid requested max_output_tokens")
        cap = min(requested, ceiling, math.floor(self.remaining * self.rate))
        if cap < 1:
            self.expire()
        self.calls += 1
        self.pending = True
        self.final_message = False
        return cap

    def settle(self, usage: Any, cap: int) -> None:
        self.check()
        used = usage.get("output_tokens") if isinstance(usage, dict) else None
        if not self.pending or type(used) is not int or not 0 <= used <= cap:
            self.fail("missing, duplicate or out-of-reservation output usage")
            raise ClockMeteringError("missing, duplicate or out-of-reservation output usage")
        self.tokens += used
        self.pending = False
        self.check()

    def tool(self, identity: str, active: bool) -> None:
        self.tick()
        if active:
            self.tools.add(identity)
        else:
            self.tools.discard(identity)

    def snapshot(self) -> dict[str, Any]:
        remaining = self.remaining
        return {
            "mode": MODE,
            "model": self.model,
            "reasoning_effort": self.effort,
            "tokens_per_second": self.rate,
            "limit_s": self.limit,
            "remaining_s": 0.0 if isinstance(self.error, ClockExpired) else remaining,
            "elapsed_s": self.non_model + self.tokens / self.rate,
            "wall_elapsed_s": self.updated - self.started,
            "non_model_s": self.non_model,
            "model_wait_s": self.pure_wait,
            "model_reference_s": self.tokens / self.rate,
            "output_tokens": self.tokens,
            "requests": self.calls,
            "request_pending": self.pending,
            "subagent_observed": self.subagent_seen,
            "timed_out": isinstance(self.error, ClockExpired),
            "status": "unavailable" if isinstance(self.error, ClockMeteringError) else "available",
            "stop_reason": str(self.error) if self.error else ("finished" if self.stopped is not None else "running"),
        }
