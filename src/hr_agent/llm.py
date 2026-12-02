"""The chat model with tool calling, through OpenRouter. The loop needs only `chat`, so tests use a scripted model."""
import os
import queue
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol

from .config import ROOT, Settings

BASE_URL = "https://openrouter.ai/api/v1"
MAX_ATTEMPTS = 3
PAUSES = (1.0, 2.0)            # seconds before attempts 2 and 3, plus up to 25% of jitter
# the request may have reached the model, so its cost is unknown; loop.py keeps that much of the dollar budget free
MAYBE_BILLED = {"APITimeoutError", "APIConnectionError", "InternalServerError", "deadline", "empty response",
                "no usage in the response"}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str             # JSON text exactly as the model wrote it: it may be broken


@dataclass
class Reply:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    usd: float = 0.0
    finish_reason: str = "stop"
    attempts: list[dict] = field(default_factory=list)       # failed attempts and the pauses after them
    served_by: dict | None = None      # the model and provider that really answered, and the id of the answer
    reasoning_details: list | None = None                    # goes back to the model unchanged with its tool calls


class ModelError(Exception):
    """The model could not be reached. `attempts` shows what was tried."""

    def __init__(self, message: str, attempts: list[dict]):
        super().__init__(message)
        self.attempts = attempts


class _Deadline(Exception):
    pass


def _attempt(n: int, error: str, pause: float = 0) -> dict:
    return {"attempt": n, "error": error, "pause_s": round(pause, 2),
            **({"maybe_billed": True} if error in MAYBE_BILLED else {})}


class ChatModel(Protocol):
    def chat(self, messages: list[dict], tools: list[dict], tool_choice: str, max_tokens: int,
             timeout_s: float) -> Reply: ...


class OpenRouterModel:
    def __init__(self, settings: Settings, client=None, sleep=time.sleep, clock=time.monotonic):
        self.settings, self.sleep, self.clock = settings, sleep, clock
        self.client = client or self._client()

    @staticmethod
    def _client():
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(ROOT / ".env")
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise SystemExit("OPENROUTER_API_KEY is not set: copy .env.example to .env and add the key")
        return OpenAI(api_key=key, base_url=BASE_URL, max_retries=0)        # retries are ours, so the trace has them

    def _max_price(self) -> dict:
        """OpenRouter sends a model to several providers with different prices. The budget forecast uses the price in
        the config, so no provider above it may answer (USD per 1M tokens, as in the config)."""
        price = self.settings.price
        return {"provider": {"max_price": {"prompt": price.input, "completion": price.output}}}

    def chat(self, messages, tools, tool_choice, max_tokens, timeout_s) -> Reply:
        import openai
        deadline, attempts = self.clock() + timeout_s, []
        kwargs = dict(model=self.settings.model, messages=messages, temperature=self.settings.temperature,
                      max_tokens=max_tokens,
                      extra_body={"usage": {"include": True}, **self._max_price()})
        if not self.settings.reasoning:
            # otherwise the model may spend the whole max_tokens on hidden reasoning (seen in block 2); Sonnet 5.5
            # refuses this option and needs reasoning: true with a larger max_tokens
            kwargs["extra_body"]["reasoning"] = {"enabled": False}
        if tools:              # sent on the final call too: some providers refuse tool messages without the tool list
            kwargs.update(tools=tools, tool_choice=tool_choice)
        for n in range(1, MAX_ATTEMPTS + 1):
            try:
                return self._reply(self._create(kwargs, max(deadline - self.clock(), 0.1)), attempts, n)
            except _Deadline:
                attempts.append(_attempt(n, "deadline"))
                raise ModelError("deadline", attempts) from None
            except (openai.APITimeoutError, openai.APIConnectionError, openai.RateLimitError,
                    openai.InternalServerError) as e:
                error = type(e).__name__
            except openai.APIError as e:               # a bad request or a bad key: waiting does not help
                attempts.append(_attempt(n, type(e).__name__))
                raise ModelError(type(e).__name__, attempts) from e
            pause = PAUSES[n - 1] * (1 + random.random() / 4) if n < MAX_ATTEMPTS else 0
            if n == MAX_ATTEMPTS or self.clock() + pause >= deadline:
                attempts.append(_attempt(n, error))
                raise ModelError(error, attempts)
            attempts.append(_attempt(n, error, pause))
            self.sleep(pause)
        raise AssertionError("unreachable")

    def _create(self, kwargs: dict, timeout_s: float):
        """The whole answer within timeout_s. The client's own timeout is for one read, so an answer that comes bit by
        bit would pass it. Python cannot stop a thread: the abandoned call may still be billed."""
        box: queue.Queue = queue.Queue(maxsize=1)

        def call():
            try:
                box.put((True, self.client.chat.completions.create(**kwargs, timeout=timeout_s)))
            except Exception as e:
                box.put((False, e))

        threading.Thread(target=call, daemon=True).start()
        try:
            ok, value = box.get(timeout=timeout_s + 0.25)     # a little later, so that the client's own error comes first
        except queue.Empty:
            raise _Deadline from None
        if ok:
            return value
        raise value

    def _reply(self, response, attempts: list[dict], n: int) -> Reply:
        if not response.choices:
            attempts.append(_attempt(n, "empty response"))
            raise ModelError("empty response", attempts)
        choice, usage = response.choices[0], response.usage
        if usage is None:      # without usage the budget cannot be checked, so the request must not go on
            attempts.append(_attempt(n, "no usage in the response"))
            raise ModelError("no usage in the response", attempts)
        calls = [ToolCall(c.id, c.function.name, c.function.arguments or "") for c in (choice.message.tool_calls or [])]
        ours = self.settings.price.usd(usage.prompt_tokens, usage.completion_tokens)
        reported = getattr(usage, "cost", None)        # OpenRouter's own figure; the budget uses the larger one
        return Reply(choice.message.content or "", calls, usage.prompt_tokens, usage.completion_tokens,
                     max(ours, float(reported or 0)), choice.finish_reason or "", attempts,
                     {k: getattr(response, k, None) for k in ("model", "provider", "id")},
                     getattr(choice.message, "reasoning_details", None))
