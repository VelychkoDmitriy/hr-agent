"""The OpenRouter client: backoff on real API errors, the deadline, the cost. The API is faked, nothing is sent."""
import socket
import threading
import time
from types import SimpleNamespace

import httpx
import openai
import pytest

from hr_agent.config import Settings, load_settings
from hr_agent.llm import ModelError, OpenRouterModel

SETTINGS = load_settings()
REQUEST = httpx.Request("POST", "https://example.test")


def status_error(cls, code: int):
    return cls("error", response=httpx.Response(code, request=REQUEST), body=None)


RATE_LIMIT = status_error(openai.RateLimitError, 429)
UNAVAILABLE = status_error(openai.InternalServerError, 503)
TIMEOUT = openai.APITimeoutError(request=REQUEST)
LOST = openai.APIConnectionError(request=REQUEST)
BAD_REQUEST = status_error(openai.BadRequestError, 400)
BAD_KEY = status_error(openai.AuthenticationError, 401)


def response(text="answer", cost=None, usage=True):
    message = SimpleNamespace(content=text, tool_calls=None)
    u = SimpleNamespace(prompt_tokens=1000, completion_tokens=100, cost=cost) if usage else None
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=u)


class Api:
    def __init__(self, *outcomes):
        self.outcomes, self.requests, self.pauses, self.now = list(outcomes), [], [], 0.0
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.requests.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def sleep(self, seconds):
        self.pauses.append(seconds)
        self.now += seconds

    def ask(self, timeout_s=60, tools=()):
        model = OpenRouterModel(SETTINGS, client=self, sleep=self.sleep, clock=lambda: self.now)
        return model.chat([{"role": "user", "content": "hi"}], list(tools), "none", 100, timeout_s)


@pytest.mark.parametrize("error", [RATE_LIMIT, UNAVAILABLE, TIMEOUT, LOST])
def test_transient_errors_are_retried_with_growing_pauses(error):
    api = Api(error, error, response())
    reply = api.ask()
    assert reply.content == "answer" and len(api.requests) == 3
    assert 1.0 <= api.pauses[0] <= 1.25 and 2.0 <= api.pauses[1] <= 2.5
    assert [a["error"] for a in reply.attempts] == [type(error).__name__] * 2


def test_gives_up_after_three_attempts():
    api = Api(UNAVAILABLE, UNAVAILABLE, UNAVAILABLE)
    with pytest.raises(ModelError) as e:
        api.ask()
    assert len(api.requests) == 3 and len(api.pauses) == 2 and len(e.value.attempts) == 3


@pytest.mark.parametrize("error", [BAD_REQUEST, BAD_KEY])
def test_our_own_mistakes_are_not_retried(error):
    api = Api(error)
    with pytest.raises(ModelError):
        api.ask()
    assert len(api.requests) == 1 and api.pauses == []


def test_no_pause_past_the_deadline():
    api = Api(UNAVAILABLE)
    with pytest.raises(ModelError):
        api.ask(timeout_s=0.5)
    assert len(api.requests) == 1 and api.pauses == []


def test_a_retry_gets_only_the_time_that_is_left():
    api = Api(UNAVAILABLE, response())
    api.ask(timeout_s=10)
    assert api.requests[0]["timeout"] == 10 and api.requests[1]["timeout"] == pytest.approx(10 - api.pauses[0])


def test_the_larger_cost_counts():
    ours = SETTINGS.price.usd(1000, 100)
    assert Api(response()).ask().usd == ours
    assert Api(response(cost=ours * 3)).ask().usd == ours * 3
    assert Api(response(cost=ours / 3)).ask().usd == ours


def test_no_usage_means_no_answer():
    with pytest.raises(ModelError):
        Api(response(usage=False)).ask()


def test_no_provider_above_the_config_price():
    """The budget forecast uses the config price, so OpenRouter may not route to a dearer provider."""
    api = Api(response())
    OpenRouterModel(SETTINGS, client=api, clock=lambda: 0).chat([], [], "none", 100, 10)
    assert api.requests[0]["extra_body"]["provider"] == {
        "max_price": {"prompt": SETTINGS.price.input, "completion": SETTINGS.price.output}}


@pytest.mark.parametrize("reasoning,sent", [(False, {"enabled": False}), (True, None)])
def test_reasoning_setting(reasoning, sent):
    api = Api(response())
    settings = SETTINGS.model_copy(update={"reasoning": reasoning})
    OpenRouterModel(settings, client=api, clock=lambda: 0).chat([], [], "none", 100, 10)
    assert api.requests[0]["extra_body"].get("reasoning") == sent


def test_reasoning_details_are_kept():
    answer = response()
    answer.choices[0].message.reasoning_details = [{"type": "reasoning.text", "text": "t"}]
    assert Api(answer).ask().reasoning_details == [{"type": "reasoning.text", "text": "t"}]
    assert Api(response()).ask().reasoning_details is None


def test_tools_are_sent_with_the_choice():
    api = Api(response())
    api.ask(tools=[{"type": "function"}])
    assert api.requests[0]["tools"] and api.requests[0]["tool_choice"] == "none"


def test_a_model_without_a_price_does_not_start(tmp_path):
    path = tmp_path / "agent.yaml"
    from hr_agent.config import ROOT
    text = (ROOT / "config/agent.yaml").read_text(encoding="utf-8")
    path.write_text(text.replace(f"model: {SETTINGS.model}", "model: unknown/model"), encoding="utf-8")
    with pytest.raises(ValueError, match="no price"):
        load_settings(path)


def test_unknown_setting_is_refused():
    with pytest.raises(ValueError):
        Settings.model_validate({**SETTINGS.model_dump(), "max_step": 3})


# ---------------------------------------------------------------- the review of stage 5 (F4)

@pytest.fixture
def trickling_server():
    """A local HTTP server that sends one byte every 0.2 s: every read is in time, the whole answer is not."""
    server = socket.create_server(("127.0.0.1", 0))

    def serve():
        while True:
            try:
                connection, _ = server.accept()
            except OSError:
                return
            connection.recv(65536)
            body = (b'{"id":"x","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,'
                    b'"finish_reason":"stop","message":{"role":"assistant","content":"late"}}],'
                    b'"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}')
            try:
                connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n"
                                   % (len(body) + 20))
                for _ in range(20):
                    connection.sendall(b" ")
                    time.sleep(0.2)
                connection.sendall(body)
            except OSError:
                pass
            connection.close()

    threading.Thread(target=serve, daemon=True).start()
    yield f"http://127.0.0.1:{server.getsockname()[1]}/v1"
    server.close()


def test_the_deadline_is_for_the_whole_answer(trickling_server):
    client = openai.OpenAI(api_key="not-a-key", base_url=trickling_server, max_retries=0)
    model, started = OpenRouterModel(SETTINGS, client=client), time.monotonic()
    with pytest.raises(ModelError) as e:
        model.chat([{"role": "user", "content": "hi"}], [], "none", 10, 1.0)
    assert time.monotonic() - started < 2
    assert e.value.attempts == [{"attempt": 1, "error": "deadline", "pause_s": 0, "maybe_billed": True}]


@pytest.mark.parametrize("error, billed", [(TIMEOUT, True), (LOST, True), (UNAVAILABLE, True), (RATE_LIMIT, False)])
def test_attempts_that_may_be_billed_are_marked(error, billed):
    assert Api(error, response()).ask().attempts[0].get("maybe_billed", False) is billed


@pytest.mark.parametrize("answer", [response(usage=False), SimpleNamespace(choices=[], usage=None)])
def test_an_unusable_answer_may_be_billed(answer):
    with pytest.raises(ModelError) as e:
        Api(answer).ask()
    assert e.value.attempts[-1]["maybe_billed"]


def test_our_own_mistake_is_not_billed():
    with pytest.raises(ModelError) as e:
        Api(BAD_REQUEST).ask()
    assert not e.value.attempts[0].get("maybe_billed")


def test_an_error_of_the_client_thread_is_not_lost():
    with pytest.raises(KeyError):
        Api(KeyError("bug")).ask()


def test_the_answer_says_which_model_and_provider_made_it():
    answer = response()
    answer.model, answer.provider, answer.id = "anthropic/claude-haiku-5.5", "Anthropic", "gen-1"
    assert Api(answer).ask().served_by == {"model": "anthropic/claude-haiku-5.5", "provider": "Anthropic", "id": "gen-1"}
    assert Api(response()).ask().served_by == {"model": None, "provider": None, "id": None}
