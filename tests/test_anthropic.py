"""Anthropic API client (fork): no network, no payment -- a fake client records the request and returns saved replies."""
import sys
from types import SimpleNamespace as NS

import anthropic
import httpx2 as httpx
import pytest

from weight_space_bench import llm
from weight_space_bench.config import load_minatar_config, load_models, model_by_name, read_json
from weight_space_bench.minatar import task as A

OPUS = model_by_name("claude-opus-5.5-anthropic")
SONNET = model_by_name("claude-sonnet-5.5-anthropic")


def message(blocks, stop="end_turn", **usage):
    u = {"input_tokens": 1000, "output_tokens": 2000, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    u.update(usage)
    return NS(content=blocks, stop_reason=stop, usage=NS(model_dump=lambda: dict(u)))


def text(t):
    return NS(type="text", text=t)


def thinking(t):
    return NS(type="thinking", thinking=t)


class Fake:
    """Stands for anthropic.Anthropic: `messages.stream(**kw)` is a context manager with get_final_message()."""

    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), []
        self.messages = self

    def stream(self, **kw):
        self.calls.append(kw)
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return _Ctx(out)


class Broken:
    """A stream that received message_start (and maybe message_delta) usage, then failed with `err`."""

    def __init__(self, err, **usage):
        self.err, self.usage = err, usage


class _Ctx:
    def __init__(self, msg):
        self.msg = msg

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    @property
    def current_message_snapshot(self):
        assert isinstance(self.msg, Broken) and self.msg.usage
        return NS(usage=NS(model_dump=lambda: dict(self.msg.usage)))

    def get_final_message(self):
        if isinstance(self.msg, Broken):
            raise self.msg.err
        return self.msg


def status_error(cls, code, body="boom"):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls(body, response=httpx.Response(code, request=req), body=None)


MSGS = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "PROMPT"}]


def test_request_is_streaming_toolless_with_effort_and_64k_budget():
    fake = Fake(message([thinking("hmm"), text("ab"), text("cd")]))
    r = llm.Anthropic(OPUS, api_key="k", client=fake).chat(MSGS)
    assert fake.calls == [{"model": "claude-opus-5-5", "max_tokens": 64000, "system": "SYS",
                           "messages": [{"role": "user", "content": "PROMPT"}], "output_config": {"effort": "high"},
                           "thinking": {"type": "adaptive", "display": "summarized"}}]
    assert "tools" not in fake.calls[0]
    assert (r["text"], r["reasoning"], r["finish"], r["provider"]) == ("abcd", "hmm", "stop", "anthropic")
    assert (r["effort"], r["max_tokens"], r["audit"]) == ("high", 64000, {"tool_free": True, "found": []})


def test_cost_from_usage_at_the_models_prices_and_usage_in_openrouter_format():
    opus = llm.Anthropic(OPUS, api_key="k", client=Fake(message([text("x")], input_tokens=1_000_000,
                                                                  output_tokens=500_000))).chat(MSGS)
    assert opus["cost"] == pytest.approx(4.0 + 10.0)
    assert (opus["usage"]["prompt_tokens"], opus["usage"]["completion_tokens"]) == (1_000_000, 500_000)
    son = llm.Anthropic(SONNET, api_key="k", client=Fake(message([text("x")], input_tokens=1_000_000,
                                                                   output_tokens=500_000,
                                                                   cache_read_input_tokens=1_000_000))).chat(MSGS)
    assert son["cost"] == pytest.approx(2.0 + 0.2 + 5.0)
    assert son["usage"]["prompt_tokens"] == 2_000_000


def test_stop_reason_mapping_truncated_reply_is_returned_not_retried():
    cut = llm.Anthropic(OPUS, api_key="k", client=Fake(message([thinking("t")], stop="max_tokens"))).chat(MSGS)
    assert (cut["finish"], cut["text"]) == ("length", "")
    assert llm.Anthropic(OPUS, api_key="k", client=Fake(message([text("x")], stop="end_turn"))).chat(MSGS)["finish"] == "stop"


def test_overload_and_rate_limit_are_retried(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    fake = Fake(status_error(anthropic.InternalServerError, 529), status_error(anthropic.RateLimitError, 429),
                message([text("ok")]))
    assert llm.Anthropic(SONNET, api_key="k", client=fake).chat(MSGS)["text"] == "ok"
    assert len(fake.calls) == 3
    dead = Fake(*[status_error(anthropic.InternalServerError, 500)] * 2)
    with pytest.raises(llm.LLMError, match="HTTP 500"):
        llm.Anthropic(SONNET, api_key="k", client=dead).chat(MSGS, max_retries=2)


@pytest.mark.parametrize("err", [status_error(anthropic.AuthenticationError, 401, "invalid x-api-key"),
                                 status_error(anthropic.BadRequestError, 400, "Your credit balance is too low")])
def test_credit_or_auth_error_stops_at_once(err):
    fake = Fake(err)
    with pytest.raises(llm.LLMError):
        llm.Anthropic(SONNET, api_key="k", client=fake).chat(MSGS)
    assert len(fake.calls) == 1


def test_missing_key_stops_before_any_call(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        llm.Anthropic(OPUS, dotenv=tmp_path / "none.env")


def test_key_from_environment_else_dotenv_file(monkeypatch, tmp_path):
    env = tmp_path / ".env"
    env.write_text("OTHER=1\n# c\nANTHROPIC_API_KEY='sk-file'\n", encoding="utf-8")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert llm.anthropic_key(dotenv=env) == "sk-file"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-env")
    assert llm.anthropic_key(dotenv=env) == "sk-env"


def test_models_toml_entries_and_openrouter_entries_unchanged():
    assert (OPUS["provider"], OPUS["model_id"], OPUS["price_in_per_mtok"], OPUS["price_out_per_mtok"]) == \
        ("anthropic", "claude-opus-5-5", 4.0, 20.0)
    assert (SONNET["model_id"], SONNET["price_in_per_mtok"], SONNET["price_out_per_mtok"]) == \
        ("claude-sonnet-5-5", 2.0, 10.0)
    assert OPUS["label"] == "Claude Opus 5.5 (API Anthropic)" and SONNET["max_output_tokens"] == 64000
    old = model_by_name("claude-sonnet-5.5")
    assert old["slug"] == "anthropic/claude-sonnet-5.5" and "provider" not in old and "model_id" not in old
    assert model_by_name("claude-sonnet-5.5")["name"] != SONNET["name"]
    names = [m["name"] for m in load_models()]
    assert len(names) == len(set(names))


def test_dispatch_by_provider(monkeypatch):
    class Dummy:
        def __init__(self, cfg):
            self.cfg = cfg
    assert llm.make_client(model_by_name("claude-opus-5.5"), Dummy).cfg["slug"] == "anthropic/claude-opus-5.5"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    assert type(llm.make_client(dict(SONNET), Dummy)) is llm.Anthropic
    assert A.settings_hash(load_minatar_config()) == A.settings_hash(load_minatar_config())


def test_ask_writes_response_json_with_provider_cost_and_reasoning(tmp_path, monkeypatch):
    fake = Fake(message([thinking("why"), text("reply")], input_tokens=100_000, output_tokens=10_000))
    monkeypatch.setattr(llm, "anthropic_key", lambda **kw: "k")
    monkeypatch.setattr(llm.Anthropic, "__init__", lambda self, cfg: (
        setattr(self, "m", cfg), setattr(self, "effort", cfg["reasoning_effort"]), setattr(self, "client", fake))[0])
    d = tmp_path / "breakout" / "attempt_1"
    d.mkdir(parents=True)
    assert A.ask(OPUS, "breakout", d)
    r = read_json(d / "response.json")
    assert (r["provider"], r["finish"], r["reasoning"], r["effort"]) == ("anthropic", "stop", "why", "high")
    assert r["cost"] == pytest.approx(0.4 + 0.2)
    assert r["usage"]["prompt_tokens"] == 100_000 and r["usage"]["completion_tokens"] == 10_000
    assert (d / "reply.md").read_text(encoding="utf-8") == "reply"
    assert fake.calls[0]["system"] == A.SYSTEM and fake.calls[0]["messages"][0]["content"] == A.prompt("breakout")


def test_api_key_never_reaches_the_policy_sandbox(monkeypatch):
    from test_minatar_policy import SYS, faulty
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-secret")
    leak = SYS + ("def policy(obs):\n    env = S.modules['os'].environ\n"
                  "    raise ValueError(sorted(env) + [v for v in env.values() if 'sk-ant' in v])\n")
    out = faulty(leak, episodes=1)
    assert "sk-ant" not in out and "ANTHROPIC" not in out


@pytest.mark.parametrize("stop", ["refusal", "pause_turn", "end_turn", "max_tokens"])
def test_a_reply_received_in_full_is_never_rebought_even_empty(stop):
    fake = Fake(message([], stop=stop), message([text("never asked")]))
    r = llm.Anthropic(OPUS, api_key="k", client=fake).chat(MSGS)
    assert len(fake.calls) == 1 and r["text"] == ""
    assert r["finish"] == {"end_turn": "stop", "max_tokens": "length"}.get(stop, stop)
    assert r["cost"] == pytest.approx(1000 * 4e-6 + 2000 * 20e-6)


def test_max_tokens_rejected_falls_back_to_32000_like_openrouter():
    fake = Fake(status_error(anthropic.BadRequestError, 400, "max_tokens: 64000 > 32000, the maximum allowed"),
                message([text("ok")]))
    r = llm.Anthropic(OPUS, api_key="k", client=fake).chat(MSGS)
    assert [c["max_tokens"] for c in fake.calls] == [64000, 32000] and r["max_tokens"] == 32000


def test_error_event_in_the_stream_is_retried_and_its_billed_usage_added_to_the_cost(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    mid = status_error(anthropic.APIStatusError, 200, "Overloaded")       # error event after HTTP 200
    fake = Fake(Broken(mid, input_tokens=1_000_000, output_tokens=100_000),
                Broken(anthropic.APIConnectionError(request=httpx.Request("POST", "https://x")), input_tokens=500_000),
                message([text("ok")], input_tokens=0, output_tokens=0))
    r = llm.Anthropic(OPUS, api_key="k", client=fake).chat(MSGS)
    assert len(fake.calls) == 3 and r["text"] == "ok"
    assert r["cost"] == pytest.approx(4.0 + 2.0 + 2.0)
    assert [x["attempt"] for x in r["failed_attempts"]] == [1, 2]


def test_billed_attempts_of_a_call_without_reply_go_to_failed_attempts_json(tmp_path, monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    fake = Fake(*[Broken(status_error(anthropic.InternalServerError, 529, "Overloaded"), input_tokens=1_000_000)] * 2,
                status_error(anthropic.InternalServerError, 500))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setattr(llm.Anthropic, "chat", lambda self, m, max_retries=3, _c=llm.Anthropic.chat: _c(self, m, 3))
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: fake)
    d = tmp_path / "breakout" / "attempt_1"
    d.mkdir(parents=True)
    with pytest.raises(llm.LLMError):
        A.ask(OPUS, "breakout", d)
    lost = read_json(d / "failed_attempts.json")
    assert [x["cost"] for x in lost] == pytest.approx([4.0, 4.0]) and not (d / "reply.md").exists()


def test_math_edit_leaves_the_anthropic_entries_out(monkeypatch, capsys):
    from weight_space_bench.math_edit import cli
    monkeypatch.setattr(sys, "argv", ["x", "run", "claude-opus-5.5-anthropic"])
    with pytest.raises(SystemExit, match="OpenRouter only"):
        cli.main()
    seen = []
    monkeypatch.setattr(cli, "need_setup", lambda: None)
    monkeypatch.setattr(cli, "cmd_run", lambda names, cfg: seen.extend(names))
    monkeypatch.setattr(sys, "argv", ["x", "run", "all"])
    cli.main()
    assert seen == [m["name"] for m in load_models() if m.get("provider") != "anthropic"]
    assert "claude-opus-5.5" in seen and not any(n.endswith("-anthropic") for n in seen)


def test_tests_cannot_read_the_real_key():
    assert llm.anthropic_key() is None


def test_connection_cut_while_the_body_streams_is_retried_and_priced(monkeypatch):
    # the SDK does not wrap transport errors raised while it reads the SSE body (httpx2.RemoteProtocolError, ...)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    cut = httpx.RemoteProtocolError("peer closed connection without sending complete message body")
    fake = Fake(Broken(cut, input_tokens=1_000_000, output_tokens=50_000), message([text("ok")], input_tokens=0,
                                                                                  output_tokens=0))
    r = llm.Anthropic(OPUS, api_key="k", client=fake).chat(MSGS)
    assert len(fake.calls) == 2 and r["text"] == "ok"
    assert r["cost"] == pytest.approx(4.0 + 1.0)
    assert r["failed_attempts"][0]["error"].startswith("network:")
