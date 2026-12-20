"""No test may read a real API key or reach a paid API: the `.env` file and the key variables are hidden, and the
real HTTP entry points of both clients fail at once."""
import pytest


class _Blocked:
    def __init__(self, *a, **k):
        self.messages = self

    def stream(self, **kw):
        raise RuntimeError("API call attempted in a test")


def _blocked_post(*a, **k):
    raise RuntimeError("API call attempted in a test")


@pytest.fixture(autouse=True)
def no_real_api(monkeypatch, tmp_path_factory):
    import anthropic
    import requests

    from weight_space_bench import llm
    monkeypatch.setattr(llm, "DOTENV", str(tmp_path_factory.getbasetemp() / "no.env"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(anthropic, "Anthropic", _Blocked)
    monkeypatch.setattr(requests, "post", _blocked_post)
    monkeypatch.setattr(llm.requests, "post", _blocked_post)
