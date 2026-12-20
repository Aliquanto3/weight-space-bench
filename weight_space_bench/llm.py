"""OpenRouter chat client (OpenAI-compatible /chat/completions) with retries, usage and cost accounting."""
import os
import time

import requests

URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1") + "/chat/completions"


class ContextTooLong(Exception):
    pass


class LLMError(Exception):
    pass


class NotIsolated(Exception):
    pass


def audit(d):
    """The paper's tool audit, applied to an OpenRouter response: a turn is tool-free when the reply is only text
    (and reasoning). Tool calls, function calls or web-search citations make it not tool-free."""
    msg = (d.get("choices") or [{}])[0].get("message") or {}
    found = []
    if msg.get("tool_calls"):
        found.append("tool_calls")
    if msg.get("function_call"):
        found.append("function_call")
    if any((a or {}).get("type") == "url_citation" for a in msg.get("annotations") or []):
        found.append("web_citations")
    if (d.get("choices") or [{}])[0].get("finish_reason") in ("tool_calls", "function_call"):
        found.append("finish_reason=tool_calls")
    return {"tool_free": not found, "found": found}


class OpenRouter:
    """No tools are ever offered to the editing model: no `tools` / `functions` field, no plugins, no `:online`
    (web search) variants. The model can act only by writing ```python / ```forward blocks, which the harness runs
    in the sandbox."""

    def __init__(self, model_cfg, api_key=None):
        self.m = model_cfg
        if ":online" in model_cfg["slug"] or model_cfg.get("plugins") or model_cfg.get("tools"):
            raise SystemExit(f"{model_cfg['slug']}: web search / plugins / tools are not allowed in this benchmark")
        self.effort = model_cfg.get("reasoning_effort")
        self.key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.key:
            raise SystemExit("set OPENROUTER_API_KEY")

    def _messages(self, messages):
        """Anthropic models need explicit cache breakpoints; one on the system message and one on the latest user
        message caches the growing conversation prefix (OpenAI, DeepSeek, Moonshot and Gemini cache automatically)."""
        if not self.m["slug"].startswith("anthropic/"):
            return messages
        out = [dict(x) for x in messages]
        marks = [0, len(out) - 1] if len(out) > 1 else [0]
        for i in marks:
            c = out[i]["content"]
            if isinstance(c, str):
                out[i]["content"] = [{"type": "text", "text": c, "cache_control": {"type": "ephemeral"}}]
        return out

    def chat(self, messages, max_retries=8):
        body = {"model": self.m["slug"], "messages": self._messages(messages),
                "max_tokens": self.m.get("max_output_tokens", 32000), "usage": {"include": True}}
        if self.effort:
            body["reasoning"] = {"effort": self.effort}
        if self.m.get("provider"):
            body["provider"] = self.m["provider"]
        if "temperature" in self.m:
            body["temperature"] = self.m["temperature"]
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                   "X-Title": "weight-space-bench"}
        assert not any(k in body for k in ("tools", "functions", "tool_choice", "plugins")), "no tools allowed"
        delay = 10
        dirty = 0
        for attempt in range(max_retries):
            t0 = time.time()
            try:
                r = requests.post(URL, json=body, headers=headers, timeout=3600)
            except requests.RequestException as e:
                err = f"network: {e}"
            else:
                if r.status_code == 200:
                    d = r.json()
                    if d.get("error"):
                        err = str(d["error"])
                    elif not d.get("choices"):
                        err = f"no choices: {str(d)[:300]}"
                    elif not audit(d)["tool_free"]:
                        dirty += 1                          # discarded, never shown to the harness or the model
                        err = f"reply not tool-free ({audit(d)['found']}); discarded"
                        if dirty >= 3:
                            raise NotIsolated(f"{self.m['slug']}: {dirty} replies in a row used tools: {audit(d)['found']}")
                    else:
                        msg = d["choices"][0]["message"]
                        text = msg.get("content") or ""
                        if isinstance(text, list):
                            text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
                        u = d.get("usage") or {}
                        fin = d["choices"][0].get("finish_reason")
                        if not text.strip() and fin not in ("stop", "end_turn", "length", "max_tokens"):
                            err = f"empty reply (finish_reason={fin})"
                        else:
                            # an empty reply cut at the token limit is a real outcome (the model spent its budget
                            # reasoning), not an API failure: it is returned, never re-bought
                            return {"text": text, "reasoning": msg.get("reasoning"), "usage": u, "audit": audit(d),
                                    "effort": self.effort, "max_tokens": body["max_tokens"],
                                    "discarded_not_tool_free": dirty,
                                    "cost": float(u.get("cost") or 0.0), "finish": d["choices"][0].get("finish_reason"),
                                    "provider": d.get("provider"), "s": round(time.time() - t0, 1)}
                else:
                    err = f"HTTP {r.status_code}: {r.text[:500]}"
                    low = r.text.lower()
                    if (r.status_code in (400, 422) and self.effort not in (None, "high") and "effort" in low):
                        # the provider does not accept this effort (e.g. "max" / "xhigh"): use "high" for the rest
                        # of the run (sticky, so every turn of one run uses the same effort)
                        print(f"  [llm] effort {self.effort!r} rejected; falling back to 'high'", flush=True)
                        self.effort = "high"
                        body["reasoning"] = {"effort": "high"}
                        continue
                    if (r.status_code in (400, 422) and body["max_tokens"] > 32000
                            and any(s in low for s in ("max_tokens", "max tokens", "max_output", "output tokens"))):
                        print(f"  [llm] max_tokens {body['max_tokens']} rejected; using 32000", flush=True)
                        body["max_tokens"] = 32000
                        continue
                    if r.status_code in (400, 413) and any(s in low for s in ("context", "too long", "maximum", "tokens")):
                        raise ContextTooLong(err)
                    if r.status_code in (401, 402, 403):
                        raise LLMError(err)
            print(f"  [llm] attempt {attempt + 1} failed: {err}; retrying in {delay}s", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 600)
        raise LLMError(err)


# ---- Anthropic API (fork): Claude models called directly, not through OpenRouter -------------------------------------
STOP_REASONS = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}


def anthropic_key(env=None, dotenv=None):
    """ANTHROPIC_API_KEY from the environment, else from `.env` at the repository root. Never written anywhere."""
    key = (os.environ if env is None else env).get("ANTHROPIC_API_KEY")
    if key and key.strip():
        return key.strip()
    from pathlib import Path
    path = Path(dotenv) if dotenv else Path(__file__).resolve().parent.parent / ".env"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        k, sep, v = line.strip().partition("=")
        if sep and k.strip().removeprefix("export ").strip() == "ANTHROPIC_API_KEY":
            return v.strip().strip("'\"") or None
    return None


class Anthropic:
    """Messages API of Anthropic, streaming (64,000 output tokens need it), no tools, adaptive thinking left on
    (always on for Opus 5.5 / Sonnet 5.5; its tokens count in max_tokens). Same `chat` contract as OpenRouter."""

    def __init__(self, model_cfg, api_key=None, client=None, dotenv=None):
        self.m = model_cfg
        if model_cfg.get("tools") or model_cfg.get("plugins"):
            raise SystemExit(f"{model_cfg['name']}: tools / plugins are not allowed in this benchmark")
        self.effort = model_cfg.get("reasoning_effort")
        self.key = api_key or anthropic_key(dotenv=dotenv)
        if not self.key and client is None:
            raise SystemExit("set ANTHROPIC_API_KEY (environment variable, or a line ANTHROPIC_API_KEY=... in the "
                             ".env file at the repository root)")
        if client is None:
            import anthropic
            client = anthropic.Anthropic(api_key=self.key, max_retries=0, timeout=3600)   # retries are ours
        self.client = client

    def cost(self, u):
        """USD from usage, at the per-million-token prices of the model (cache writes 1.25x, cache reads 0.1x)."""
        pin, pout = self.m.get("price_in_per_mtok", 0.0), self.m.get("price_out_per_mtok", 0.0)
        fresh = (u.get("input_tokens") or 0) + 1.25 * (u.get("cache_creation_input_tokens") or 0) \
            + 0.1 * (u.get("cache_read_input_tokens") or 0)
        return (fresh * pin + (u.get("output_tokens") or 0) * pout) / 1e6

    def chat(self, messages, max_retries=8):
        import anthropic
        system = "\n\n".join(x["content"] for x in messages if x["role"] == "system")
        kw = {"model": self.m["model_id"], "max_tokens": self.m.get("max_output_tokens", 32000),
              "messages": [x for x in messages if x["role"] != "system"]}
        if system:
            kw["system"] = system
        if self.effort:
            kw["output_config"] = {"effort": self.effort}
        assert not any(k in kw for k in ("tools", "tool_choice", "mcp_servers")), "no tools allowed"
        delay = 10
        err = "no attempt"
        for attempt in range(max_retries):
            t0 = time.time()
            try:
                with self.client.messages.stream(**kw) as stream:
                    msg = stream.get_final_message()
            except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
                raise LLMError(f"HTTP {e.status_code}: {e}") from None
            except anthropic.APIStatusError as e:
                err = f"HTTP {e.status_code}: {str(e)[:500]}"
                low = str(e).lower()
                if e.status_code == 402 or "credit balance" in low or "billing" in low:
                    raise LLMError(err) from None
                if e.status_code < 500 and e.status_code not in (408, 409, 429):
                    if any(s in low for s in ("context", "too long", "maximum", "tokens")):
                        raise ContextTooLong(err) from None
                    raise LLMError(err) from None
                # 429, 500, 529 (overloaded) and the like: retried below
            except (anthropic.APIConnectionError, anthropic.APITimeoutError) as e:
                err = f"network: {e}"
            else:
                blocks = msg.content or []
                if any(b.type in ("tool_use", "server_tool_use") for b in blocks):
                    raise NotIsolated(f"{self.m['model_id']}: the reply used tools")
                text = "".join(b.text for b in blocks if b.type == "text")
                thinking = "".join(getattr(b, "thinking", "") or "" for b in blocks if b.type == "thinking")
                fin = STOP_REASONS.get(msg.stop_reason, msg.stop_reason)
                if not text.strip() and fin not in ("stop", "length"):
                    err = f"empty reply (stop_reason={msg.stop_reason})"
                else:
                    u = msg.usage.model_dump() if hasattr(msg.usage, "model_dump") else dict(msg.usage)
                    inp = (u.get("input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0) \
                        + (u.get("cache_read_input_tokens") or 0)
                    return {"text": text, "reasoning": thinking or None,
                            "usage": {"prompt_tokens": inp, "completion_tokens": u.get("output_tokens") or 0, **u},
                            "audit": {"tool_free": True, "found": []}, "effort": self.effort,
                            "max_tokens": kw["max_tokens"], "discarded_not_tool_free": 0, "cost": self.cost(u),
                            "finish": fin, "provider": "anthropic", "s": round(time.time() - t0, 1)}
            print(f"  [llm] attempt {attempt + 1} failed: {err}; retrying in {delay}s", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 600)
        raise LLMError(err)


def make_client(model_cfg, openrouter=OpenRouter):
    return Anthropic(model_cfg) if model_cfg.get("provider") == "anthropic" else openrouter(model_cfg)
