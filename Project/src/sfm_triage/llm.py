"""One wrapper for every LLM call: provider switch, disk cache, retries, usage log.

Gemini, Groq and OpenRouter all expose an OpenAI-compatible endpoint, so one client covers them.
Set these in a .env file (never commit it):

    LLM_PROVIDER=gemini            # gemini | groq | openrouter | xai
    GEMINI_API_KEY=...             # or GROQ_API_KEY / OPENROUTER_API_KEY
    LLM_MODEL=<model name>         # model names change often: copy a current one from the provider's docs

Why a wrapper: (1) free tiers are rate limited, so identical calls are answered from the cache,
which also makes experiments repeatable; (2) every call is logged with tokens and seconds, which the
evaluation needs; (3) switching provider when a quota runs out is one environment variable.
"""
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Optional

PROVIDERS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "xai": ("https://api.x.ai/v1", "XAI_API_KEY"),      # Grok, only if you have an xAI API key with credit
}


ZERO_USAGE = {"prompt": 0, "completion": 0}


def failed_generation(e: Exception) -> str:
    """The model's rejected output, when the provider puts it in a 400 error (Groq: code 'tool_use_failed').

    Some models, asked for a JSON answer while tools are enabled, try to 'call' a tool named json. Groq rejects
    that request but still returns what the model wrote, and that text is our answer.
    """
    body = getattr(e, "body", None)
    if isinstance(body, dict):
        err = body["error"] if isinstance(body.get("error"), dict) else body
        fg = err.get("failed_generation")
        if isinstance(fg, str):
            return fg
    return ""


def recover_failed_generation(text: str, tool_names: list[str]):
    """Turn a rejected generation back into a normal reply, or None if it is not recognisable.

    - a call to a tool we really offered -> a proper tool call
    - a bogus call (e.g. 'json') whose arguments are our diagnosis -> the diagnosis as plain content
    Anything else is not recovered, so the error still surfaces instead of being hidden.
    """
    if not text:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(data, dict):
        return None
    if "name" in data and "arguments" in data:
        name, args = data["name"], data["arguments"]
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                pass
        if name in tool_names:
            return {"content": None, "usage": dict(ZERO_USAGE), "recovered": True, "tool_calls": [
                {"id": "recovered_0", "name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}]}
        data = args if isinstance(args, dict) else {}
    if "verdict" in data:
        return {"content": json.dumps(data), "tool_calls": [], "usage": dict(ZERO_USAGE), "recovered": True}
    return None


def _retryable(e: Exception) -> bool:
    """Retry rate limits, server errors and network errors. A 400/401/404 will fail the same way every time."""
    status = getattr(e, "status_code", None)
    return status is None or status == 429 or status >= 500


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, cache_dir: Optional[str] = "cache/llm",
                 log_path: Optional[str] = "logs/llm_calls.jsonl", max_retries: int = 6):
        self.base_url, self.api_key, self.model = base_url, api_key, model
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.log_path = Path(log_path) if log_path else None
        self.max_retries = max_retries
        self.recovered_calls = 0    # replies rebuilt from a provider's tool_use_failed error
        self._sdk = None

    @classmethod
    def from_env(cls, provider: Optional[str] = None, model: Optional[str] = None, **kw) -> "LLMClient":
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        provider = provider or os.environ.get("LLM_PROVIDER", "gemini")
        base, key_var = PROVIDERS[provider]
        key = os.environ.get(key_var)
        model = model or os.environ.get("LLM_MODEL")
        if not key or not model:
            raise RuntimeError(f"Set {key_var} and LLM_MODEL (see src/sfm_triage/llm.py)")
        return cls(base, key, model, **kw)

    # ---- the only method that touches the network (tests replace it) ----
    def _call(self, payload: dict) -> dict:
        if self._sdk is None:
            from openai import OpenAI
            self._sdk = OpenAI(base_url=self.base_url, api_key=self.api_key)
        r = self._sdk.chat.completions.create(**payload)
        m = r.choices[0].message
        return {
            "content": m.content,
            "tool_calls": [{"id": t.id, "name": t.function.name, "arguments": t.function.arguments}
                           for t in (m.tool_calls or [])],
            "usage": {"prompt": getattr(r.usage, "prompt_tokens", 0), "completion": getattr(r.usage, "completion_tokens", 0)},
        }

    def chat(self, messages: list[dict], tools: Optional[list[dict]] = None, temperature: float = 0.0) -> dict:
        payload = {"model": self.model, "messages": messages, "temperature": temperature}
        if tools:
            payload["tools"] = tools
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        cache_file = self.cache_dir / f"{key}.json" if self.cache_dir else None

        t0 = time.time()
        if cache_file and cache_file.exists():
            out = json.loads(cache_file.read_text())
            cached = True
        else:
            cached, delay, waited = False, 2.0, 0.0
            tool_names = [x["function"]["name"] for x in (tools or [])]
            for attempt in range(self.max_retries):
                t_try = time.time()
                try:
                    out = self._call(payload)
                    out = {**out, "orig_seconds": round(time.time() - t_try, 2)}
                    break
                except Exception as e:
                    rec = recover_failed_generation(failed_generation(e), tool_names)
                    if rec is not None:
                        self.recovered_calls += 1
                        out = {**rec, "orig_seconds": round(time.time() - t_try, 2)}
                        break
                    if not _retryable(e) or attempt == self.max_retries - 1:
                        raise
                    time.sleep(delay)          # rate limit or server error: wait and try again
                    waited += delay
                    delay = min(delay * 2, 30.0)
            # orig_seconds = time of the call that succeeded; time spent waiting after rate limits is kept apart,
            # so a busy free tier does not make the model look slow
            out = {**out, "wait_seconds": round(waited, 2)}
            if cache_file:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(out))
        seconds = round(time.time() - t0, 2)
        out = {**out, "cached": cached, "seconds": seconds, "model": self.model}
        if self.log_path:  # never log the key or the full prompt
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a") as f:
                f.write(json.dumps({"t": time.time(), "model": self.model, "cached": cached, "seconds": seconds,
                                    "usage": out.get("usage"), "recovered": out.get("recovered", False),
                                    "wait_seconds": out.get("wait_seconds", 0), "tool_calls": [c["name"] for c in out.get("tool_calls", [])]}) + "\n")
        return out
