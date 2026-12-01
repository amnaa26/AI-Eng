import json

import pytest

import sfm_triage.llm as llm
from sfm_triage.llm import LLMClient, failed_generation, recover_failed_generation

# the real text Groq returned when gpt-oss-120b tried to "call" a tool named json (from the user's Kaggle run)
REAL_FAILED = ('{"name": "json", "arguments": {\n  "verdict": "failing",\n  "cause": "blur",\n  "evidence": [\n'
               '    "5 blurry images",\n    "blur_low_fraction 0.31"\n  ],\n  "advice": "Retake the blurry photos.",\n'
               '  "retake_images": [\n    "a.png",\n    "b.png"\n  ]\n}}')


class ApiError(Exception):
    def __init__(self, status, body=None):
        super().__init__(f"HTTP {status}")
        self.status_code, self.body = status, body


def test_recovers_diagnosis_from_bogus_json_tool_call():
    r = recover_failed_generation(REAL_FAILED, ["quality_report"])
    assert r["recovered"] and r["tool_calls"] == []
    d = json.loads(r["content"])
    assert d["verdict"] == "failing" and d["retake_images"] == ["a.png", "b.png"]


def test_recovers_a_real_tool_call():
    text = json.dumps({"name": "quality_report", "arguments": {}})
    r = recover_failed_generation(text, ["quality_report"])
    assert r["content"] is None and r["tool_calls"][0]["name"] == "quality_report"


def test_unrecognised_text_is_not_recovered():
    for text in ("", "not json at all", '{"name": "json", "arguments": {"foo": 1}}', "[1, 2]"):
        assert recover_failed_generation(text, ["quality_report"]) is None


def test_failed_generation_reads_both_error_shapes():
    assert failed_generation(ApiError(400, {"code": "tool_use_failed", "failed_generation": "x"})) == "x"
    assert failed_generation(ApiError(400, {"error": {"failed_generation": "y"}})) == "y"
    assert failed_generation(ApiError(400, {"message": "bad"})) == "" and failed_generation(RuntimeError()) == ""


def make_client(tmp_path, script):
    class Scripted(LLMClient):
        calls = 0

        def _call(self, payload):
            Scripted.calls += 1
            item = script.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
    return Scripted("http://x", "k", "m", cache_dir=str(tmp_path / "c"), log_path=str(tmp_path / "l.jsonl")), Scripted


TOOLS = [{"type": "function", "function": {"name": "quality_report"}}]
MSG = [{"role": "user", "content": "q"}]
OK = {"content": "hi", "tool_calls": [], "usage": {"prompt": 5, "completion": 1}}


def test_chat_recovers_without_retrying_and_caches(tmp_path):
    c, S = make_client(tmp_path, [ApiError(400, {"code": "tool_use_failed", "failed_generation": REAL_FAILED})])
    out = c.chat(MSG, tools=TOOLS)
    assert out["recovered"] and json.loads(out["content"])["cause"] == "blur"
    assert S.calls == 1 and c.recovered_calls == 1
    assert c.chat(MSG, tools=TOOLS)["cached"] and S.calls == 1


def test_chat_does_not_retry_a_plain_400(tmp_path):
    c, S = make_client(tmp_path, [ApiError(400, {"message": "bad request"}), OK])
    with pytest.raises(ApiError):
        c.chat(MSG, tools=TOOLS)
    assert S.calls == 1


def test_chat_retries_rate_limits_and_reports_the_wait(tmp_path, monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    c, S = make_client(tmp_path, [ApiError(429), ApiError(503), OK])
    out = c.chat(MSG, tools=TOOLS)
    assert out["content"] == "hi" and S.calls == 3 and out["wait_seconds"] == 6.0


def test_chat_gives_up_after_max_retries(tmp_path, monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    c, S = make_client(tmp_path, [ApiError(429)] * 6)
    with pytest.raises(ApiError):
        c.chat(MSG, tools=TOOLS)
    assert S.calls == 6


def test_agent_survives_the_groq_error_end_to_end(tmp_path, scene):
    """The crash from the Kaggle run: the final answer arrives inside a rejected 'json' tool call."""
    from sfm_triage.agent import run_agent
    failed = json.dumps({"name": "json", "arguments": {"verdict": "failing", "cause": "blur", "evidence": [],
                                                       "advice": "Retake the blurry photos.", "retake_images": []}})
    first = {"content": None, "usage": {"prompt": 10, "completion": 2},
             "tool_calls": [{"id": "c1", "name": "quality_report", "arguments": "{}"}]}
    c, S = make_client(tmp_path, [first, ApiError(400, {"code": "tool_use_failed", "failed_generation": failed})])
    run = run_agent(c, scene, "agent_checks")
    assert run.error is None and run.diagnosis.verdict == "failing" and run.diagnosis.cause == "blur"
    assert run.recovered_calls == 1 and run.valid_first_try and S.calls == 2
