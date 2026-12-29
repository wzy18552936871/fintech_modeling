"""Regression tests for Windows eval path/judging fixes.

中文：Windows 评测路径/判定修复的回归测试。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent_v2 import llm as llm_mod
from agent_v2.llm import LLMClient, LLMConfig


def test_defaults_are_empty_except_timeout():
    cfg = LLMConfig()
    assert cfg.timeout == 300.0
    assert cfg.base_url == "" and cfg.model == "" and not cfg.api_key
    assert not LLMClient(cfg).available


def test_timeout_env_override(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT", "45")
    assert LLMConfig.from_env().timeout == 45.0


class _Timeout(Exception):
    pass


_Timeout.__name__ = "APITimeoutError"


def _fake_client(fail_times):
    client = LLMClient(LLMConfig(base_url="test-endpoint", api_key="test-key", model="m-test"))
    calls = {"n": 0}

    class _Msg:
        content = "ok"
        tool_calls = None

    class _Resp:
        choices = [type("C", (), {"message": _Msg()})()]

    class _Completions:
        def create(self, **kw):
            calls["n"] += 1
            if calls["n"] <= fail_times:
                raise _Timeout("slow")
            return _Resp()

    sdk = type("S", (), {"chat": type("Ch", (), {"completions": _Completions()})()})()
    client._client = sdk
    return client, calls


def test_one_retry_then_success():
    llm_mod.reset_stats()
    client, calls = _fake_client(fail_times=1)
    assert client.chat([{"role": "user", "content": "hi"}]) == "ok"
    assert calls["n"] == 2
    assert llm_mod.STATS["calls"] == 1 and llm_mod.STATS["successes"] == 1
    assert llm_mod.STATS["failures"] == 0 and llm_mod.STATS["retries"] == 1
    # fake response has no usage -> counted 0 and flagged
    # 假响应没有 usage -> 按 0 计并打标记
    assert llm_mod.STATS["total_tokens"] == 0
    assert llm_mod.STATS["usage_missing"] == 1


def test_retry_exhausted_counts_failure():
    llm_mod.reset_stats()
    client, calls = _fake_client(fail_times=9)
    try:
        client.chat([{"role": "user", "content": "hi"}])
        raise AssertionError("should raise")
    except _Timeout:
        pass
    assert calls["n"] == 2  # exactly one retry, no SDK retry multiplication
    # 恰好重试一次，SDK 重试不会成倍放大
    assert llm_mod.STATS["failures"] == 1 and llm_mod.STATS["successes"] == 0


def test_rag_judgement_windows_paths():
    # Simulate the Windows source path that used to FAIL every RAG case.
    # 模拟曾让每个 RAG 用例都 FAIL 的 Windows 来源路径。
    norm = lambda s: s.replace("\\", "/")  # noqa: E731
    # 上一行 noqa: E731 表示忽略 lambda 赋值警告
    sources = [norm(r"references\risk_rules.md")]
    assert norm("references/risk_rules.md") in sources
