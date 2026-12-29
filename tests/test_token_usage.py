"""Token usage accounting: response.usage -> STATS -> per-case delta.

中文：Token 用量记账：response.usage -> STATS -> 逐用例增量。
"""

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent_v2 import llm as llm_mod
from agent_v2.llm import LLMClient, LLMConfig


def _client_with_usage(usages):
    """Fake client returning one response per usage entry (None = no usage).

    中文：假客户端，每个 usage 条目返回一个响应（None 表示无 usage）。
    """
    client = LLMClient(LLMConfig(base_url="test-endpoint", api_key="test-key", model="m-test"))
    queue = list(usages)

    class _Completions:
        def create(self, **kw):
            usage = queue.pop(0)
            msg = SimpleNamespace(content="ok", tool_calls=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
    client._client = sdk
    return client


def test_usage_accumulates_and_delta():
    llm_mod.reset_stats()
    client = _client_with_usage(
        [
            SimpleNamespace(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            SimpleNamespace(prompt_tokens=50, completion_tokens=10, total_tokens=60),
        ]
    )
    snap = llm_mod.stats_snapshot()
    client.chat([{"role": "user", "content": "a"}])
    d1 = llm_mod.stats_delta(snap)
    assert (d1["prompt_tokens"], d1["completion_tokens"], d1["total_tokens"]) == (100, 20, 120)
    snap2 = llm_mod.stats_snapshot()
    client.chat([{"role": "user", "content": "b"}])
    d2 = llm_mod.stats_delta(snap2)
    assert d2["total_tokens"] == 60
    assert llm_mod.STATS["total_tokens"] == 180
    assert llm_mod.STATS["usage_missing"] == 0


def test_missing_usage_counts_zero_and_flags():
    llm_mod.reset_stats()
    client = _client_with_usage([None])
    client.chat([{"role": "user", "content": "a"}])
    assert llm_mod.STATS["total_tokens"] == 0
    assert llm_mod.STATS["usage_missing"] == 1
    assert llm_mod.STATS["successes"] == 1


def test_total_defaults_to_prompt_plus_completion():
    llm_mod.reset_stats()
    client = _client_with_usage(
        [SimpleNamespace(prompt_tokens=7, completion_tokens=3, total_tokens=0)]
    )
    client.chat([{"role": "user", "content": "a"}])
    assert llm_mod.STATS["total_tokens"] == 10


def _client_with_tool_calls():
    """Fake client: turn1 tool call, turn2 plain answer.

    中文：假客户端：第一轮工具调用，第二轮普通回答。
    """
    client = LLMClient(LLMConfig(base_url="test-endpoint", api_key="test-key", model="m-test"))
    responses = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                id="1", function=SimpleNamespace(name="run_eda", arguments="{}")
                            )
                        ],
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=200, completion_tokens=30, total_tokens=230),
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=None))],
            usage=SimpleNamespace(prompt_tokens=300, completion_tokens=40, total_tokens=340),
        ),
    ]
    queue = list(responses)

    class _Completions:
        def create(self, **kw):
            return queue.pop(0)

    client._client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
    return client


def test_call_log_per_step_detail_and_slicing():
    llm_mod.reset_stats()
    client = _client_with_tool_calls()
    mark = llm_mod.call_log_mark()
    client.chat_with_tools([{"role": "user", "content": "go"}], tools=[])
    mid = llm_mod.call_log_mark()
    client.chat([{"role": "user", "content": "hi"}])

    first = llm_mod.call_log_since(mark)[:1]
    assert len(first) == 1
    e = first[0]
    assert e["seq"] == 1 and e["model"] == "m-test" and e["timestamp"]
    assert (e["prompt_tokens"], e["completion_tokens"], e["total_tokens"]) == (200, 30, 230)
    assert e["has_tool_calls"] and e["tool_names"] == ["run_eda"]
    assert e["elapsed_sec"] >= 0 and e["status"] == "ok"

    rest = llm_mod.call_log_since(mid)
    assert len(rest) == 1 and rest[0]["seq"] == 2
    assert not rest[0]["has_tool_calls"] and rest[0]["tool_names"] == []
    # Detail sums match the aggregate STATS (report header vs detail).
    # 明细之和与汇总 STATS 一致（报告表头 vs 明细）。
    assert sum(x["total_tokens"] for x in llm_mod.CALL_LOG) == llm_mod.STATS["total_tokens"] == 570


def test_call_log_records_failure_and_reset_clears():
    llm_mod.reset_stats()
    client = LLMClient(LLMConfig(base_url="test-endpoint", api_key="test-key", model="m-test"))

    class _Completions:
        def create(self, **kw):
            raise ValueError("boom")

    client._client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
    try:
        client.chat([{"role": "user", "content": "a"}])
    except ValueError:
        pass
    assert len(llm_mod.CALL_LOG) == 1
    assert llm_mod.CALL_LOG[0]["status"] == "error"
    assert llm_mod.CALL_LOG[0]["error"] == "ValueError"
    assert llm_mod.CALL_LOG[0]["total_tokens"] == 0
    llm_mod.reset_stats()
    assert llm_mod.CALL_LOG == []
