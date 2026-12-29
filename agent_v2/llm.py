"""OpenAI-compatible LLM client with rule-based fallback.

Configuration comes from the environment (never commit a real key):
  LLM_BASE_URL  your OpenAI-compatible endpoint (no default; empty = unset)
  LLM_API_KEY   your key (no default; empty = unset)
  LLM_MODEL     your model name (no default; empty = unset)
  LLM_TIMEOUT   per-request timeout seconds (empty = 300)
  LLM_TEMPERATURE sampling temperature (empty = 0.1)

Two ways to provide it, system environment variables win:
  1. System / PyCharm run-configuration environment variables (preferred).
  2. A ``.env`` file in the project root (copy ``.env.example`` to ``.env``
     and fill it in; ``.env`` is git-ignored). Loaded automatically at
     import time by :func:`load_env_file` below -- pure stdlib parsing,
     no python-dotenv dependency. Variables already present in
     ``os.environ`` are never overwritten by ``.env`` values.

When any of LLM_BASE_URL / LLM_API_KEY / LLM_MODEL is unset or empty the
client reports ``available=False`` and every caller must degrade to the
deterministic rule planner (v1 ``agent`` package), so the whole project
self-tests offline with zero credentials and no endpoint configured.

中文对照：兼容 OpenAI 接口的 LLM 客户端，带规则型兜底。
配置来自环境变量（切勿提交真实 key）：LLM_BASE_URL 为你的兼容接口地址
（无默认值，空表示未设置）、LLM_API_KEY 为你的 key（无默认值，空表示
未设置）、LLM_MODEL 为模型名（无默认值，空表示未设置）、LLM_TIMEOUT
为单请求超时秒数（空表示 300）、LLM_TEMPERATURE 为采样温度（空表示 0.1）。
两种提供方式，系统环境变量优先：
  1. 系统 / PyCharm 运行配置的环境变量（推荐）。
  2. 项目根目录的 ``.env`` 文件（把 ``.env.example`` 复制为 ``.env``
     并填写；``.env`` 已被 git 忽略）。导入时由下方的
     :func:`load_env_file` 自动加载——纯标准库解析，不依赖
     python-dotenv。``os.environ`` 中已有的变量绝不被 ``.env`` 覆盖。
当 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL 任一未设置或为空时，客户端
报告 ``available=False``，所有调用方必须降级到确定性规则规划器
（v1 的 ``agent`` 包），因此整个项目可在零凭据、未配置接口的情况下
离线自测。
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_BASE_URL = ""  # intentionally empty: set LLM_BASE_URL yourself
# 刻意留空：请自行设置 LLM_BASE_URL
DEFAULT_MODEL = ""  # intentionally empty: set LLM_MODEL yourself
# 刻意留空：请自行设置 LLM_MODEL
DEFAULT_TIMEOUT = 300.0

# Process-wide call statistics so eval can report honestly whether the
# LLM actually answered or every call fell back to the rule planner.
# Token fields accumulate response.usage per successful call:
#   prompt_tokens / completion_tokens / total_tokens
#   usage_missing: successful calls whose response carried no usage
#   (counted as 0 tokens and flagged, never silently invented)
# 进程级调用统计，使评测能如实报告 LLM 究竟真的回答了，还是每次调用
# 都降级到了规则规划器。Token 字段按每次成功调用累加 response.usage：
#   prompt_tokens / completion_tokens / total_tokens
#   usage_missing：响应中没有 usage 的成功调用次数
#   （按 0 token 计并打标记，绝不悄悄编造）
STATS = {
    "calls": 0,
    "successes": 0,
    "failures": 0,
    "retries": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
    "usage_missing": 0,
}

TOKEN_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")

# Per-call detail log (one entry per logical LLM call, chat and eval
# alike): seq / timestamp / model / tokens / tool names / elapsed.
# Eval slices it per case via call_log_mark()/call_log_since() so the
# report can show which step (EDA / selection / training / ...) costs
# the most tokens, not just the per-case total.
# 逐调用明细日志（每次逻辑 LLM 调用一条，对话与评测同理）：
# 序号 / 时间戳 / 模型 / token 数 / 工具名 / 耗时。
# 评测通过 call_log_mark()/call_log_since() 按用例切片，使报告能展示
# 哪一步（EDA / 筛选 / 训练 / ……）最耗 token，而不只是用例总计。
CALL_LOG: list[dict[str, Any]] = []


def reset_stats() -> None:
    for k in STATS:
        STATS[k] = 0
    CALL_LOG.clear()


def call_log_mark() -> int:
    """Snapshot marker: pass to call_log_since() to slice later calls.

    中文：快照标记：传给 call_log_since() 以切出之后的调用。
    """
    return len(CALL_LOG)


def call_log_since(mark: int) -> list[dict[str, Any]]:
    """Copies of CALL_LOG entries appended after ``mark``.

    中文：``mark`` 之后追加的 CALL_LOG 条目的副本。
    """
    return [dict(e, tool_names=list(e["tool_names"])) for e in CALL_LOG[mark:]]


def stats_snapshot() -> dict[str, int]:
    """Copy of current STATS; diff two snapshots for per-case usage.

    中文：当前 STATS 的副本；两个快照做差可得单个用例的用量。
    """
    return dict(STATS)


def stats_delta(before: dict[str, int], after: dict[str, int] | None = None) -> dict[str, int]:
    """Usage between a snapshot and now (or a second snapshot).

    中文：某个快照与现在（或第二个快照）之间的用量。
    """
    after = after if after is not None else STATS
    return {k: after.get(k, 0) - before.get(k, 0) for k in STATS}


def _record_usage(resp: Any) -> tuple[int, int, int, bool]:
    """Accumulate response.usage into STATS (0 + flag when absent).

    Returns (prompt, completion, total, usage_missing) for CALL_LOG.

    中文对照：把 response.usage 累加进 STATS（缺失时记 0 并打标记）。
    返回 (prompt, completion, total, usage_missing) 供 CALL_LOG 使用。
    """
    usage = getattr(resp, "usage", None)
    if usage is None:
        STATS["usage_missing"] += 1
        return 0, 0, 0, True
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion = int(getattr(usage, "completion_tokens", 0) or 0)
    total = int(getattr(usage, "total_tokens", 0) or 0) or prompt + completion
    STATS["prompt_tokens"] += prompt
    STATS["completion_tokens"] += completion
    STATS["total_tokens"] += total
    return prompt, completion, total, False


def _tool_names(resp: Any) -> list[str]:
    try:
        msg = resp.choices[0].message
        return [tc.function.name for tc in (msg.tool_calls or [])]
    except Exception:
        return []


def _append_call_log(
    model: str,
    prompt: int,
    completion: int,
    total: int,
    usage_missing: bool,
    tool_names: list[str],
    elapsed: float,
    status: str,
    error: str | None = None,
) -> dict[str, Any]:
    entry = {
        "seq": len(CALL_LOG) + 1,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "usage_missing": usage_missing,
        "has_tool_calls": bool(tool_names),
        "tool_names": list(tool_names),
        "elapsed_sec": round(elapsed, 3),
        "status": status,
        "error": error,
    }
    CALL_LOG.append(entry)
    return entry


# Project root = parent of the agent_v2 package directory.
# 项目根目录 = agent_v2 包目录的父目录。
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_env_file(path: Path | None = None) -> dict[str, str]:
    """Load KEY=VALUE pairs from the project-root ``.env`` into os.environ.

    Pure-stdlib parser (no python-dotenv): blank lines and ``#`` comment
    lines are skipped, an optional ``export `` prefix is accepted, values
    may be single/double quoted, and an unquoted trailing `` # comment``
    is stripped. System environment variables take precedence: a key
    already in ``os.environ`` is never overwritten. Returns the dict of
    variables actually set from the file (empty if no file exists).

    中文对照：把项目根 ``.env`` 中的 KEY=VALUE 读入 os.environ。
    纯标准库解析（不依赖 python-dotenv）：跳过空行与 ``#`` 注释行，
    接受可选的 ``export `` 前缀，值可带单/双引号，无引号值末尾的
    `` # comment`` 会被剥掉。系统环境变量优先：``os.environ`` 中已有
    的 key 绝不覆盖。返回实际从文件设置的变量字典（文件不存在时为空）。
    """
    env_path = path or (PROJECT_ROOT / ".env")
    loaded: dict[str, str] = {}
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return loaded  # no .env -> system env / defaults only
        # 没有 .env -> 只用系统环境变量 / 默认值
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif value.startswith("#"):
            value = ""  # empty value with only a trailing comment
            # 空值，后面只有尾随注释
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    if loaded:
        log.info("loaded %d var(s) from %s: %s", len(loaded), env_path, ", ".join(sorted(loaded)))
    return loaded


# Load .env at import time so RAG_BACKEND/QDRANT_URL/OLLAMA_URL from the
# same file are also visible when agent_v2.rag reads the environment.
# 导入时加载 .env，使同一文件中的 RAG_BACKEND/QDRANT_URL/OLLAMA_URL
# 在 agent_v2.rag 读取环境变量时也可见。
load_env_file()


@dataclass
class LLMConfig:
    base_url: str = DEFAULT_BASE_URL
    api_key: str | None = None
    model: str = DEFAULT_MODEL
    temperature: float = 0.1
    timeout: float = DEFAULT_TIMEOUT

    @classmethod
    def from_env(cls) -> LLMConfig:
        load_env_file()  # idempotent; system env vars still win
        # 幂等；系统环境变量仍然优先
        return cls(
            base_url=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL).strip(),
            api_key=os.environ.get("LLM_API_KEY") or None,
            model=os.environ.get("LLM_MODEL", DEFAULT_MODEL).strip(),
            temperature=float(os.environ.get("LLM_TEMPERATURE") or "0.1"),
            timeout=float(os.environ.get("LLM_TIMEOUT") or DEFAULT_TIMEOUT),
        )


class LLMClient:
    """Thin wrapper over the OpenAI SDK; supports chat + function calling.

    中文：OpenAI SDK 的薄封装；支持对话与 function calling。
    """

    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig.from_env()
        self._client = None

    @property
    def missing_config(self) -> list[str]:
        missing = []
        if not self.config.base_url:
            missing.append("LLM_BASE_URL")
        if not self.config.api_key:
            missing.append("LLM_API_KEY")
        if not self.config.model:
            missing.append("LLM_MODEL")
        return missing

    @property
    def available(self) -> bool:
        return not self.missing_config

    def _sdk(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=self.config.timeout,
                # SDK retries would multiply a 300s timeout; we do exactly
                # one explicit retry in _create() instead.
                # SDK 自带重试会把 300 秒超时成倍放大；改为在 _create()
                # 中恰好做一次显式重试。
                max_retries=0,
            )
        return self._client

    def _create(self, **kwargs):
        """One completion call with a single retry on timeout/connection
        errors (free endpoints often stall once, then answer).

        中文对照：一次补全调用，超时/连接错误时重试一次
        （免费接口常先卡一次、然后才回答）。
        """
        STATS["calls"] += 1
        t0 = time.time()
        try:
            resp = self._sdk().chat.completions.create(
                model=self.config.model,
                temperature=self.config.temperature,
                **kwargs,
            )
        except Exception as exc:
            if type(exc).__name__ not in ("APITimeoutError", "APIConnectionError"):
                STATS["failures"] += 1
                _append_call_log(
                    self.config.model,
                    0,
                    0,
                    0,
                    True,
                    [],
                    time.time() - t0,
                    "error",
                    type(exc).__name__,
                )
                raise
            STATS["retries"] += 1
            log.warning("LLM call %s; retrying once", type(exc).__name__)
            try:
                resp = self._sdk().chat.completions.create(
                    model=self.config.model,
                    temperature=self.config.temperature,
                    **kwargs,
                )
            except Exception as exc:
                STATS["failures"] += 1
                _append_call_log(
                    self.config.model,
                    0,
                    0,
                    0,
                    True,
                    [],
                    time.time() - t0,
                    "error",
                    type(exc).__name__,
                )
                raise
        STATS["successes"] += 1
        prompt, completion, total, missing = _record_usage(resp)
        _append_call_log(
            self.config.model,
            prompt,
            completion,
            total,
            missing,
            _tool_names(resp),
            time.time() - t0,
            "ok",
        )
        return resp

    def chat(self, messages: list[dict[str, str]]) -> str:
        if not self.available:
            raise RuntimeError(
                "LLM config incomplete (missing "
                + ", ".join(self.missing_config)
                + "); set it in .env or environment, or use rule fallback"
            )
        resp = self._create(messages=messages)
        return resp.choices[0].message.content or ""

    def chat_with_tools(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """One function-calling turn.

        Returns {"content": str|None, "tool_calls": [{"name","arguments"}]}.
        Arguments are parsed JSON; unparseable arguments are returned raw
        under "_raw" so the caller can log/repair instead of crashing.

        中文对照：一轮 function calling。
        返回 {"content": str|None, "tool_calls": [{"name","arguments"}]}。
        参数为解析后的 JSON；无法解析的参数原样放在 "_raw" 下，
        使调用方可以记录/修复而不是崩溃。
        """
        if not self.available:
            raise RuntimeError(
                "LLM config incomplete (missing "
                + ", ".join(self.missing_config)
                + "); set it in .env or environment, or use rule fallback"
            )
        resp = self._create(messages=messages, tools=tools, tool_choice="auto")
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_raw": tc.function.arguments}
            calls.append({"id": tc.id, "name": tc.function.name, "arguments": args})
        return {"content": msg.content, "tool_calls": calls}


def get_client() -> LLMClient:
    client = LLMClient()
    if not client.available:
        log.info("LLM_API_KEY unset -> rule-based fallback planner")
    return client
