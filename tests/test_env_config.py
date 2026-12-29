"""Tests for the stdlib .env loader in agent_v2.llm (no real keys).

中文：agent_v2.llm 中标准库 .env 加载器的测试（不使用真实 key）。
"""

import os

from agent_v2.llm import load_env_file


def test_load_env_file_parsing_and_priority(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment line\n"
        "\n"
        "LLM_API_KEY=test-dummy-key  # inline comment stripped\n"
        "LLM_BASE_URL=test-base-url\n"
        'LLM_MODEL="quoted-model"\n'
        "export RAG_BACKEND=qdrant\n"
        "EMPTY_VALUE=\n"
        "EMPTY_WITH_COMMENT=  # only a comment, value must stay empty\n",
        encoding="utf-8",
    )
    for key in (
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "RAG_BACKEND",
        "EMPTY_VALUE",
        "EMPTY_WITH_COMMENT",
    ):
        monkeypatch.delenv(key, raising=False)
    # System environment variable must win over .env.
    # 系统环境变量必须优先于 .env。
    monkeypatch.setenv("LLM_MODEL", "system-model")

    try:
        loaded = load_env_file(env_file)

        assert os.environ["LLM_API_KEY"] == "test-dummy-key"
        assert os.environ["LLM_BASE_URL"] == "test-base-url"
        assert os.environ["LLM_MODEL"] == "system-model"  # not overwritten
        # 未被覆盖
        assert "LLM_MODEL" not in loaded
        assert os.environ["RAG_BACKEND"] == "qdrant"
        assert os.environ["EMPTY_VALUE"] == ""
        assert os.environ["EMPTY_WITH_COMMENT"] == ""
    finally:
        # load_env_file writes os.environ directly; clean up so the dummy
        # key cannot leak into later tests (monkeypatch restores originals).
        # load_env_file 直接写 os.environ；需清理，以免假 key 泄漏到
        # 后续测试（monkeypatch 会恢复原值）。
        for key in (
            "LLM_API_KEY",
            "LLM_BASE_URL",
            "RAG_BACKEND",
            "EMPTY_VALUE",
            "EMPTY_WITH_COMMENT",
        ):
            os.environ.pop(key, None)


def test_load_env_file_missing(tmp_path):
    assert load_env_file(tmp_path / "nope.env") == {}
