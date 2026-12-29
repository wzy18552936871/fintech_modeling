"""v2: LLM + Function Calling + LangGraph + RAG + multi-agent.

v1 ``agent`` package remains as the deterministic fallback; v2 degrades
to it automatically when LLM_API_KEY is not configured.

中文对照：v2：LLM + Function Calling + LangGraph + RAG + 多智能体。
v1 的 ``agent`` 包保留为确定性兜底；未配置 LLM_API_KEY 时 v2 自动降级到它。
"""

from .graph import RiskAgentGraph
from .llm import LLMClient, get_client
from .rag import KnowledgeBase
from .tools_fc import ToolRegistry

__all__ = ["RiskAgentGraph", "LLMClient", "get_client", "KnowledgeBase", "ToolRegistry"]
__version__ = "2.0.0"
