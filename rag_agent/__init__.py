from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
	from rag_agent.agent import as_tool, configure, rag_query
	from rag_agent.models import RAGResult

__all__ = [
	"rag_query",
	"as_tool",
	"configure",
	"RAGResult",
]


def __getattr__(name: str) -> Any:
	if name in {"rag_query", "as_tool", "configure"}:
		from rag_agent.agent import as_tool, configure, rag_query

		exports = {
			"rag_query": rag_query,
			"as_tool": as_tool,
			"configure": configure,
		}
		return exports[name]

	if name == "RAGResult":
		from rag_agent.models import RAGResult

		exports = {
			"RAGResult": RAGResult,
		}
		return exports[name]

	raise AttributeError(f"module 'rag_agent' has no attribute {name!r}")


def __dir__() -> list[str]:
	return sorted(__all__)
