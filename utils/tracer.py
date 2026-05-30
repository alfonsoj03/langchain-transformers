"""Console tracing and tool usage tracking for ReAct agents."""

from __future__ import annotations

import re
from typing import Any, Optional

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.outputs import LLMResult

VALID_TOOL_NAMES = frozenset(
    {
        "extract_article",
        "spacy_ner",
        "transformers_classify",
        "sentence_embed",
    }
)


def _is_recordable_tool(tool_name: str) -> bool:
    if not tool_name or tool_name == "_Exception" or "**" in tool_name:
        return False
    raw = tool_name.strip().strip("*").strip()
    return raw in VALID_TOOL_NAMES


class ToolUsageTracker:
    """Chronological record of tools invoked per agent."""

    def __init__(self) -> None:
        self._history: dict[str, list[str]] = {}

    def record(self, agent_name: str, tool_name: str) -> None:
        if agent_name not in self._history:
            self._history[agent_name] = []
        display = _display_tool_name(tool_name)
        self._history[agent_name].append(display)

    def get_history(self) -> dict[str, list[str]]:
        return {k: list(v) for k, v in self._history.items()}

    def reset_agent(self, agent_name: str) -> None:
        self._history[agent_name] = []


def _display_tool_name(tool_name: str) -> str:
    mapping = {
        "extract_article": "Article Extraction Tool",
        "spacy_ner": "spaCy",
        "transformers_classify": "Transformers",
        "sentence_embed": "Sentence Transformers",
    }
    return mapping.get(tool_name, tool_name)


class ReActTracer(BaseCallbackHandler):
    """Prints Thought / Action / Observation blocks per agent."""

    def __init__(self, agent_name: str, tool_tracker: Optional[ToolUsageTracker] = None) -> None:
        super().__init__()
        self.agent_name = agent_name
        self.tool_tracker = tool_tracker
        self._current_thought: str = ""
        self._printed_header = False

    def _ensure_header(self) -> None:
        if not self._printed_header:
            print(f"\n[{self.agent_name}]\n")
            self._printed_header = True

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        **kwargs: Any,
    ) -> None:
        self._ensure_header()

    def on_agent_action(self, action: AgentAction, **kwargs: Any) -> None:
        self._ensure_header()
        thought = self._current_thought.strip() or "(reasoning step)"
        print("Thought:")
        print(thought)
        print()
        print("Action:")
        display = (
            _display_tool_name(action.tool)
            if _is_recordable_tool(action.tool)
            else action.tool
        )
        print(display)
        print()
        if self.tool_tracker and _is_recordable_tool(action.tool):
            self.tool_tracker.record(self.agent_name, action.tool)

    def on_tool_end(self, output: str, **kwargs: Any) -> None:
        self._ensure_header()
        preview = _truncate_observation(str(output))
        print("Observation:")
        print(preview)
        print()
        self._current_thought = ""

    def on_tool_error(self, error: BaseException, **kwargs: Any) -> None:
        self._ensure_header()
        print("Observation:")
        print(f"Tool error: {error}")
        print()

    def on_agent_finish(self, finish: AgentFinish, **kwargs: Any) -> None:
        self._ensure_header()
        output = finish.return_values.get("output", finish.log)
        print("Final Result:")
        print(_truncate_observation(str(output), max_len=2000))
        print()

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        if not response.generations:
            return
        text = response.generations[0][0].text
        thought = _extract_thought(text)
        if thought:
            self._current_thought = thought


def _extract_thought(text: str) -> str:
    """Parse ReAct 'Thought:' section from LLM output."""
    patterns = [
        r"Thought:\s*(.*?)(?=\n(?:Action:|Final Answer:)|\Z)",
        r"thought:\s*(.*?)(?=\n(?:action:|final answer:)|\Z)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
    if "Action:" not in text and "Final Answer:" not in text:
        return text.strip()[:500]
    return ""


def _truncate_observation(text: str, max_len: int = 800) -> str:
    text = text.strip()
    if len(text) <= max_len:
        return text
    return text[:max_len] + "\n... (truncated)"
