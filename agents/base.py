"""Shared LangChain ReAct agent factory (LangChain only, no LangGraph)."""

from __future__ import annotations

import re
import time
from typing import Any, Sequence

from dotenv import load_dotenv
from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_classic.agents.agent import AgentFinish
from langchain_classic.agents.output_parsers import ReActSingleInputOutputParser
from langchain_core.utils.input import get_color_mapping
from langchain_core.agents import AgentAction, AgentFinish as CoreAgentFinish
from langchain_core.callbacks import CallbackManagerForChainRun
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import BaseTool
from agents.cursor_llm import ChatCursor, get_cursor_llm

from utils.tracer import ReActTracer, ToolUsageTracker, _truncate_observation

load_dotenv()

REACT_TEMPLATE = """You are an AI assistant with access to tools.

{tools}

Use the following format:

Thought: think about what to do next
Action: the action to take, must be exactly one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat as many times as needed)
Thought: I have enough information to write the final answer
Final Answer: the final answer

CRITICAL FORMAT RULES:
- Action must be exactly one of [{tool_names}] — plain text only, no markdown, no asterisks, no extra spaces.
- Action Input must be the actual content, never a placeholder like [article text here].
- Never use bold (**) or any markdown formatting in Thought/Action/Action Input lines.
- Write exactly ONE Thought/Action/Action Input block per step, or one Final Answer block.
- You can call the same tool multiple times with different inputs if useful.

Begin!

{agent_instructions}

Question: {input}
Thought:{agent_scratchpad}"""


_REACT_LABELS = ("Thought", "Action", "Action Input", "Final Answer")


def _normalize_react_llm_output(text: str) -> str:
    """Strip common markdown wrappers from Cursor Cloud Agent replies."""
    normalized = text
    for label in _REACT_LABELS:
        normalized = re.sub(
            rf"\*\*\s*{re.escape(label)}\s*:\s*\*\*",
            f"{label}:",
            normalized,
            flags=re.IGNORECASE,
        )
        normalized = re.sub(
            rf"\*\*\s*{re.escape(label)}\s*:\*\*",
            f"{label}:",
            normalized,
            flags=re.IGNORECASE,
        )
        normalized = re.sub(
            rf"\*\*{re.escape(label)}\s*:\*\*",
            f"{label}:",
            normalized,
            flags=re.IGNORECASE,
        )
    return normalized


def _normalize_action_name(action: str) -> str:
    """Strip markdown/whitespace from parsed tool names."""
    cleaned = action.strip().strip("*").strip()
    aliases = {
        "spacy": "spacy_ner",
        "transformers": "transformers_classify",
        "sentence transformers": "sentence_embed",
        "sentence_transformers": "sentence_embed",
    }
    key = cleaned.lower().replace(" ", "_")
    return aliases.get(key, cleaned)


class MarkdownTolerantReActOutputParser(ReActSingleInputOutputParser):
    """ReAct parser that tolerates **Action:**-style markdown from Cloud Agents."""

    def parse(self, text: str) -> AgentAction | CoreAgentFinish:
        result = super().parse(_normalize_react_llm_output(text))
        if isinstance(result, AgentAction):
            return AgentAction(
                _normalize_action_name(result.tool),
                result.tool_input,
                result.log,
            )
        return result


def get_llm() -> ChatCursor:
    return get_cursor_llm()


def _truncate_action_input(tool_input: str, max_len: int = 120) -> str:
    text = str(tool_input).strip()
    if len(text) <= max_len:
        return text
    return text[:max_len] + "..."


def build_forced_steps(
    agent_name: str,
    tool_tracker: ToolUsageTracker,
    steps: Sequence[tuple[BaseTool, str]],
) -> list[tuple[AgentAction, str]]:
    """Run tools in Python and return ReAct intermediate_steps for the executor."""
    forced: list[tuple[AgentAction, str]] = []
    for tool, tool_input in steps:
        observation = str(tool.invoke(tool_input))
        tool_tracker.record(agent_name, tool.name)
        log = (
            "Thought: (pipeline prepared — tool executed before ReAct loop)\n"
            f"Action: {tool.name}\n"
            f"Action Input: {_truncate_action_input(tool_input)}"
        )
        forced.append(
            (
                AgentAction(tool=tool.name, tool_input=tool_input, log=log),
                observation,
            )
        )
    return forced


def _print_seeded_steps(
    agent_name: str,
    steps: list[tuple[AgentAction, str]],
) -> None:
    """Mirror ReAct console output for pre-seeded tool observations."""
    from utils.tracer import _display_tool_name, _is_recordable_tool

    print(f"\n[{agent_name}]\n")
    for action, observation in steps:
        print("Thought:")
        print("(pipeline prepared — tool executed before ReAct loop)")
        print()
        display = (
            _display_tool_name(action.tool)
            if _is_recordable_tool(action.tool)
            else action.tool
        )
        print("Action:")
        print(display)
        print()
        print("Observation:")
        print(_truncate_observation(observation))
        print()


class AgentExecutorWithSeedSteps(AgentExecutor):
    """AgentExecutor that honors initial intermediate_steps passed in invoke inputs."""

    def _call(
        self,
        inputs: dict[str, str],
        run_manager: CallbackManagerForChainRun | None = None,
    ) -> dict[str, Any]:
        seed_raw = inputs.pop("intermediate_steps", None)
        if not seed_raw:
            return super()._call(inputs, run_manager=run_manager)

        name_to_tool_map = {tool.name: tool for tool in self.tools}
        color_mapping = get_color_mapping(
            [tool.name for tool in self.tools],
            excluded_colors=["green", "red"],
        )
        intermediate_steps: list[tuple[AgentAction, str]] = list(seed_raw)
        iterations = 0
        time_elapsed = 0.0
        start_time = time.time()
        while self._should_continue(iterations, time_elapsed):
            next_step_output = self._take_next_step(
                name_to_tool_map,
                color_mapping,
                inputs,
                intermediate_steps,
                run_manager=run_manager,
            )
            if isinstance(next_step_output, AgentFinish):
                return self._return(
                    next_step_output,
                    intermediate_steps,
                    run_manager=run_manager,
                )

            intermediate_steps.extend(next_step_output)
            if len(next_step_output) == 1:
                next_step_action = next_step_output[0]
                tool_return = self._get_tool_return(next_step_action)
                if tool_return is not None:
                    return self._return(
                        tool_return,
                        intermediate_steps,
                        run_manager=run_manager,
                    )
            iterations += 1
            time_elapsed = time.time() - start_time
        output = self._action_agent.return_stopped_response(
            self.early_stopping_method,
            intermediate_steps,
            **inputs,
        )
        return self._return(output, intermediate_steps, run_manager=run_manager)


class AgentRunContext:
    """Holds executor and tracing context for a single agent run."""

    def __init__(
        self,
        executor: AgentExecutor,
        agent_name: str,
        tool_tracker: ToolUsageTracker,
        llm: ChatCursor,
    ) -> None:
        self.executor = executor
        self.agent_name = agent_name
        self.tool_tracker = tool_tracker
        self.llm = llm


def build_react_executor(
    agent_name: str,
    agent_instructions: str,
    tool_tracker: ToolUsageTracker,
    tools: Sequence[BaseTool],
    max_iterations: int = 10,
) -> AgentRunContext:
    llm = get_llm()
    tool_list = list(tools)
    prompt = PromptTemplate.from_template(REACT_TEMPLATE).partial(
        agent_instructions=agent_instructions.strip()
    )
    agent = create_react_agent(
        llm,
        tool_list,
        prompt,
        output_parser=MarkdownTolerantReActOutputParser(),
    )
    executor = AgentExecutorWithSeedSteps(
        agent=agent,
        tools=tool_list,
        verbose=False,
        max_iterations=max_iterations,
        max_execution_time=300,
        handle_parsing_errors=True,
        return_intermediate_steps=False,
    )
    return AgentRunContext(
        executor=executor,
        agent_name=agent_name,
        tool_tracker=tool_tracker,
        llm=llm,
    )


def run_agent(
    ctx: AgentRunContext,
    user_input: str,
    *,
    forced_steps: list[tuple[AgentAction, str]] | None = None,
) -> str:
    print(f"\n{'=' * 60}")
    print(f"Starting {ctx.agent_name}")
    print(f"{'=' * 60}")
    if forced_steps:
        _print_seeded_steps(ctx.agent_name, forced_steps)
    tracer = ReActTracer(agent_name=ctx.agent_name, tool_tracker=ctx.tool_tracker)
    invoke_input: dict[str, Any] = {"input": user_input}
    if forced_steps:
        invoke_input["intermediate_steps"] = forced_steps
    try:
        result = ctx.executor.invoke(
            invoke_input,
            config={"callbacks": [tracer]},
        )
        output = result.get("output", str(result))
        return output
    finally:
        ctx.llm.close()
