"""The support agent, built as a LangGraph state graph.

    START -> retrieve -> agent --(tool calls?)--> tools -> agent -> ... -> END
                           +--(plain answer)--> END

retrieve  embeds the customer's question and fetches the top-k FAQ chunks (RAG)
agent     asks Gemini for an answer, giving it the FAQ context and the tools
tools     runs the requested tools (order lookup, cancel, ticket) and loops back

Conversation memory: a LangGraph checkpointer saves the state per thread_id,
so a follow-up such as "when will it arrive?" still knows which order "it" is.
Guardrail: after max_steps model calls the tools are withdrawn, which forces a
final answer and prevents endless tool loops.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

try:
    from langgraph.checkpoint.memory import InMemorySaver
except ImportError:  # older LangGraph versions
    from langgraph.checkpoint.memory import MemorySaver as InMemorySaver

from .language import detect_script_language, name, normalise
from .tools import TOOL_DECLARATIONS

SYSTEM_PROMPT = """You are Asha, the voice support assistant for ShopEase, an online fashion store in India.

Rules:
- Reply in {language}, written in its own script (Telugu script for Telugu, Devanagari for Hindi).
- Your reply is read aloud: use 2 to 4 short sentences. No lists, no markdown, no emojis.
- Answer policy questions only from the FAQ context below. If the answer is not there, say you are not sure and offer to create a support ticket.
- For anything about a specific order, call get_order_status. Never guess order details. If the customer has not given an order ID, ask for it.
- Call cancel_order only when the customer clearly asks to cancel, then confirm the result.
- Create a support ticket for damaged or wrong items, missing refunds, address changes, or problems you cannot solve, and tell the customer the ticket ID.
- Never ask for OTPs, passwords or card numbers.

FAQ context:
{context}"""

FALLBACK = "Sorry, I could not find an answer. Shall I create a support ticket for you?"
MEMORY_TURNS = 6  # how many past customer turns the model sees


class AgentState(TypedDict, total=False):
    messages: Annotated[list[dict], operator.add]  # new messages are appended
    language: str
    context: list[dict]
    steps: int
    tool_log: list[dict]


@dataclass
class AgentReply:
    text: str
    language: str
    sources: list[dict] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)


def format_context(chunks: list[dict]) -> str:
    if not chunks:
        return "(no matching FAQ entries)"
    return "\n\n".join(f"[{c['id']}] {c['text']}" for c in chunks)


def recent_history(messages: list[dict], turns: int) -> list[dict]:
    """Keep the last `turns` customer turns, always starting at a user message."""
    user_idx = [i for i, m in enumerate(messages) if m["role"] == "user"]
    start = user_idx[-turns] if len(user_idx) >= turns else 0
    return messages[start:]


class VoiceAgent:
    def __init__(self, llm, knowledge_base, tools, top_k: int = 3, max_steps: int = 4):
        self.llm = llm
        self.kb = knowledge_base
        self.tools = tools
        self.top_k = top_k
        self.max_steps = max_steps

        graph = StateGraph(AgentState)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("agent", self._call_model)
        graph.add_node("tools", self._run_tools)
        graph.add_edge(START, "retrieve")
        graph.add_edge("retrieve", "agent")
        graph.add_conditional_edges("agent", self._route, {"tools": "tools", "end": END})
        graph.add_edge("tools", "agent")
        self.graph = graph.compile(checkpointer=InMemorySaver())

    # ---- graph nodes -------------------------------------------------------------

    def _retrieve(self, state: AgentState) -> dict:
        question = next(m["content"] for m in reversed(state["messages"]) if m["role"] == "user")
        return {"context": self.kb.search(question, self.top_k), "steps": 0, "tool_log": []}

    def _call_model(self, state: AgentState) -> dict:
        system = SYSTEM_PROMPT.format(language=name(state["language"]), context=format_context(state["context"]))
        tools = TOOL_DECLARATIONS if state["steps"] < self.max_steps else []
        response = self.llm.generate(system, recent_history(state["messages"], MEMORY_TURNS), tools)
        message = {"role": "assistant", "content": response.text, "tool_calls": response.tool_calls}
        return {"messages": [message], "steps": state["steps"] + 1}

    def _run_tools(self, state: AgentState) -> dict:
        calls = state["messages"][-1]["tool_calls"]
        results, log = [], list(state.get("tool_log", []))
        for call in calls:
            args = dict(call["args"])
            if call["name"] == "create_support_ticket":
                args.setdefault("language", state["language"])
            result = self.tools.run(call["name"], args)
            results.append({"role": "tool", "name": call["name"], "result": result})
            log.append({"tool": call["name"], "args": args, "result": result})
        return {"messages": results, "tool_log": log}

    @staticmethod
    def _route(state: AgentState) -> str:
        return "tools" if state["messages"][-1].get("tool_calls") else "end"

    # ---- public API --------------------------------------------------------------

    def chat(self, text: str, thread_id: str = "default", language: str | None = None) -> AgentReply:
        lang = normalise(language) if language else detect_script_language(text)
        state = self.graph.invoke(
            {"messages": [{"role": "user", "content": text}], "language": lang},
            config={"configurable": {"thread_id": thread_id}},
        )
        answer = state["messages"][-1].get("content") or FALLBACK
        return AgentReply(text=answer, language=lang, sources=state.get("context", []),
                          tool_calls=state.get("tool_log", []))
