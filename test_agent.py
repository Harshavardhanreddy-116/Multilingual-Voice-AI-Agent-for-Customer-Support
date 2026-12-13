"""Tests for the LangGraph agent using a fake LLM and fake knowledge base (no API key needed)."""

from pathlib import Path

from src.agent import VoiceAgent
from src.llm import LLMResponse
from src.tools import OrderTools

ROOT = Path(__file__).resolve().parent.parent


class FakeKB:
    def search(self, query, k=3):
        return [{"id": "track-order", "question": "How can I track my order?", "text": "Use the order ID.", "score": 0.9}]


class ScriptedLLM:
    """Returns pre-written responses in order and records what it was sent."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate(self, system, messages, tools):
        self.calls.append({"system": system, "messages": list(messages), "tools": tools})
        return self.responses.pop(0)


def make_agent(llm, tmp_path, max_steps=4):
    tools = OrderTools(ROOT / "data" / "orders.json", tmp_path / "tickets.json")
    return VoiceAgent(llm, FakeKB(), tools, top_k=3, max_steps=max_steps)


def test_agent_calls_tool_then_answers(tmp_path):
    llm = ScriptedLLM([
        LLMResponse(text="", tool_calls=[{"name": "get_order_status", "args": {"order_id": "48213"}}]),
        LLMResponse(text="Your order 48213 has shipped with BlueDart and arrives on 18 November."),
    ])
    reply = make_agent(llm, tmp_path).chat("Where is my order 48213?")
    assert "BlueDart" in reply.text
    assert reply.tool_calls[0]["tool"] == "get_order_status"
    assert reply.tool_calls[0]["result"]["status"] == "Shipped"
    assert reply.sources[0]["id"] == "track-order"
    # the second model call saw the tool result
    assert llm.calls[1]["messages"][-1]["role"] == "tool"


def test_language_goes_into_prompt(tmp_path):
    llm = ScriptedLLM([LLMResponse(text="మీ ఆర్డర్ షిప్ అయింది.")])
    reply = make_agent(llm, tmp_path).chat("నా ఆర్డర్ ఎక్కడ ఉంది?")
    assert reply.language == "te"
    assert "Reply in Telugu" in llm.calls[0]["system"]


def test_memory_across_turns(tmp_path):
    llm = ScriptedLLM([LLMResponse(text="Please tell me your order ID."), LLMResponse(text="Thanks.")])
    agent = make_agent(llm, tmp_path)
    agent.chat("Where is my order?", thread_id="t1")
    agent.chat("It is 48213", thread_id="t1")
    sent = [m["content"] for m in llm.calls[1]["messages"] if m["role"] == "user"]
    assert sent == ["Where is my order?", "It is 48213"]


def test_step_limit_forces_final_answer(tmp_path):
    loop = LLMResponse(text="", tool_calls=[{"name": "get_order_status", "args": {"order_id": "48213"}}])
    llm = ScriptedLLM([loop, loop, LLMResponse(text="Done.")])
    reply = make_agent(llm, tmp_path, max_steps=2).chat("Where is 48213?")
    assert reply.text == "Done."
    assert llm.calls[2]["tools"] == []  # tools withdrawn after the limit
