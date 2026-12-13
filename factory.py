"""Wire the pieces together (used by the Streamlit app and the CLI)."""

from __future__ import annotations

from .agent import VoiceAgent
from .config import Settings
from .llm import GeminiLLM
from .rag import FAQKnowledgeBase
from .tools import OrderTools


def build_agent(settings: Settings | None = None) -> VoiceAgent:
    settings = settings or Settings()
    kb = FAQKnowledgeBase(settings.chroma_dir, settings.embedding_model)
    if kb.is_empty():
        kb.build(settings.faq_dir)
    tools = OrderTools(settings.orders_file, settings.runtime_dir / "tickets.json")
    llm = GeminiLLM(settings.gemini_api_key, settings.gemini_model, settings.temperature)
    return VoiceAgent(llm, kb, tools, top_k=settings.top_k, max_steps=settings.max_agent_steps)
