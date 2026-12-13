import json
from pathlib import Path

from src.language import detect_script_language, normalise
from src.rag import load_faq_chunks
from src.tools import OrderTools, clean_order_id

ROOT = Path(__file__).resolve().parent.parent


def make_tools(tmp_path):
    return OrderTools(ROOT / "data" / "orders.json", tmp_path / "tickets.json")


def test_clean_order_id_handles_speech_formats():
    assert clean_order_id("48 213") == "48213"
    assert clean_order_id("#48213") == "48213"
    assert clean_order_id("order 48213") == "48213"


def test_get_order_status(tmp_path):
    tools = make_tools(tmp_path)
    found = tools.get_order_status("48213")
    assert found["found"] and found["status"] == "Shipped"
    assert "customer_name" not in found  # personal data is not sent to the LLM
    assert tools.get_order_status("99999")["found"] is False


def test_cancel_only_before_shipping(tmp_path):
    tools = make_tools(tmp_path)
    assert tools.cancel_order("48377")["cancelled"] is True       # Packed
    assert tools.cancel_order("48213")["cancelled"] is False      # Shipped
    assert tools.get_order_status("48377")["status"] == "Cancelled"


def test_ticket_is_saved(tmp_path):
    tools = make_tools(tmp_path)
    result = tools.create_support_ticket("Damaged shirt", order_id="47950", language="te")
    saved = json.loads((tmp_path / "tickets.json").read_text(encoding="utf-8"))
    assert result["ticket_id"] == saved[0]["ticket_id"] == "TKT-1001"
    assert saved[0]["language"] == "te"


def test_unknown_tool_and_bad_args_are_refused(tmp_path):
    tools = make_tools(tmp_path)
    assert "error" in tools.run("delete_database", {})
    assert "error" in tools.run("get_order_status", {"wrong": 1})


def test_language_detection():
    assert detect_script_language("Where is my order?") == "en"
    assert detect_script_language("मेरा ऑर्डर कहाँ है?") == "hi"
    assert detect_script_language("నా ఆర్డర్ ఎక్కడ ఉంది?") == "te"
    assert normalise("ta") == "en" and normalise("te-IN") == "te"


def test_faq_chunking():
    chunks = load_faq_chunks(ROOT / "data" / "faqs")
    ids = [c.id for c in chunks]
    assert len(chunks) == 14
    assert len(set(ids)) == len(ids)
    assert "refund-time" in ids
