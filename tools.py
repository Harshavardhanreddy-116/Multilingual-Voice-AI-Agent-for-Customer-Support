"""Tools the agent can call: order lookup, cancellation and support tickets.

Each tool is a plain Python function plus a JSON-schema declaration that is
sent to the LLM so it knows when and how to call it.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

CANCELLABLE = {"Placed", "Packed"}


def clean_order_id(raw: str) -> str:
    """Speech-to-text may produce '48 213', '#48213' or 'order 48213'; keep the digits."""
    return re.sub(r"\D", "", str(raw))


class OrderTools:
    def __init__(self, orders_file: Path, tickets_file: Path):
        data = json.loads(Path(orders_file).read_text(encoding="utf-8"))
        self.orders = {o["order_id"]: o for o in data["orders"]}
        self.tickets_file = Path(tickets_file)

    # ---- tools -----------------------------------------------------------------

    def get_order_status(self, order_id: str) -> dict:
        order = self.orders.get(clean_order_id(order_id))
        if order is None:
            return {"found": False, "message": f"No order with ID {order_id}. Ask the customer to check the 5-digit order ID."}
        return {"found": True, **{k: v for k, v in order.items() if k != "customer_name"}}

    def cancel_order(self, order_id: str) -> dict:
        oid = clean_order_id(order_id)
        order = self.orders.get(oid)
        if order is None:
            return {"cancelled": False, "message": f"No order with ID {order_id}."}
        if order["status"] not in CANCELLABLE:
            return {"cancelled": False, "status": order["status"],
                    "message": "Only orders that are not yet shipped (Placed or Packed) can be cancelled."}
        order["status"] = "Cancelled"
        refund = "No payment to refund (Cash on Delivery)." if order["payment"] == "Cash on Delivery" \
            else "Full refund to the original payment method in 3 to 7 working days."
        return {"cancelled": True, "order_id": oid, "refund": refund}

    def create_support_ticket(self, issue: str, order_id: str = "", language: str = "en") -> dict:
        tickets = self._read_tickets()
        ticket_id = f"TKT-{1000 + len(tickets) + 1}"
        ticket = {
            "ticket_id": ticket_id,
            "order_id": clean_order_id(order_id) or None,
            "issue": issue,
            "language": language,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "status": "Open",
        }
        tickets.append(ticket)
        self.tickets_file.parent.mkdir(parents=True, exist_ok=True)
        self.tickets_file.write_text(json.dumps(tickets, indent=2, ensure_ascii=False), encoding="utf-8")
        return {"created": True, "ticket_id": ticket_id, "response_time": "within 24 hours"}

    # ---- plumbing --------------------------------------------------------------

    def _read_tickets(self) -> list:
        if self.tickets_file.exists():
            return json.loads(self.tickets_file.read_text(encoding="utf-8"))
        return []

    def run(self, name: str, args: dict) -> dict:
        """Dispatch a tool call coming from the LLM. Unknown tools are refused (guardrail)."""
        functions = {
            "get_order_status": self.get_order_status,
            "cancel_order": self.cancel_order,
            "create_support_ticket": self.create_support_ticket,
        }
        if name not in functions:
            return {"error": f"Unknown tool {name}"}
        try:
            return functions[name](**args)
        except TypeError as exc:  # wrong or missing arguments from the model
            return {"error": f"Bad arguments for {name}: {exc}"}


TOOL_DECLARATIONS = [
    {
        "name": "get_order_status",
        "description": "Look up an order's status, items, courier, tracking number and expected delivery date.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "The 5-digit order ID, e.g. 48213"}},
            "required": ["order_id"],
        },
    },
    {
        "name": "cancel_order",
        "description": "Cancel an order that has not been shipped yet. Only call this after the customer clearly asks to cancel.",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "The 5-digit order ID"}},
            "required": ["order_id"],
        },
    },
    {
        "name": "create_support_ticket",
        "description": "Create a ticket for a human support agent: damaged or wrong items, refunds not received, "
                       "address changes, or any problem the FAQ cannot solve.",
        "parameters": {
            "type": "object",
            "properties": {
                "issue": {"type": "string", "description": "Short summary of the problem in English"},
                "order_id": {"type": "string", "description": "The order ID, if the customer gave one"},
                "language": {"type": "string", "description": "Customer language code: en, hi or te"},
            },
            "required": ["issue"],
        },
    },
]
