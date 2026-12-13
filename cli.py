"""Chat with the agent in the terminal (text only, no microphone needed).

Run:  python cli.py
"""

from __future__ import annotations

from src.factory import build_agent


def main() -> None:
    agent = build_agent()
    print("ShopEase assistant. Type in English, Hindi or Telugu. Type 'quit' to exit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue
        reply = agent.chat(question, thread_id="cli")
        for call in reply.tool_calls:
            print(f"  [tool] {call['tool']}({call['args']}) -> {call['result']}")
        print(f"  [faq] {', '.join(s['id'] for s in reply.sources)}")
        print(f"Asha ({reply.language}): {reply.text}\n")


if __name__ == "__main__":
    main()
