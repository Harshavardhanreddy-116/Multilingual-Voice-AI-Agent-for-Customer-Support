"""Measure how well retrieval finds the right FAQ for questions in 3 languages.

Hit@1 = the correct FAQ is the top result. Hit@3 = it is in the top 3 (what the
LLM actually sees). MRR = mean reciprocal rank (1 / position of the right FAQ).
No API key needed: this only tests embeddings + ChromaDB.

Run:  python scripts/eval_retrieval.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Settings  # noqa: E402
from src.rag import FAQKnowledgeBase  # noqa: E402

EVAL_SET = [
    # English
    ("en", "When will my refund come?", "refund-time"),
    ("en", "Do you have cash on delivery?", "cash-on-delivery"),
    ("en", "I got a torn shirt, what should I do?", "damaged-item"),
    ("en", "How many days does delivery to Hyderabad take?", "delivery-time"),
    ("en", "Can I swap my dress for a bigger size?", "exchange-size"),
    ("en", "Is shipping free?", "delivery-charges"),
    # Hindi
    ("hi", "मेरा रिफंड कब आएगा?", "refund-time"),
    ("hi", "क्या कैश ऑन डिलीवरी उपलब्ध है?", "cash-on-delivery"),
    ("hi", "मुझे फटा हुआ कपड़ा मिला है, मैं क्या करूँ?", "damaged-item"),
    ("hi", "डिलीवरी में कितने दिन लगते हैं?", "delivery-time"),
    ("hi", "क्या मैं अपना ऑर्डर कैंसिल कर सकता हूँ?", "cancel-order"),
    ("hi", "क्या डिलीवरी फ्री है?", "delivery-charges"),
    # Telugu
    ("te", "నా రీఫండ్ ఎప్పుడు వస్తుంది?", "refund-time"),
    ("te", "క్యాష్ ఆన్ డెలివరీ ఉందా?", "cash-on-delivery"),
    ("te", "డెలివరీకి ఎన్ని రోజులు పడుతుంది?", "delivery-time"),
    ("te", "నా ఆర్డర్ క్యాన్సిల్ చేయవచ్చా?", "cancel-order"),
    ("te", "నాకు వేరే సైజు కావాలి, మార్చుకోవచ్చా?", "exchange-size"),
    ("te", "ఉచిత డెలివరీ ఉందా?", "delivery-charges"),
]


def main() -> None:
    settings = Settings()
    kb = FAQKnowledgeBase(settings.chroma_dir, settings.embedding_model)
    if kb.is_empty():
        kb.build(settings.faq_dir)

    rows = []
    for lang, question, expected in EVAL_SET:
        ids = [hit["id"] for hit in kb.search(question, k=3)]
        rank = ids.index(expected) + 1 if expected in ids else None
        rows.append({"lang": lang, "question": question, "expected": expected, "retrieved": ids, "rank": rank})
        mark = "OK " if rank == 1 else ("top3" if rank else "MISS")
        print(f"[{mark}] {lang}  {question}  ->  {ids}")

    def summary(subset):
        n = len(subset)
        return {
            "n": n,
            "hit@1": round(sum(r["rank"] == 1 for r in subset) / n, 3),
            "hit@3": round(sum(r["rank"] is not None for r in subset) / n, 3),
            "mrr": round(sum(1 / r["rank"] for r in subset if r["rank"]) / n, 3),
        }

    report = {"overall": summary(rows)}
    for lang in ("en", "hi", "te"):
        report[lang] = summary([r for r in rows if r["lang"] == lang])

    print("\n| Language | Questions | Hit@1 | Hit@3 | MRR |")
    print("|---|---|---|---|---|")
    for key, label in [("en", "English"), ("hi", "Hindi"), ("te", "Telugu"), ("overall", "Overall")]:
        s = report[key]
        print(f"| {label} | {s['n']} | {s['hit@1']:.2f} | {s['hit@3']:.2f} | {s['mrr']:.2f} |")

    out = Path(__file__).resolve().parent.parent / "outputs"
    out.mkdir(exist_ok=True)
    (out / "retrieval_eval.json").write_text(
        json.dumps({"summary": report, "results": rows}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nSaved {out / 'retrieval_eval.json'}")


if __name__ == "__main__":
    main()
