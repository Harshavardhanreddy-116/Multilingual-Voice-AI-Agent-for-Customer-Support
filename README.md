# Multilingual Voice AI Agent for Customer Support

A voice assistant for a (fictional) online fashion store, **ShopEase**. Customers speak or type in **Telugu, Hindi or English**. The agent understands the question, answers store-policy questions from the FAQ using **RAG**, takes real actions with **tool calling** (order lookup, cancellation, support tickets), remembers the conversation, and **replies by voice in the same language**.

```mermaid
flowchart LR
    V[Customer voice] --> W[Whisper<br/>speech to text + language]
    T[Typed text] --> L[Script-based<br/>language detection]
    W --> G
    L --> G
    subgraph G[LangGraph agent]
        R[retrieve<br/>top-3 FAQ chunks<br/>ChromaDB] --> A[agent<br/>Gemini]
        A -- tool call --> X[tools<br/>order status / cancel / ticket]
        X --> A
    end
    A -- answer --> S[gTTS<br/>text to speech]
    S --> O[Voice reply]
```

## How it works

| Part | Technology | Why |
|---|---|---|
| Speech to text | **faster-whisper** (Whisper `small`, int8) | Accurate multilingual transcription on a CPU; also detects the spoken language. If Whisper guesses an unsupported language (Telugu is sometimes taken for Kannada), the most likely of en/hi/te is chosen and the audio is transcribed again. |
| Knowledge base | **ChromaDB** + **multilingual-e5-small** embeddings | One FAQ entry = one chunk. The embedding model puts Telugu, Hindi and English in the same vector space, so a Telugu question finds the English FAQ answer without a translation step. |
| Agent | **LangGraph** state graph | `retrieve → agent → (tools → agent)* → end`. Conversation memory is kept per conversation by a LangGraph checkpointer, so "when will *it* arrive?" works. |
| LLM | **Gemini** with function calling | Answers only from the retrieved FAQ context or tool results; replies in the customer's language and script; short sentences because the answer is spoken. |
| Tools | Python functions + JSON schemas | `get_order_status`, `cancel_order` (only before shipping), `create_support_ticket` (saved to `runtime/tickets.json`). |
| Guardrails | In the graph and the tools | Unknown tools refused, bad arguments caught, tools withdrawn after 4 model steps (no endless loops), customer names never sent to the LLM, the agent never asks for OTPs or card numbers. |
| Text to speech | **gTTS** | Voices for English, Hindi and Telugu. |
| UI | **Streamlit** | Record or type, hear the reply, and open "How this answer was made" to see the FAQ passages and tool calls. |

## Run it

1. Get a free Gemini API key at https://aistudio.google.com/apikey.
2. Set up the project:

```bash
python -m venv .venv
.venv\Scripts\activate              # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env              # macOS/Linux: cp .env.example .env
```

3. Open `.env` and paste your key after `GEMINI_API_KEY=`.
4. Build the FAQ index, then start the app:

```bash
python scripts/build_index.py
streamlit run app.py
```

The first run downloads the Whisper model (~250 MB) and the embedding model (~470 MB).

Text-only chat in the terminal: `python cli.py`

### Try these

| Say or type | What happens |
|---|---|
| Where is my order 48213? | `get_order_status` → shipped with BlueDart, arriving 18 Nov |
| నా ఆర్డర్ 48377 క్యాన్సిల్ చేయండి | Telugu detected → `cancel_order` → cancelled; reply in Telugu |
| मेरा रिफंड कब आएगा? | Hindi → RAG finds `refund-time` → reply in Hindi |
| I received a damaged shirt in order 47950 | `create_support_ticket` → ticket ID returned |
| Can I cancel order 48213? | Already shipped → the tool refuses, the agent explains |

## Evaluation

**Retrieval quality** (no API key needed). 18 test questions, 6 per language, each with the FAQ entry that should be found:

```bash
python scripts/eval_retrieval.py
```

It prints Hit@1, Hit@3 and MRR per language and saves `outputs/retrieval_eval.json`. Paste your results here:

| Language | Questions | Hit@1 | Hit@3 | MRR |
|---|---|---|---|---|
| English | 6 | – | – | – |
| Hindi | 6 | – | – | – |
| Telugu | 6 | – | – | – |

**Unit tests** cover the tools, guardrails, language detection, FAQ chunking and the agent graph (tool loop, memory across turns, step limit), using a fake LLM so no API key is needed:

```bash
pytest
```

## Project structure

```
voice-ai-agent/
├── app.py                 Streamlit voice + chat UI
├── cli.py                 terminal chat
├── src/
│   ├── agent.py           LangGraph graph, system prompt, memory
│   ├── llm.py             Gemini wrapper with function calling
│   ├── rag.py             FAQ chunking, embeddings, ChromaDB search
│   ├── tools.py           order tools + JSON schemas for the LLM
│   ├── speech.py          Whisper speech-to-text, gTTS text-to-speech
│   ├── language.py        en / hi / te detection
│   ├── config.py          settings from .env
│   └── factory.py         wires everything together
├── data/faqs/             store FAQ (14 entries)
├── data/orders.json       sample orders
├── scripts/               build_index.py, eval_retrieval.py
└── tests/                 pytest tests
```

## Limitations and next steps

- Code-mixed speech ("naa order status cheppu") and romanised Telugu or Hindi are treated as English text.
- gTTS needs internet and has one voice per language. Next: Indian-language speech models such as Sarvam AI or AI4Bharat IndicTTS.
- Next: stream audio to reduce latency, add a re-ranker for retrieval, hand off to a human when the agent is unsure, and evaluate answer faithfulness with RAGAS.
