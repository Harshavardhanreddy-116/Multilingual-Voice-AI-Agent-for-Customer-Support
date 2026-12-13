"""Streamlit app: talk to the ShopEase support agent by voice or text.

Run:  streamlit run app.py
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import uuid

import streamlit as st

from src.config import Settings
from src.factory import build_agent
from src.language import SUPPORTED
from src.speech import SpeechToText, text_to_speech

st.set_page_config(page_title="ShopEase Voice Assistant", page_icon="🎙️", layout="centered")
settings = Settings()


@st.cache_resource(show_spinner="Loading the knowledge base and agent…")
def get_agent():
    return build_agent(settings)


@st.cache_resource(show_spinner="Loading the Whisper speech model…")
def get_stt():
    return SpeechToText(settings.whisper_size)


if not settings.gemini_api_key:
    st.error("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key from "
             "https://aistudio.google.com/apikey, then restart the app.")
    st.stop()

state = st.session_state
state.setdefault("thread_id", uuid.uuid4().hex)
state.setdefault("turns", [])
state.setdefault("last_audio", None)

# ---- sidebar ---------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    lang_choice = st.selectbox("Spoken language", ["Auto-detect", *SUPPORTED.values()])
    forced_lang = None if lang_choice == "Auto-detect" else {v: k for k, v in SUPPORTED.items()}[lang_choice]
    speak = st.toggle("Speak replies aloud", value=True)
    if st.button("Start a new conversation"):
        state.thread_id, state.turns, state.last_audio = uuid.uuid4().hex, [], None
        st.rerun()
    st.divider()
    st.subheader("Try asking")
    st.markdown(
        "- Where is my order 48213?\n"
        "- నా ఆర్డర్ 48377 క్యాన్సిల్ చేయండి\n"
        "- मेरा रिफंड कब आएगा?\n"
        "- I received a damaged shirt in order 47950\n"
        "- Is cash on delivery available?"
    )
    st.caption("Demo order IDs: 48213 (shipped), 48377 (packed), 48402 (placed), 47950 (delivered), 47811 (return requested)")

# ---- conversation ----------------------------------------------------------------
st.title("ShopEase Voice Assistant")
st.caption("Speak or type in English, हिन्दी or తెలుగు. Answers come from the store FAQ (RAG) and live order tools.")

for i, turn in enumerate(state.turns):
    with st.chat_message("user"):
        st.write(turn["question"])
        st.caption(f"{SUPPORTED[turn['language']]} · {'voice' if turn['voice'] else 'typed'}")
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        if turn.get("audio"):
            st.audio(turn["audio"], format="audio/mp3", autoplay=i == len(state.turns) - 1)
        with st.expander("How this answer was made"):
            if turn["tool_calls"]:
                st.markdown("**Tools called**")
                for call in turn["tool_calls"]:
                    st.json(call, expanded=False)
            st.markdown("**FAQ passages retrieved**")
            for src in turn["sources"]:
                st.markdown(f"- `{src['id']}` · similarity {src['score']}: {src['question']}")


def answer(question: str, language: str | None, voice: bool) -> None:
    with st.spinner("Thinking…"):
        reply = get_agent().chat(question, thread_id=state.thread_id, language=language)
    audio = None
    if speak:
        try:
            audio = text_to_speech(reply.text, reply.language)
        except Exception as exc:  # gTTS needs internet
            st.warning(f"Could not create speech audio: {exc}")
    state.turns.append({
        "question": question, "language": reply.language, "voice": voice, "answer": reply.text,
        "audio": audio, "sources": reply.sources, "tool_calls": reply.tool_calls,
    })


recording = st.audio_input("Record your question")
typed = st.chat_input("…or type your question")

if recording is not None:
    data = recording.getvalue()
    digest = hashlib.md5(data).hexdigest()
    if digest != state.last_audio:  # Streamlit reruns the script; only handle new recordings
        state.last_audio = digest
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(data)
            path = f.name
        try:
            with st.spinner("Transcribing…"):
                text, lang = get_stt().transcribe(path, language=forced_lang)
        finally:
            os.remove(path)
        if text:
            answer(text, lang, voice=True)
            st.rerun()
        else:
            st.warning("I couldn't hear anything. Please try again.")

if typed:
    answer(typed, forced_lang, voice=False)
    st.rerun()
