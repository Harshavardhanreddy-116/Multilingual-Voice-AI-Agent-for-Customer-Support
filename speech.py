"""Speech in and out.

Speech-to-text: faster-whisper (an optimised Whisper). It also detects the
spoken language. If Whisper guesses a language we don't support (Telugu is
sometimes confused with Kannada or Tamil), we pick the most likely of
English / Hindi / Telugu and transcribe again in that language.

Text-to-speech: gTTS (Google Translate voices, needs internet), which has
voices for English, Hindi and Telugu.
"""

from __future__ import annotations

import io

from .language import SUPPORTED, normalise


class SpeechToText:
    def __init__(self, model_size: str = "small"):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(model_size, device="auto", compute_type="int8")

    def transcribe(self, audio_path: str, language: str | None = None) -> tuple[str, str]:
        """Return (text, language_code)."""
        options = dict(beam_size=5, vad_filter=True)
        if language:
            lang = normalise(language)
            segments, _ = self.model.transcribe(audio_path, language=lang, **options)
        else:
            segments, info = self.model.transcribe(audio_path, **options)
            lang = info.language
            if lang not in SUPPORTED:
                probs = dict(info.all_language_probs or [])
                lang = max(SUPPORTED, key=lambda code: probs.get(code, 0.0))
                segments, _ = self.model.transcribe(audio_path, language=lang, **options)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return text, lang


def text_to_speech(text: str, language: str) -> bytes:
    """Return MP3 audio of `text` spoken in `language`."""
    from gtts import gTTS

    buffer = io.BytesIO()
    gTTS(text=text, lang=normalise(language)).write_to_fp(buffer)
    return buffer.getvalue()
