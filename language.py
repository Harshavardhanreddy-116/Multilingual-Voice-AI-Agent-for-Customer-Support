"""Language handling for English, Hindi and Telugu.

Spoken input gets its language from Whisper. Typed input is detected from the
Unicode script: Telugu letters are U+0C00–U+0C7F, Devanagari (Hindi) U+0900–U+097F.
Romanised text such as "naa order ekkada" is treated as English.
"""

from __future__ import annotations

SUPPORTED = {
    "en": "English",
    "hi": "Hindi",
    "te": "Telugu",
}


def detect_script_language(text: str) -> str:
    telugu = sum(1 for ch in text if "ఀ" <= ch <= "౿")
    hindi = sum(1 for ch in text if "ऀ" <= ch <= "ॿ")
    if telugu == 0 and hindi == 0:
        return "en"
    return "te" if telugu >= hindi else "hi"


def normalise(code: str | None) -> str:
    """Map any language code to one we support, defaulting to English."""
    code = (code or "en").lower().split("-")[0]
    return code if code in SUPPORTED else "en"


def name(code: str) -> str:
    return SUPPORTED[normalise(code)]
