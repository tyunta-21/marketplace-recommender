"""Uzbek text normalization: apostrophes (o'/g'), case, Cyrillic -> Latin transliteration."""
from __future__ import annotations

import re
import unicodedata

# All apostrophe-like characters people use in o', g' and the tutuq belgisi.
_APOSTROPHES = "‘’ʻʼʹ`´′՚＇"
_APOS_RE = re.compile(f"[{_APOSTROPHES}']")

# Uzbek Cyrillic -> Latin (official 1995 alphabet). Multi-letter results.
_CYR2LAT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "j",
    "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o",
    "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "x", "ц": "ts",
    "ч": "ch", "ш": "sh", "щ": "sh", "ъ": "'", "ы": "i", "ь": "", "э": "e", "ю": "yu",
    "я": "ya", "ў": "o'", "қ": "q", "ғ": "g'", "ҳ": "h",
}
_CYR_RE = re.compile("[" + "".join(_CYR2LAT) + "]")
# "е" at the start of a word or after a vowel is "ye" (ер -> yer).
_YE_RE = re.compile(r"(?:^|(?<=[\s\-аеёиоуэюяўъь]))е")

_NON_WORD_RE = re.compile(r"[^0-9a-z' ]+")
_SPACES_RE = re.compile(r"\s+")
# o ' / g ' written with a space or doubled apostrophe
_OG_FIX_RE = re.compile(r"\b([og])\s*'+")


def translit_cyr(text: str) -> str:
    text = _YE_RE.sub("ye", text)
    return _CYR_RE.sub(lambda m: _CYR2LAT[m.group(0)], text)


def normalize(text: str | None) -> str:
    """Lowercase, unify apostrophes, transliterate Cyrillic, drop punctuation."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = translit_cyr(text)
    text = _APOS_RE.sub("'", text)
    text = _OG_FIX_RE.sub(r"\1'", text)
    text = _NON_WORD_RE.sub(" ", text)
    # apostrophes not inside a word (quotes) become spaces; o'/g'/ma'lumot are kept
    text = re.sub(r"(?<![a-z])'|'(?![a-z])", " ", text)
    return _SPACES_RE.sub(" ", text).strip()


def tokens(text: str | None) -> list[str]:
    return normalize(text).split()
