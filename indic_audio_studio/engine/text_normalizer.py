"""Profile-aware Hindi, Sanskrit, and Urdu/Shayari text normalizer for IndicF5."""

from __future__ import annotations

import json
import re
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parent.parent
DICTS_DIR = STUDIO_ROOT / "dicts"

HINDI_NUMS = [
    "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ",
    "दस", "ग्यारह", "बारह", "तेरह", "चौदह", "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस",
    "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस", "सत्ताईस", "अट्ठाईस", "उनतीस",
    "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस", "अड़तीस", "उनतालीस",
    "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चौवालीस", "पैंतालीस", "छयालीस", "सैंतालीस", "अड़तालीस", "उनचास",
    "पचास", "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
]

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_DICT_CACHE: dict[str, dict[str, str]] = {}


def load_phonetic_dict(dict_name: str | None) -> dict[str, str]:
    """Load and cache a phonetic override dictionary from dicts/<dict_name>.json."""
    if not dict_name:
        return {}
    if dict_name in _DICT_CACHE:
        return _DICT_CACHE[dict_name]

    path = DICTS_DIR / f"{dict_name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Phonetic dictionary not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Phonetic dictionary must contain a JSON object: {path}")
    replacements = payload.get("replacements")
    if not isinstance(replacements, dict):
        raise ValueError(f"Phonetic dictionary must define a 'replacements' object: {path}")
    cleaned = {str(key): str(value) for key, value in replacements.items() if key}
    _DICT_CACHE[dict_name] = cleaned
    return cleaned


def _expand_numerals(text: str) -> str:
    def _num_to_hi(match: re.Match[str]) -> str:
        number = int(match.group(0))
        return HINDI_NUMS[number] if number < len(HINDI_NUMS) else match.group(0)

    ascii_numbers = text.translate(_DEVANAGARI_DIGITS)
    return re.sub(r"(?<!\w)\d{1,2}(?!\w)", _num_to_hi, ascii_numbers)


def _apply_phonetic_overrides(text: str, overrides: dict[str, str]) -> str:
    for source in sorted(overrides, key=len, reverse=True):
        text = text.replace(source, overrides[source])
    return text


def normalize_text(
    text: str,
    profile_name: str = "vrat_katha",
    dict_name: str | None = None,
    act: str | None = None,
) -> str:
    """Normalize Hindi/Sanskrit/Urdu text for crisp IndicF5 delivery."""
    if not text:
        return ""

    cleaned = text.strip().replace("—", ", ").replace("–", " से ")
    effective_dict = dict_name
    if effective_dict is None:
        if act == "shloka" or profile_name in ("mantra_shloka", "vrat_katha"):
            effective_dict = "sanskrit_phonetics"
        elif profile_name in ("whisper_shayari", "conversation"):
            effective_dict = "urdu_shayari"

    cleaned = _apply_phonetic_overrides(cleaned, load_phonetic_dict(effective_dict))
    cleaned = _expand_numerals(cleaned)
    cleaned = re.sub(r"\s*,\s*", ", ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def chunk_scene_lines(text: str) -> list[str]:
    """Split multiline shlokas/shayari into single-line chunks."""
    return [line.strip() for line in re.split(r"[\r\n]+", text) if line.strip()]


if __name__ == "__main__":
    samples = [
        ("mantra_shloka", "shloka", "ॐ गजाननं भूतगणादि सेवितम् — 11 बार नमः॥"),
        ("whisper_shayari", "couplet", "इस ख़ामोशी में 2 पल — तेरा ख़्वाब ज़िंदा है…"),
        ("vrat_katha", "narration", "अध्याय 1 – 5: एक समय की बात है।"),
    ]
    for profile, act_name, sample in samples:
        print(f"[{profile}/{act_name}] {sample}")
        print(f"  -> {normalize_text(sample, profile_name=profile, act=act_name)}")
