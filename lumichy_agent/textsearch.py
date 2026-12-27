"""Tokenizer for the offline keyword search in long-term memory and RAG."""

from __future__ import annotations

import re
import unicodedata

# Hiragana, katakana (with the long vowel mark), kanji (with 々), hangul.
CJK_CHARS = "ぁ-ゖァ-ヺー㐀-䶿一-鿿々가-힣"

_RUN = re.compile(rf"[a-z0-9]+|[{CJK_CHARS}]+")
_KANJI = re.compile(r"[㐀-䶿一-鿿]")

_STOP = set("the a an and or of to in on for is are be with as at by from".split())
# Hiragana pairs that are grammar rather than content.
_STOP |= set(
    "です ます ました した して する ある いる こと もの から まで ない よう たい って "
    "ださ くだ さい てい なる れる られ には では とは のは のが まし せん ませ でし えて きま ので".split()
)


def tokenize(text: str) -> list[str]:
    """Words for space-delimited text; character pairs plus single kanji for CJK.

    Japanese and Chinese have no spaces, so overlapping pairs stand in for words.
    """
    tokens: list[str] = []
    for run in _RUN.findall(unicodedata.normalize("NFKC", text).lower()):
        if run.isascii():
            tokens.append(run)
            continue
        pairs = [run[i:i + 2] for i in range(len(run) - 1)] or [run]
        tokens += pairs
        if len(run) > 1:
            tokens += _KANJI.findall(run)
    return [t for t in tokens if t not in _STOP]
