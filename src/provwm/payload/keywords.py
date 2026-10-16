from pathlib import Path

import numpy as np
import pandas as pd

KEYWORD_SLOTS = 3
BITS_PER_KEYWORD = 14
KEYWORDS_BITS = KEYWORD_SLOTS * BITS_PER_KEYWORD  # 42

SENTINEL = 0
_MAX_INDEX = (1 << BITS_PER_KEYWORD) - 1          # 16383
_MAX_WORDS = _MAX_INDEX                            # indices 1.._MAX_INDEX -> 16383 usable words

# Codebook: the artist-filtered frequency table, rank-ordered (rank 0 = most
# frequent). Lives with the other data artifacts at data/.
_CODEBOOK_PATH = Path(__file__).resolve().parents[3] / "data" / "diffusiondb_wordfreq_filtered.parquet"

def _load_codebook(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"codebook not found: {path}")
    df = pd.read_parquet(path, columns=["word"])
    words = df["word"].tolist()[:_MAX_WORDS]        # top 16,383 by rank
    word_to_index = {w: r + 1 for r, w in enumerate(words)}
    index_to_word = {r + 1: w for r, w in enumerate(words)}
    return word_to_index, index_to_word


_WORD_TO_INDEX, _INDEX_TO_WORD = _load_codebook(_CODEBOOK_PATH)
_kw_model = None


def _get_model():
    global _kw_model
    if _kw_model is None:
        from keybert import KeyBERT
        _kw_model = KeyBERT(model="all-MiniLM-L6-v2")
    return _kw_model

def word_to_index(word: str) -> int:
    return _WORD_TO_INDEX.get(word, SENTINEL)


def encode_keywords(words: list[str]) -> int:
    indices = [word_to_index(w) for w in words[:KEYWORD_SLOTS]]
    indices += [SENTINEL] * (KEYWORD_SLOTS - len(indices))

    code = 0
    for idx in indices:
        code = (code << BITS_PER_KEYWORD) | idx
    return code


def decode_keywords(code: int) -> list[str | None]:
    if not 0 <= code < (1 << KEYWORDS_BITS):
        raise ValueError(f"code {code} out of range for {KEYWORDS_BITS}-bit keyword field")
    out: list[str | None] = []
    for slot in range(KEYWORD_SLOTS):
        shift = BITS_PER_KEYWORD * (KEYWORD_SLOTS - 1 - slot)
        idx = (code >> shift) & _MAX_INDEX
        out.append(_INDEX_TO_WORD.get(idx)) 
    return out

def extract_keywords(prompt: str) -> list[str]:
    model = _get_model()
    pairs = model.extract_keywords(
        prompt,
        keyphrase_ngram_range=(1, 1),
        stop_words="english",
        top_n=KEYWORD_SLOTS,
        use_mmr=True,
        diversity=0.5,
    )
    return [w for w, _score in pairs]

def extract_and_encode(prompt: str) -> int:
    return encode_keywords(extract_keywords(prompt))