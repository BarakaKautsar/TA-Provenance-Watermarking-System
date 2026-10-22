from pathlib import Path

import numpy as np
import pandas as pd

KEYWORD_SLOTS = 3
BITS_PER_KEYWORD = 14
KEYWORDS_BITS = KEYWORD_SLOTS * BITS_PER_KEYWORD

SENTINEL = 0
_MAX_INDEX = (1 << BITS_PER_KEYWORD) - 1
_MAX_WORDS = _MAX_INDEX

# Codebook: the artist-filtered frequency table, rank-ordered (rank 0 = most frequent). Lives with the other data artifacts at data/.
_CODEBOOK_PATH = Path(__file__).resolve().parents[3] / "data" / "diffusiondb_wordfreq_filtered.parquet"
_MODEL_NAME = "all-MiniLM-L6-v2"
_EMB_PATH = _CODEBOOK_PATH.with_name("codebook_emb_minilm.npz")


def build_word_embeddings(path: Path = _EMB_PATH) -> None:
    from keybert import KeyBERT
    model = KeyBERT(model=_MODEL_NAME)
    emb = np.asarray(model.model.embed(_WORDS), dtype=np.float32)
    np.savez(path, emb=emb, words=np.array(_WORDS), model=np.array(_MODEL_NAME))
    print(f"saved {emb.shape} to {path}")


def _load_word_embeddings():
    if not _EMB_PATH.exists():
        return None
    z = np.load(_EMB_PATH, allow_pickle=False)
    if str(z["model"]) != _MODEL_NAME or z["words"].tolist() != _WORDS:
        raise RuntimeError(
            f"{_EMB_PATH.name} does not match the current codebook/model; "
            f"rebuild it with keywords.build_word_embeddings()")
    return z["emb"]


def _get_extractor():
    global _kw_model, _vectorizer, _word_emb
    if _kw_model is None:
        from keybert import KeyBERT
        from sklearn.feature_extraction.text import CountVectorizer
        _kw_model = KeyBERT(model=_MODEL_NAME)
        _vectorizer = CountVectorizer(vocabulary=_WORDS, stop_words="english")
        assert list(_vectorizer.get_feature_names_out()) == _WORDS
        _word_emb = _load_word_embeddings()
        if _word_emb is None:
            import warnings
            warnings.warn("no cached codebook embeddings; computing them now "
                          "(run keywords.build_word_embeddings() to cache)")
            _word_emb = _kw_model.model.embed(_WORDS)
    return _kw_model, _vectorizer, _word_emb


def warmup() -> None:
    _get_extractor()

def _load_codebook(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"codebook not found: {path}")
    df = pd.read_parquet(path, columns=["word"])
    words = df["word"].tolist()[:_MAX_WORDS]
    word_to_index = {w: r + 1 for r, w in enumerate(words)}
    index_to_word = {r + 1: w for r, w in enumerate(words)}
    return words, word_to_index, index_to_word


_WORDS, _WORD_TO_INDEX, _INDEX_TO_WORD = _load_codebook(_CODEBOOK_PATH)
_kw_model = None
_vectorizer = None
_word_emb = None


def extract_keywords(prompt: str) -> list[str]:
    model, vectorizer, word_emb = _get_extractor()
    try:
        pairs = model.extract_keywords(
            prompt,
            vectorizer=vectorizer,
            doc_embeddings=model.model.embed([prompt]),
            word_embeddings=word_emb,
            top_n=KEYWORD_SLOTS,
            use_mmr=True,
            diversity=0.5,
        )
    except ValueError:# no codebook words in the prompt
        return []
    return [w for w, _score in pairs]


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

def extract_and_encode(prompt: str) -> int:
    return encode_keywords(extract_keywords(prompt))