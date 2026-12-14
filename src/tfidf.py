"""TF-IDF and cosine similarity in plain NumPy.

Every step of the pipeline is its own small function, so each one can be read,
tested and shown in the notebook on its own:

    text -> tokenize -> vocabulary -> document frequency -> IDF
         -> TF matrix -> TF-IDF vectors -> cosine similarity -> ranking

Two variants are implemented (see ``VARIANTS``):

* ``"smooth_l2"``: idf = ln((1 + N) / (1 + df)) + 1, vectors scaled to length 1.
  This is the setting that scikit-learn's TfidfVectorizer uses by default
  (it is only used for comparison in the tests and the notebook).
* ``"log10"``: idf = log10(N / df), no smoothing, no normalisation.
  A word that occurs in every document gets weight 0.

Decisions that are easy to overlook (also documented in the README):

* Tokenisation: lower-case only, split on runs of letters (umlauts and ss-sharp
  count as letters). No stemming, so "Astronaut" and "Astronauten" are
  different words.
* Query words that are not in the vocabulary carry no weight. They still count
  towards the query length (TF = count / number of query tokens). Cosine
  similarity does not depend on the overall scale of a vector, so this choice
  only changes the printed vector, never the ranking.
* If a vector has length 0, its cosine similarity is defined as 0 (not NaN).
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

# A small, hand-written German stop word list (function words only).
STOPWORDS = frozenset(
    """
    aber als am an auch auf aus bei bis das dem den der des die doch dort du
    ein eine einen einem einer er es für hat ich ihr im in ist ja mein meine
    meinen mit nach nicht noch nur oder sich sie sind so über um und vom von
    war was wenn wie wir wird zu zum zur
    """.split()
)

VARIANTS = ("smooth_l2", "log10")

_LETTERS = re.compile(r"[a-zäöüß]+")


# --------------------------------------------------------------------------
# Step 1: text -> tokens
# --------------------------------------------------------------------------
def tokenize(text: str, stopwords=STOPWORDS) -> list[str]:
    """Lower-case the text, split into letter runs, drop stop words."""
    tokens = _LETTERS.findall(text.lower())
    return [t for t in tokens if t not in stopwords]


# --------------------------------------------------------------------------
# Step 2: vocabulary
# --------------------------------------------------------------------------
def build_vocabulary(token_lists: list[list[str]]) -> list[str]:
    """Sorted list of all distinct tokens in the corpus (index = column)."""
    return sorted({t for tokens in token_lists for t in tokens})


# --------------------------------------------------------------------------
# Step 3: document frequency
# --------------------------------------------------------------------------
def document_frequency(token_lists: list[list[str]], vocab: list[str]) -> np.ndarray:
    """df[j] = number of documents that contain word j at least once."""
    index = {w: j for j, w in enumerate(vocab)}
    df = np.zeros(len(vocab), dtype=np.int64)
    for tokens in token_lists:
        for w in set(tokens):
            df[index[w]] += 1
    return df


# --------------------------------------------------------------------------
# Step 4: IDF
# --------------------------------------------------------------------------
def idf_vector(df: np.ndarray, n_docs: int, variant: str = "smooth_l2") -> np.ndarray:
    """Inverse document frequency for every vocabulary word."""
    df = np.asarray(df, dtype=float)
    if variant == "smooth_l2":
        return np.log((1.0 + n_docs) / (1.0 + df)) + 1.0
    if variant == "log10":
        return np.log10(n_docs / df)
    raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")


# --------------------------------------------------------------------------
# Step 5: TF
# --------------------------------------------------------------------------
def count_matrix(token_lists: list[list[str]], vocab: list[str]) -> np.ndarray:
    """counts[i, j] = how often word j occurs in document i (words outside vocab ignored)."""
    index = {w: j for j, w in enumerate(vocab)}
    counts = np.zeros((len(token_lists), len(vocab)))
    for i, tokens in enumerate(token_lists):
        for w, c in Counter(tokens).items():
            if w in index:
                counts[i, index[w]] = c
    return counts


def tf_matrix(token_lists: list[list[str]], vocab: list[str], weighting: str = "relative") -> np.ndarray:
    """Term frequency per document.

    weighting:
      "relative": count / number of tokens in the document (default; out-of-vocab
                  tokens still count towards the length)
      "raw":      count
      "binary":   1 if the word occurs, else 0
      "log":      1 + ln(count) for count > 0, else 0
    """
    counts = count_matrix(token_lists, vocab)
    if weighting == "relative":
        lengths = np.array([max(len(t), 1) for t in token_lists], dtype=float)
        return counts / lengths[:, None]
    if weighting == "raw":
        return counts
    if weighting == "binary":
        return (counts > 0).astype(float)
    if weighting == "log":
        out = np.zeros_like(counts)
        mask = counts > 0
        out[mask] = 1.0 + np.log(counts[mask])
        return out
    raise ValueError(f"unknown weighting {weighting!r}")


# --------------------------------------------------------------------------
# Step 6: TF-IDF vectors
# --------------------------------------------------------------------------
def l2_normalize(m: np.ndarray) -> np.ndarray:
    """Scale each row to length 1 (rows of length 0 stay 0)."""
    m = np.atleast_2d(m)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return np.divide(m, norms, out=np.zeros_like(m), where=norms > 0)


def tfidf_matrix(tf: np.ndarray, idf: np.ndarray, normalize: bool = True) -> np.ndarray:
    """TF * IDF per word, optionally with every row scaled to length 1."""
    m = tf * idf[None, :]
    return l2_normalize(m) if normalize else m


# --------------------------------------------------------------------------
# Step 7: cosine similarity and ranking
# --------------------------------------------------------------------------
def cosine_similarity(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """cos(angle) between the query vector and every row of doc_matrix."""
    q = np.asarray(query_vec, dtype=float).ravel()
    dots = doc_matrix @ q
    denom = np.linalg.norm(doc_matrix, axis=1) * np.linalg.norm(q)
    return np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)


def rank(similarities: np.ndarray) -> np.ndarray:
    """Document indices from best to worst (ties keep the original order)."""
    return np.argsort(-np.asarray(similarities), kind="stable")


# --------------------------------------------------------------------------
# Convenience wrapper that chains all steps
# --------------------------------------------------------------------------
class TfidfIndex:
    """Fit on a list of documents, then score queries.

    ``variant`` fixes IDF formula and normalisation; ``weighting`` and ``use_idf``
    exist for the ablation experiments.
    """

    def __init__(self, documents: list[str], variant: str = "smooth_l2",
                 stopwords=STOPWORDS, weighting: str = "relative", use_idf: bool = True):
        self.variant = variant
        self.stopwords = stopwords
        self.weighting = weighting
        self.use_idf = use_idf
        self.n_docs = len(documents)
        self.tokens = [tokenize(d, stopwords) for d in documents]
        self.vocab = build_vocabulary(self.tokens)
        self.df = document_frequency(self.tokens, self.vocab)
        self.idf = idf_vector(self.df, self.n_docs, variant) if use_idf else np.ones(len(self.vocab))
        self.tf = tf_matrix(self.tokens, self.vocab, weighting)
        self.matrix = tfidf_matrix(self.tf, self.idf, normalize=(variant == "smooth_l2"))

    def query_tokens(self, text: str) -> list[str]:
        return tokenize(text, self.stopwords)

    def query_vector(self, text: str) -> np.ndarray:
        q_tokens = self.query_tokens(text)
        tf_q = tf_matrix([q_tokens], self.vocab, self.weighting)
        return tfidf_matrix(tf_q, self.idf, normalize=(self.variant == "smooth_l2"))[0]

    def scores(self, text: str) -> np.ndarray:
        return cosine_similarity(self.query_vector(text), self.matrix)

    def search(self, text: str) -> list[tuple[int, float]]:
        s = self.scores(text)
        return [(int(i), float(s[i])) for i in rank(s)]

    def contributions(self, text: str, doc: int) -> dict[str, float]:
        """Per-word share of the cosine similarity between query and one document."""
        q = self.query_vector(text)
        d = self.matrix[doc]
        denom = np.linalg.norm(q) * np.linalg.norm(d)
        if denom == 0:
            return {}
        parts = q * d / denom
        return {self.vocab[j]: float(parts[j]) for j in np.nonzero(parts)[0]}
