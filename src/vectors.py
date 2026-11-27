"""Item vectors: (a) text TF-IDF, (b) structural one-hot, and their weighted combination.

All blocks are L2-normalized row-wise, so a dot product is a cosine similarity, and
the combined matrix gives  cos = w_text * cos_text + w_struct * cos_struct.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize as l2norm

from .text import normalize


class BM25Vectorizer:
    """Okapi BM25 document weights with the sklearn fit_transform/transform API."""

    def __init__(self, k1: float = 1.2, b: float = 0.75, **count_kwargs):
        self.k1, self.b = k1, b
        self.cv = CountVectorizer(**count_kwargs)

    def _weight(self, tf: sp.csr_matrix) -> sp.csr_matrix:
        tf = tf.tocsr().astype(np.float64)
        dl = np.asarray(tf.sum(1)).ravel()
        denom_row = self.k1 * (1 - self.b + self.b * dl / self.avgdl)
        rows = np.repeat(np.arange(tf.shape[0]), np.diff(tf.indptr))
        tf.data = tf.data * (self.k1 + 1) / (tf.data + denom_row[rows])
        return (tf @ sp.diags(self.idf)).tocsr()

    def fit_transform(self, docs):
        tf = self.cv.fit_transform(docs)
        n = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        self.avgdl = max(float(tf.sum()) / max(n, 1), 1e-9)
        return self._weight(tf)

    def transform(self, docs):
        return self._weight(self.cv.transform(docs))


def sentence_embeddings(docs: list[str], model_name: str, cache_dir: str = "data/cache") -> np.ndarray:
    """Optional bonus block: local open multilingual model (no external API). Cached on disk."""
    import hashlib
    from pathlib import Path

    key = hashlib.md5(("\n".join(docs) + model_name).encode()).hexdigest()[:12]
    path = Path(cache_dir) / f"emb_{key}.npy"
    if path.exists():
        return np.load(path)
    from sentence_transformers import SentenceTransformer  # pip install sentence-transformers

    emb = SentenceTransformer(model_name).encode(docs, batch_size=64, show_progress_bar=True,
                                                 normalize_embeddings=True).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)
    return emb


@dataclass
class ItemSpace:
    ids: np.ndarray                  # product_id per row
    index: dict                      # product_id -> row
    text: sp.csr_matrix              # text block (unit rows)
    struct: sp.csr_matrix            # structural block (unit rows)
    combined: sp.csr_matrix          # sqrt(w)*blocks, unit rows
    word_vec: TfidfVectorizer
    char_vec: TfidfVectorizer
    w_word: float
    w_char: float
    w_text: float

    def transform_text(self, texts: list[str]) -> sp.csr_matrix:
        """Map free text (e.g. search queries) into the text block space (unit rows)."""
        norm = [normalize(t) for t in texts]
        a = l2norm(self.word_vec.transform(norm)) * np.sqrt(self.w_word)
        b = l2norm(self.char_vec.transform(norm)) * np.sqrt(self.w_char)
        return l2norm(sp.hstack([a, b]).tocsr())

    def similarity(self) -> np.ndarray:
        """Dense item x item cosine (float32). 6 300^2 floats ~ 160 MB."""
        return (self.combined @ self.combined.T).toarray().astype(np.float32)


TEXT_FIELDS = ("category", "brand", "color", "gender", "material")


def item_documents(products: pd.DataFrame, title_repeat: int = 2) -> list[str]:
    """Title (repeated) + categorical fields as one normalized text per item."""
    docs = []
    for r in products.itertuples(index=False):
        parts = [r.title or ""] * title_repeat + [getattr(r, f) or "" for f in TEXT_FIELDS]
        docs.append(normalize(" ".join(map(str, parts))))
    return docs


def _onehot(values: list, prefix: str) -> tuple[sp.csr_matrix, list]:
    """values: list of lists of tokens (one list per item)."""
    vocab: dict[str, int] = {}
    rows, cols = [], []
    for i, toks in enumerate(values):
        for t in toks:
            if t is None or t == "":
                continue
            j = vocab.setdefault(f"{prefix}={t}", len(vocab))
            rows.append(i); cols.append(j)
    m = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(values), max(1, len(vocab))))
    m.data[:] = 1.0
    return m, list(vocab)


def price_band(products: pd.DataFrame, n_buckets: int) -> np.ndarray:
    """Price quantile bucket inside each category (0..n-1, -1 if unknown)."""
    pct = products.groupby("category")["price"].rank(pct=True)
    return np.where(pct.isna(), -1, np.minimum(np.floor(pct.fillna(0) * n_buckets), n_buckets - 1)).astype(int)


def struct_matrix(products: pd.DataFrame, cfg: dict) -> sp.csr_matrix:
    w = cfg["struct"]["weights"]
    p = products
    band = price_band(p, cfg["struct"]["price_buckets"])
    blocks = [(_onehot([[normalize(v)] for v in p[f]], f)[0], w[f]) for f in TEXT_FIELDS if w.get(f, 0) > 0]
    if w.get("price", 0) > 0:
        blocks.append((_onehot([[f"{c}_{b}"] for c, b in zip(p.category, band)], "price")[0], w["price"]))
    # each block scaled by sqrt(weight) so the dot product sums weighted matches
    m = sp.hstack([b * np.sqrt(wt) for b, wt in blocks]).tocsr()
    return l2norm(m)


def build_item_space(products: pd.DataFrame, cfg: dict) -> ItemSpace:
    tc = cfg["text"]
    docs = item_documents(products, tc["title_repeat"])
    n = len(docs)
    wcfg, ccfg = dict(tc["word"]), dict(tc["char"])
    common = dict(analyzer="word", token_pattern=r"(?u)\b[\w']+\b", min_df=min(wcfg["min_df"], n),
                  max_df=wcfg["max_df"] if n > 20 else 1.0, ngram_range=tuple(wcfg["ngram_range"]),
                  max_features=wcfg.get("max_features"))
    if tc.get("word_weighting", "tfidf") == "bm25":
        wv = BM25Vectorizer(k1=tc.get("bm25_k1", 1.2), b=tc.get("bm25_b", 0.75), **common)
    else:
        wv = TfidfVectorizer(sublinear_tf=wcfg["sublinear_tf"], **common)
    cv = TfidfVectorizer(analyzer="char_wb", min_df=min(ccfg["min_df"], n),
                         ngram_range=tuple(ccfg["ngram_range"]), sublinear_tf=ccfg["sublinear_tf"],
                         max_features=ccfg.get("max_features"))
    a = l2norm(wv.fit_transform(docs)) * np.sqrt(tc["w_word"])
    b = l2norm(cv.fit_transform(docs)) * np.sqrt(tc["w_char"])
    text = l2norm(sp.hstack([a, b]).tocsr())
    struct = struct_matrix(products, cfg)
    wt, ws = cfg["item_vector"]["w_text"], cfg["item_vector"]["w_struct"]
    blocks = [text * np.sqrt(wt), struct * np.sqrt(ws)]
    we = cfg["item_vector"].get("w_emb", 0)
    if we > 0:
        emb = sentence_embeddings(docs, cfg["item_vector"]["emb_model"])
        blocks.append(sp.csr_matrix(emb) * np.sqrt(we))
    combined = l2norm(sp.hstack(blocks).tocsr())
    ids = products.product_id.to_numpy()
    return ItemSpace(ids, {pid: i for i, pid in enumerate(ids)}, text, struct, combined,
                     wv, cv, tc["w_word"], tc["w_char"], wt)
