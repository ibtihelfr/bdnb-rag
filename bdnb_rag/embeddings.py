"""Embedding models, loaded once and shared by indexing (step 7) and search (step 8)."""

from functools import lru_cache

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import models

from bdnb_rag import config


@lru_cache(maxsize=1)
def dense_model():
    """Loaded on first use, then reused (loading takes ~1 s)."""
    return TextEmbedding(config.DENSE_MODEL)


@lru_cache(maxsize=1)
def sparse_model():
    return SparseTextEmbedding(
        config.SPARSE_MODEL, language=config.BM25_LANGUAGE, avg_len=config.BM25_AVG_LEN
    )


def to_qdrant_sparse(embedding):
    """fastembed SparseEmbedding -> Qdrant SparseVector."""
    return models.SparseVector(
        indices=embedding.indices.tolist(), values=embedding.values.tolist()
    )


# --- Documents (indexing) -----------------------------------------------------------

def embed_documents_dense(texts):
    return [vector.tolist() for vector in dense_model().embed(texts, batch_size=256)]


def embed_documents_sparse(texts):
    return [to_qdrant_sparse(e) for e in sparse_model().embed(texts, batch_size=256)]


# --- Queries (search) ---------------------------------------------------------------
# BM25 encodes queries differently from documents (no term-frequency weighting),
# which is why fastembed has a separate query_embed().

def embed_query_dense(text):
    return next(iter(dense_model().query_embed(text))).tolist()


def embed_query_sparse(text):
    return to_qdrant_sparse(next(iter(sparse_model().query_embed(text))))
