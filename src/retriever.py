"""
retriever.py
------------
Semantic retrieval layer that enables the system to scale to 5000+ facets
without changing the scorer or prompt architecture.

How it works:
  1. All facet names + descriptions are embedded once with a lightweight
     sentence-transformer model (all-MiniLM-L6-v2, 80 MB).
  2. Embeddings are cached as a .npy file so subsequent runs are instant.
  3. Given a conversation text, the retriever computes its embedding and
     returns the top-K most semantically similar facets using cosine similarity.

Why this enables 5000+ facets:
  - The scorer only ever sees top_k (default 50) facets per call, so prompt
    length stays constant regardless of the total facet count.
  - Adding more facets = adding rows to the CSV and re-running embed().
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FacetRetriever:
    """
    Embeds all facets and retrieves the top-K most relevant ones for a
    given conversation.
    """

    def __init__(
        self,
        facets_df: pd.DataFrame,
        embedding_model: str = "all-MiniLM-L6-v2",
        cache_path: Optional[str] = "data/facets_embeddings.npy",
        top_k: int = 50,
    ):
        self.df = facets_df[facets_df["is_scoreable"]].reset_index(drop=True)
        self.top_k = top_k
        self.embedding_model_name = embedding_model
        self.cache_path = Path(cache_path) if cache_path else None
        self._model = None
        self._embeddings: Optional[np.ndarray] = None

    # ── Lazy model loading ─────────────────────────────────────────────────

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {self.embedding_model_name}")
            self._model = SentenceTransformer(self.embedding_model_name)
        return self._model

    # ── Embedding management ───────────────────────────────────────────────

    def _make_facet_texts(self) -> list[str]:
        """Combine name + description for richer embeddings."""
        return [
            f"{row['facet_name']}. {row['description']}"
            for _, row in self.df.iterrows()
        ]

    def embed_facets(self, force: bool = False) -> np.ndarray:
        """
        Compute or load cached facet embeddings.

        Args:
            force: Re-compute even if cache exists.

        Returns:
            np.ndarray of shape (n_facets, embedding_dim)
        """
        if not force and self.cache_path and self.cache_path.exists():
            logger.info(f"Loading cached embeddings from {self.cache_path}")
            self._embeddings = np.load(str(self.cache_path))
            if self._embeddings.shape[0] != len(self.df):
                logger.warning(
                    "Cached embeddings size mismatch — recomputing."
                )
                return self.embed_facets(force=True)
            return self._embeddings

        logger.info(f"Computing embeddings for {len(self.df)} facets…")
        texts = self._make_facet_texts()
        self._embeddings = self.model.encode(
            texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True
        )

        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(str(self.cache_path), self._embeddings)
            logger.info(f"Embeddings cached → {self.cache_path}")

        return self._embeddings

    # ── Retrieval ──────────────────────────────────────────────────────────

    def retrieve(
        self,
        conversation_text: str,
        top_k: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Return the top-K most relevant facets for the given conversation text.

        Args:
            conversation_text: Concatenated conversation turns as a string.
            top_k: Override the default top_k.

        Returns:
            DataFrame subset of self.df, sorted by relevance (descending).
        """
        k = top_k or self.top_k

        if self._embeddings is None:
            self.embed_facets()

        query_emb = self.model.encode(
            [conversation_text], normalize_embeddings=True
        )
        # Cosine similarity (embeddings are L2-normalised → dot product = cosine)
        scores = (self._embeddings @ query_emb.T).squeeze()

        if len(self.df) <= k:
            # All facets fit — no need to filter
            return self.df.copy()

        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        result = self.df.iloc[top_idx].copy()
        result["relevance_score"] = scores[top_idx]
        return result

    def retrieve_all(self) -> pd.DataFrame:
        """Return all scoreable facets (used when retrieval is disabled)."""
        return self.df.copy()
