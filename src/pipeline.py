"""
pipeline.py
-----------
End-to-end orchestrator:

  Input conversation
        │
        ▼
  [FacetRetriever]  ← all facets embedded (cached)
        │  top-K relevant facets
        ▼
  [ConversationScorer]
        │  batches of batch_size facets → LLM → scores + confidence
        ▼
  [EvalResult]  JSON-serialisable output

Scalability:
  - With retrieval enabled (default) the scorer sees at most `top_k` facets,
    so adding facets to the CSV costs only embedding time — no code changes.
  - With retrieval disabled all facets are scored in sequential batches.
"""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path

import pandas as pd
import yaml

from .models import ConversationTurn, EvalResult
from .retriever import FacetRetriever
from .scorer import ConversationScorer

logger = logging.getLogger(__name__)


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_facets(path: str = "data/facets_processed.csv") -> pd.DataFrame:
    return pd.read_csv(path)


class EvaluationPipeline:
    """
    Production-ready evaluation pipeline.

    Usage
    -----
    >>> pipeline = EvaluationPipeline()
    >>> result = pipeline.evaluate(
    ...     turns=[
    ...         ConversationTurn(role="user", content="I'm feeling really down."),
    ...         ConversationTurn(role="assistant", content="I'm sorry to hear that. Tell me more."),
    ...     ]
    ... )
    >>> print(result.model_dump_json(indent=2))
    """

    def __init__(self, config_path: str = "config.yaml"):
        self.config = load_config(config_path)
        self.facets_df = load_facets(self.config["data"]["facets_path"])

        # Retriever
        ret_cfg = self.config["retrieval"]
        self.retriever = FacetRetriever(
            facets_df=self.facets_df,
            embedding_model=ret_cfg["embedding_model"],
            cache_path=ret_cfg.get("embeddings_cache_path") if ret_cfg.get("cache_embeddings") else None,
            top_k=ret_cfg["top_k"],
        )

        # Scorer
        self.scorer = ConversationScorer(self.config)

        # Pre-compute embeddings (loads from cache if available)
        if ret_cfg["enabled"]:
            self.retriever.embed_facets()

    def evaluate(
        self,
        turns: list[ConversationTurn],
        conversation_id: str | None = None,
        metadata: dict | None = None,
        use_retrieval: bool | None = None,
    ) -> EvalResult:
        """
        Run the full pipeline for a single conversation.

        Args:
            turns:           List of ConversationTurn objects.
            conversation_id: Optional stable ID; auto-generated if None.
            metadata:        Arbitrary metadata to attach to the result.
            use_retrieval:   Override config retrieval setting.

        Returns:
            EvalResult with per-facet scores and confidence values.
        """
        cid = conversation_id or str(uuid.uuid4())[:8]
        retrieval_on = (
            use_retrieval
            if use_retrieval is not None
            else self.config["retrieval"]["enabled"]
        )

        # 1. Retrieve relevant facets
        if retrieval_on:
            conv_text = " ".join(t.content for t in turns)
            facets_to_score = self.retriever.retrieve(conv_text)
            logger.info(
                f"[{cid}] Retrieved {len(facets_to_score)} facets "
                f"(out of {len(self.retriever.df)} total scoreable)."
            )
        else:
            facets_to_score = self.retriever.retrieve_all()
            logger.info(f"[{cid}] Scoring all {len(facets_to_score)} facets (retrieval disabled).")

        # 2. Score in batches
        scored = self.scorer.score(turns, facets_to_score)

        return EvalResult(
            conversation_id=cid,
            turns=turns,
            scores=scored,
            model_used=self.config["model"]["name"],
            total_facets_scored=len(scored),
            metadata=metadata or {},
        )

    def evaluate_from_dict(self, conversation: dict) -> EvalResult:
        """
        Convenience method: accept a dict with a 'turns' list.

        Expected format:
        {
            "conversation_id": "optional-id",
            "turns": [
                {"role": "user",      "content": "..."},
                {"role": "assistant", "content": "..."}
            ],
            "metadata": {}
        }
        """
        turns = [ConversationTurn(**t) for t in conversation["turns"]]
        return self.evaluate(
            turns=turns,
            conversation_id=conversation.get("conversation_id"),
            metadata=conversation.get("metadata", {}),
        )

    def evaluate_batch(self, conversations: list[dict]) -> list[EvalResult]:
        """Score a list of conversations sequentially."""
        results = []
        for i, conv in enumerate(conversations, 1):
            logger.info(f"Evaluating conversation {i}/{len(conversations)}")
            results.append(self.evaluate_from_dict(conv))
        return results


# ── CLI entry point ────────────────────────────────────────────────────────

def main():
    import argparse
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Conversation Facet Scorer")
    parser.add_argument("--config",  default="config.yaml")
    parser.add_argument("--input",   help="JSON file with conversations")
    parser.add_argument("--output",  default="output_scores.json")
    parser.add_argument("--no-retrieval", action="store_true")
    args = parser.parse_args()

    pipeline = EvaluationPipeline(config_path=args.config)

    if args.input:
        with open(args.input) as f:
            data = json.load(f)
        conversations = data if isinstance(data, list) else [data]
    else:
        # Interactive mode
        print("Enter conversation turns (type 'DONE' on a new line to finish):")
        print("Format:  role: content   (e.g.  user: Hello!)")
        turns_raw = []
        while True:
            line = input("> ").strip()
            if line.upper() == "DONE":
                break
            if ":" in line:
                role, content = line.split(":", 1)
                turns_raw.append({"role": role.strip().lower(), "content": content.strip()})
        conversations = [{"turns": turns_raw}]

    results = []
    for conv in conversations:
        r = pipeline.evaluate_from_dict(conv)
        results.append(r.model_dump())

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written → {args.output}")


if __name__ == "__main__":
    main()
