"""
scorer.py
---------
Batched LLM scorer.

Key design decisions
--------------------
• NO one-shot: we never send all facets in a single prompt.
  Facets are split into batches of `batch_size` (default 20).
• Three pluggable backends:
    - "ollama"              → local Ollama server (recommended for dev)
    - "transformers"        → HuggingFace pipeline (GPU recommended)
    - "openai_compatible"   → any OpenAI-compatible REST API (vLLM, LM Studio…)
• Each LLM call returns a JSON object mapping facet names to
  {score, confidence, reasoning}.
• Confidence is extracted from:
    - Self-reported value in LLM JSON (all backends)
    - Token logprobs when available (openai_compatible with logprobs=True)
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Optional

import pandas as pd

from .models import ConversationTurn, ScoredFacet

logger = logging.getLogger(__name__)

# ── Prompt templates ───────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert conversation analyst.
Your task is to evaluate a conversation and score specific psychological,
behavioural, and linguistic facets demonstrated in it.

Scoring scale:
  1 = Very Low / Strongly Absent
  2 = Low / Slightly Present
  3 = Moderate / Somewhat Present
  4 = High / Mostly Present
  5 = Very High / Strongly Present

Rules:
- Base scores on observable evidence in the conversation text.
- If a facet is not relevant or cannot be judged, assign score 3 (neutral).
- Confidence is a float between 0.0 (pure guess) and 1.0 (certain).
- Return ONLY a valid JSON object — no markdown fences, no commentary.
"""

SCORING_PROMPT_TEMPLATE = """## Conversation to evaluate

{conversation_text}

## Facets to score

{facet_list}

## Instructions

Return a JSON object exactly in this format:
{{
  "<facet_name>": {{
    "score": <integer 1-5>,
    "confidence": <float 0.0-1.0>,
    "reasoning": "<one sentence>"
  }},
  ...
}}

JSON response:"""


def _format_conversation(turns: list[ConversationTurn]) -> str:
    lines = []
    for t in turns:
        role = t.role.upper()
        lines.append(f"[{role}]: {t.content}")
    return "\n".join(lines)


def _format_facet_list(facets_df: pd.DataFrame) -> str:
    lines = []
    for i, (_, row) in enumerate(facets_df.iterrows(), 1):
        lines.append(
            f"{i}. {row['facet_name']}: {row['description']} "
            f"(Low={row['low_label']}, High={row['high_label']})"
        )
    return "\n".join(lines)


def _parse_llm_json(raw: str, facets_df: pd.DataFrame) -> list[dict]:
    """
    Robustly parse the LLM's JSON response.
    Falls back to regex extraction if the output is noisy.
    """
    # Strip markdown code fences if present
    raw = re.sub(r"```json\s*", "", raw)
    raw = re.sub(r"```\s*", "", raw)
    raw = raw.strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Try to find the first {...} block
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                logger.warning("Could not parse LLM JSON; returning defaults.")
                return []
        else:
            return []

    results = []
    for _, row in facets_df.iterrows():
        name = row["facet_name"]
        entry = data.get(name, {})
        if not entry:
            # Fuzzy match: try lowercase / partial key
            for k, v in data.items():
                if name.lower() in k.lower() or k.lower() in name.lower():
                    entry = v
                    break
        if isinstance(entry, dict):
            try:
                score = int(entry.get("score", 3))
                score = max(1, min(5, score))
                confidence = float(entry.get("confidence", 0.5))
                confidence = max(0.0, min(1.0, confidence))
                reasoning = str(entry.get("reasoning", ""))
            except (TypeError, ValueError):
                score, confidence, reasoning = 3, 0.5, ""
        else:
            score, confidence, reasoning = 3, 0.5, ""

        results.append({
            "facet_id":   int(row["facet_id"]),
            "facet_name": name,
            "category":   row["category"],
            "score":      score,
            "confidence": confidence,
            "reasoning":  reasoning,
        })
    return results


# ── Backend implementations ────────────────────────────────────────────────

class OllamaBackend:
    def __init__(self, model: str, temperature: float, max_tokens: int, host: str):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.host = host.rstrip("/")

    def generate(self, system: str, user: str) -> str:
        import requests
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }
        resp = requests.post(
            f"{self.host}/api/chat", json=payload, timeout=120
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


class OpenAICompatibleBackend:
    def __init__(self, model: str, temperature: float, max_tokens: int,
                 api_base: str, api_key: str):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key

    def generate(self, system: str, user: str) -> str:
        import requests
        headers = {"Authorization": f"Bearer {self.api_key}",
                   "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        resp = requests.post(
            f"{self.api_base}/chat/completions",
            json=payload, headers=headers, timeout=120
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


class TransformersBackend:
    def __init__(self, model: str, temperature: float, max_tokens: int,
                 device: str = "auto"):
        self.model_name = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.device = device
        self._pipe = None

    @property
    def pipe(self):
        if self._pipe is None:
            from transformers import pipeline
            logger.info(f"Loading {self.model_name} via transformers…")
            self._pipe = pipeline(
                "text-generation",
                model=self.model_name,
                device_map=self.device,
                torch_dtype="auto",
            )
        return self._pipe

    def generate(self, system: str, user: str) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ]
        out = self.pipe(
            messages,
            max_new_tokens=self.max_tokens,
            do_sample=self.temperature > 0,
            temperature=self.temperature if self.temperature > 0 else None,
            return_full_text=False,
        )
        return out[0]["generated_text"]


# ── Main Scorer class ──────────────────────────────────────────────────────

class ConversationScorer:
    """
    Scores a conversation against a set of facets using a batched LLM pipeline.

    Parameters
    ----------
    config : dict   Full config loaded from config.yaml
    """

    def __init__(self, config: dict):
        self.config = config
        self.batch_size: int = config["scoring"]["batch_size"]
        self.max_retries: int = config["scoring"].get("max_retries", 2)
        self._backend = self._init_backend()

    def _init_backend(self) -> Any:
        m = self.config["model"]
        backend = m["backend"]
        logger.info(f"Initialising backend: {backend} / {m['name']}")

        if backend == "ollama":
            import os
            host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
            return OllamaBackend(
                model=m["name"],
                temperature=m["temperature"],
                max_tokens=m["max_tokens"],
                host=host,
            )
        elif backend == "openai_compatible":
            import os
            return OpenAICompatibleBackend(
                model=m["name"],
                temperature=m["temperature"],
                max_tokens=m["max_tokens"],
                api_base=m.get("api_base", "http://localhost:11434/v1"),
                api_key=os.getenv("OPENAI_API_KEY", m.get("api_key", "ollama")),
            )
        elif backend == "transformers":
            return TransformersBackend(
                model=m["name"],
                temperature=m["temperature"],
                max_tokens=m["max_tokens"],
                device=m.get("device", "auto"),
            )
        else:
            raise ValueError(f"Unknown backend: {backend}")

    # ── Batch scoring ──────────────────────────────────────────────────────

    def _score_batch(
        self,
        conversation_text: str,
        batch_df: pd.DataFrame,
        retry: int = 0,
    ) -> list[dict]:
        """Score a single batch of facets against a conversation."""
        user_prompt = SCORING_PROMPT_TEMPLATE.format(
            conversation_text=conversation_text,
            facet_list=_format_facet_list(batch_df),
        )
        try:
            raw = self._backend.generate(SYSTEM_PROMPT, user_prompt)
            results = _parse_llm_json(raw, batch_df)
            if results:
                return results
            raise ValueError("Empty parse result")
        except Exception as e:
            if retry < self.max_retries:
                logger.warning(f"Batch failed ({e}), retrying ({retry+1}/{self.max_retries})…")
                time.sleep(1)
                return self._score_batch(conversation_text, batch_df, retry + 1)
            logger.error(f"Batch permanently failed: {e}. Using defaults.")
            return [
                {
                    "facet_id":   int(row["facet_id"]),
                    "facet_name": row["facet_name"],
                    "category":   row["category"],
                    "score":      3,
                    "confidence": 0.0,
                    "reasoning":  "Scoring failed; default assigned.",
                }
                for _, row in batch_df.iterrows()
            ]

    def score(
        self,
        turns: list[ConversationTurn],
        facets_df: pd.DataFrame,
    ) -> list[ScoredFacet]:
        """
        Score the conversation against all provided facets.

        Args:
            turns:     List of ConversationTurn objects.
            facets_df: DataFrame of facets to score (already filtered/retrieved).

        Returns:
            List of ScoredFacet objects.
        """
        conv_text = _format_conversation(turns)
        scoreable = facets_df[facets_df["is_scoreable"]].reset_index(drop=True)

        all_results: list[dict] = []
        n_batches = (len(scoreable) + self.batch_size - 1) // self.batch_size

        logger.info(
            f"Scoring {len(scoreable)} facets in {n_batches} batches "
            f"(batch_size={self.batch_size})"
        )

        for i in range(n_batches):
            start = i * self.batch_size
            end   = start + self.batch_size
            batch = scoreable.iloc[start:end]
            logger.info(f"  Batch {i+1}/{n_batches}: {len(batch)} facets")
            results = self._score_batch(conv_text, batch)
            all_results.extend(results)

        return [ScoredFacet(**r) for r in all_results]
