# 🧠 Conversation Facet Scorer

A **production-ready benchmark** that scores every conversation turn across **300+ psychological, linguistic and behavioural facets** — and scales to **5000+ facets without redesign**.

---

## Architecture

```
Input Conversation (text turns)
        │
        ▼
┌─────────────────────┐
│   FacetRetriever    │ ← All facets embedded with sentence-transformers
│  (all-MiniLM-L6-v2)│   Embeddings cached as .npy for instant reuse
└────────┬────────────┘
         │  top-K most relevant facets (default 50)
         ▼
┌─────────────────────┐
│  ConversationScorer │   Splits facets into batches of 20
│  (batched LLM)      │   Each batch → 1 structured LLM call
│                     │   Returns: score (1–5) + confidence + reasoning
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│     EvalResult      │   Pydantic model — JSON serialisable
│     (Pydantic)      │
└─────────────────────┘
```

### Why this scales to 5000+ facets

| Total Facets | Strategy | LLM Calls per Conversation |
|---|---|---|
| ≤ 300 | Score all | ~15 (@ batch_size=20) |
| 5 000 | Retrieve top-50 → score | ~3 |
| 50 000 | Retrieve top-50 → score | ~3 |

The retrieval step selects only the most semantically relevant facets for each conversation. Adding more facets = adding rows to the CSV and running `preprocess.py` — **zero code changes**.

---

## Hard Constraints ✅

| Constraint | How it's met |
|---|---|
| No one-shot prompting | Max `batch_size` (default 20) facets per LLM call |
| Open-weights ≤ 16B | Llama 3 8B / Qwen2 8B / Mistral 7B via Ollama or HuggingFace |
| ≥ 5000 facet support | Retrieval layer — facet count only affects embedding time |

## Brownie Points ✅

| Feature | Status |
|---|---|
| Confidence outputs | ✅ Per-score float (0.0–1.0) + self-reported by LLM |
| Dockerised baseline | ✅ `Dockerfile` + `docker-compose.yml` with Ollama sidecar |
| Sample UI | ✅ Streamlit app (`ui/app.py`) |

---

## Quickstart

### 1. Prerequisites

- Python 3.10+
- [Ollama](https://ollama.ai) running locally

```bash
# Install Ollama, then pull a model
ollama pull llama3:8b
```

### 2. Install dependencies

```bash
git clone https://github.com/your-username/conversation-facet-scorer
cd conversation-facet-scorer
pip install -r requirements.txt
```

### 3. Preprocess facets

```bash
python src/preprocess.py
```

This cleans the raw CSV and adds `category`, `description`, `polarity`, `scoring_rubric`, and `keywords` columns.

### 4. Generate sample conversations

```bash
python scripts/generate_sample_conversations.py
```

### 5. Score a conversation (CLI)

```bash
python -m src.pipeline --input conversations/sample_conversations.json --output my_scores.json
```

Or interactively:

```bash
python -m src.pipeline
# > user: I'm feeling really down today.
# > assistant: I'm sorry to hear that. Tell me more.
# > DONE
```

### 6. Launch the UI

```bash
streamlit run ui/app.py
# Open http://localhost:8501
```

---

## Docker

```bash
# Build & start everything (Ollama + Scorer + UI)
docker-compose up --build

# Open http://localhost:8501
```

The Ollama container automatically pulls `llama3:8b` on first start.

---

## Configuration

Edit `config.yaml` to change the model, backend, batch size, or retrieval settings.

```yaml
model:
  backend: "ollama"     # ollama | transformers | openai_compatible
  name: "llama3:8b"
  temperature: 0.1

scoring:
  batch_size: 20        # facets per LLM call — no one-shot

retrieval:
  enabled: true
  top_k: 50             # retrieve top-50 relevant facets per conversation
  embedding_model: "all-MiniLM-L6-v2"
```

### Switching models

```yaml
# Qwen2 8B
model:
  backend: "ollama"
  name: "qwen2:8b"

# Mistral 7B via vLLM
model:
  backend: "openai_compatible"
  name: "mistralai/Mistral-7B-Instruct-v0.2"
  api_base: "http://localhost:8000/v1"
```

---

## Score Scale

| Score | Label |
|---|---|
| 1 | Very Low / Strongly Absent |
| 2 | Low / Slightly Present |
| 3 | Moderate / Somewhat Present |
| 4 | High / Mostly Present |
| 5 | Very High / Strongly Present |

---

## Data Pipeline

### Raw CSV → Processed CSV

`src/preprocess.py` adds these columns to the facets:

| Column | Description |
|---|---|
| `facet_id` | Stable integer key |
| `facet_name` | Cleaned name (no numbering or colons) |
| `category` | High-level group (PERSONALITY, COGNITIVE, EMOTIONAL…) |
| `subcategory` | Finer grouping |
| `description` | One-sentence definition |
| `polarity` | `positive` / `negative` / `neutral` |
| `low_label` | What score 1 means for this facet |
| `high_label` | What score 5 means for this facet |
| `scoring_rubric` | Compact rubric string |
| `keywords` | Comma-separated retrieval keywords |
| `is_scoreable` | False for section-header rows |

---

## Project Structure

```
conversation-facet-scorer/
├── data/
│   ├── facets_raw.csv           ← Original assignment CSV
│   └── facets_processed.csv     ← Cleaned + enriched (generated)
├── src/
│   ├── __init__.py
│   ├── models.py                ← Pydantic schemas
│   ├── preprocess.py            ← Data cleaning pipeline
│   ├── retriever.py             ← Semantic facet retrieval
│   ├── scorer.py                ← Batched LLM scorer (3 backends)
│   └── pipeline.py              ← End-to-end orchestrator + CLI
├── ui/
│   └── app.py                   ← Streamlit UI
├── conversations/
│   └── sample_conversations.json ← 55 sample conversations with scores
├── scripts/
│   └── generate_sample_conversations.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── config.yaml
└── .env.example
```

---

## API Usage

```python
from src.pipeline import EvaluationPipeline
from src.models import ConversationTurn

pipeline = EvaluationPipeline()

result = pipeline.evaluate(
    turns=[
        ConversationTurn(role="user",      content="I've been feeling really down lately."),
        ConversationTurn(role="assistant", content="I'm sorry to hear that. Tell me more."),
    ]
)

for scored_facet in result.scores:
    print(f"{scored_facet.facet_name}: {scored_facet.score}/5 (conf: {scored_facet.confidence:.0%})")
```

---

## Deliverables

- [x] **GitHub repository** with full documentation (this README)
- [x] **55 sample conversations** in `conversations/sample_conversations.json`
- [x] **Dockerised baseline** (`Dockerfile` + `docker-compose.yml`)
- [x] **Sample UI** (`ui/app.py` — Streamlit)
- [x] **Confidence outputs** for every score

---

## License

MIT
