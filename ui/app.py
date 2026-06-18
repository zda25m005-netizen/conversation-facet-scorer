"""
app.py — Streamlit UI for Conversation Facet Scorer
----------------------------------------------------
Run with:  streamlit run ui/app.py
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Allow imports from the project root
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Conversation Facet Scorer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.score-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 12px;
    font-weight: bold;
    font-size: 0.85rem;
    color: white;
}
.score-1 { background-color: #e74c3c; }
.score-2 { background-color: #e67e22; }
.score-3 { background-color: #f1c40f; color: #333; }
.score-4 { background-color: #2ecc71; }
.score-5 { background-color: #27ae60; }
.confidence-bar {
    height: 6px;
    border-radius: 3px;
    background: #ddd;
    margin-top: 4px;
}
.confidence-fill {
    height: 6px;
    border-radius: 3px;
    background: #3498db;
}
</style>
""", unsafe_allow_html=True)


# ── Score colour helper ────────────────────────────────────────────────────
SCORE_LABELS = {1: "Very Low", 2: "Low", 3: "Moderate", 4: "High", 5: "Very High"}
SCORE_COLOURS = {1: "#e74c3c", 2: "#e67e22", 3: "#f1c40f", 4: "#2ecc71", 5: "#27ae60"}

def score_badge(score: int) -> str:
    colour = SCORE_COLOURS.get(score, "#999")
    label = SCORE_LABELS.get(score, str(score))
    return f'<span class="score-badge" style="background:{colour}; color:{"#333" if score==3 else "white"}">{score} — {label}</span>'


# ── Pipeline loader (cached) ───────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model and facets…")
def get_pipeline():
    os.chdir(ROOT)
    from src.pipeline import EvaluationPipeline
    return EvaluationPipeline(config_path="config.yaml")


# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")
    st.markdown("---")

    use_retrieval = st.toggle(
        "Semantic Retrieval",
        value=True,
        help="Only score the most relevant facets for this conversation. "
             "Enables support for 5000+ facets.",
    )
    top_k = st.slider("Top-K Facets to Retrieve", 10, 100, 50, step=5,
                      disabled=not use_retrieval)
    batch_size = st.slider("Batch Size (facets per LLM call)", 5, 30, 20, step=5)

    st.markdown("---")
    st.markdown("### About")
    st.markdown(
        "Scores every conversation turn on up to **5000 facets** covering "
        "personality, emotion, cognition, social skills and more.\n\n"
        "**Model**: Llama 3 8B (via Ollama)  \n"
        "**Scale**: 1 (Very Low) → 5 (Very High)"
    )

    st.markdown("---")
    show_demo = st.button("📂 Load Demo Conversation")


# ── Main area ──────────────────────────────────────────────────────────────
st.title("🧠 Conversation Facet Scorer")
st.caption("Benchmark any conversation across 300+ psychological, linguistic and behavioural facets.")

tab_score, tab_browse, tab_about = st.tabs(["Score a Conversation", "Browse Sample Data", "Architecture"])

# ── TAB 1: Score ──────────────────────────────────────────────────────────
with tab_score:
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("Input Conversation")
        st.caption("One turn per line. Format: `role: content`  (e.g. `user: Hello!`)")

        DEMO_TEXT = """user: I've been feeling really down lately. Nothing seems to matter.
assistant: I hear you, and I'm glad you're sharing this with me. Can you tell me more about what's been happening?
user: It's just everything — work, relationships, my health. I don't know where to start.
assistant: That's okay. We don't need to tackle everything at once. Let's start with whatever feels heaviest right now."""

        default_text = DEMO_TEXT if show_demo else ""
        conversation_input = st.text_area(
            "Conversation",
            value=default_text,
            height=220,
            label_visibility="collapsed",
            placeholder="user: Hello, I need some help.\nassistant: Of course! What can I do for you?",
        )

        category_filter = st.multiselect(
            "Filter facet categories (optional — leave blank for all)",
            options=["PERSONALITY", "COGNITIVE", "EMOTIONAL", "SOCIAL",
                     "COMMUNICATION", "LEADERSHIP", "CREATIVE", "ETHICAL",
                     "HEALTH", "SPIRITUAL", "MOTIVATIONAL", "LIFESTYLE",
                     "BEHAVIORAL", "TECHNICAL", "CULTURAL", "SELF", "PSYCHOLOGICAL", "GENERAL"],
            default=[],
        )

        run_btn = st.button("▶ Score Conversation", type="primary", use_container_width=True)

    with col2:
        st.subheader("Results")

        if run_btn and conversation_input.strip():
            # Parse turns
            turns_raw = []
            for line in conversation_input.strip().splitlines():
                line = line.strip()
                if not line:
                    continue
                if ":" in line:
                    role, content = line.split(":", 1)
                    turns_raw.append({"role": role.strip().lower(), "content": content.strip()})
                else:
                    st.warning(f"Skipped unparseable line: '{line}'")

            if not turns_raw:
                st.error("No valid turns found. Use format: `role: content`")
            else:
                with st.spinner("Scoring conversation…"):
                    try:
                        pipeline = get_pipeline()

                        # Override config settings from sidebar
                        pipeline.config["retrieval"]["top_k"] = top_k
                        pipeline.config["scoring"]["batch_size"] = batch_size

                        from src.models import ConversationTurn
                        turns = [ConversationTurn(**t) for t in turns_raw]
                        result = pipeline.evaluate(
                            turns=turns,
                            use_retrieval=use_retrieval,
                        )

                        scores = result.scores
                        if category_filter:
                            scores = [s for s in scores if s.category in category_filter]

                        # Sort by score descending
                        scores_sorted = sorted(scores, key=lambda x: -x.score)

                        st.success(f"Scored {len(scores)} facets across {len(set(s.category for s in scores))} categories")

                        # Save to session state for export
                        st.session_state["last_result"] = result

                        # Display table
                        rows = []
                        for s in scores_sorted:
                            rows.append({
                                "Facet": s.facet_name,
                                "Category": s.category,
                                "Score": s.score,
                                "Confidence": s.confidence,
                                "Reasoning": s.reasoning or "",
                            })
                        df_results = pd.DataFrame(rows)

                        # Colour-coded display
                        for _, row in df_results.iterrows():
                            with st.container():
                                c1, c2, c3 = st.columns([3, 1, 1])
                                with c1:
                                    st.markdown(f"**{row['Facet']}** `{row['Category']}`")
                                    if row["Reasoning"]:
                                        st.caption(row["Reasoning"])
                                with c2:
                                    st.markdown(score_badge(int(row["Score"])), unsafe_allow_html=True)
                                with c3:
                                    conf_pct = int(row["Confidence"] * 100)
                                    st.markdown(
                                        f'<div style="font-size:0.8rem">Conf: {conf_pct}%</div>'
                                        f'<div class="confidence-bar"><div class="confidence-fill" style="width:{conf_pct}%"></div></div>',
                                        unsafe_allow_html=True,
                                    )
                                st.divider()

                    except Exception as e:
                        st.error(f"Scoring failed: {e}")
                        st.info("Make sure Ollama is running: `ollama serve` and `ollama pull llama3:8b`")

        elif run_btn:
            st.warning("Please enter a conversation above.")

        # Export buttons
        if "last_result" in st.session_state:
            result = st.session_state["last_result"]
            result_json = json.dumps(result.model_dump(), indent=2)
            st.download_button(
                "⬇ Download JSON",
                data=result_json,
                file_name=f"scores_{result.conversation_id}.json",
                mime="application/json",
            )
            # CSV export
            rows = [{"facet": s.facet_name, "category": s.category,
                     "score": s.score, "confidence": s.confidence,
                     "reasoning": s.reasoning}
                    for s in result.scores]
            csv = pd.DataFrame(rows).to_csv(index=False)
            st.download_button(
                "⬇ Download CSV",
                data=csv,
                file_name=f"scores_{result.conversation_id}.csv",
                mime="text/csv",
            )


# ── TAB 2: Browse samples ─────────────────────────────────────────────────
with tab_browse:
    st.subheader("Sample Conversations & Scores")

    sample_path = ROOT / "conversations" / "sample_conversations.json"
    if sample_path.exists():
        with open(sample_path) as f:
            samples = json.load(f)

        domains = sorted({s["domain"] for s in samples})
        selected_domain = st.selectbox("Filter by domain", ["All"] + domains)

        filtered = samples if selected_domain == "All" else [s for s in samples if s["domain"] == selected_domain]
        st.caption(f"Showing {len(filtered)} of {len(samples)} conversations")

        for conv in filtered:
            with st.expander(f"**{conv['conversation_id']}** — {conv['domain']} / {conv['case_type']}"):
                st.markdown("**Conversation:**")
                for turn in conv["turns"]:
                    role_icon = "🧑" if turn["role"] == "user" else "🤖"
                    st.markdown(f"{role_icon} **{turn['role'].capitalize()}**: {turn['content']}")

                st.markdown("**Facet Scores:**")
                score_data = []
                for facet, data in conv["scores"].items():
                    score_data.append({
                        "Facet": facet,
                        "Score": data["score"],
                        "Confidence": f"{data['confidence']:.0%}",
                        "Reasoning": data["reasoning"],
                    })
                st.dataframe(pd.DataFrame(score_data), use_container_width=True, hide_index=True)
    else:
        st.info("Sample conversations not found. Run `python scripts/generate_sample_conversations.py` first.")


# ── TAB 3: Architecture ────────────────────────────────────────────────────
with tab_about:
    st.subheader("System Architecture")
    st.markdown("""
```
Input Conversation (text turns)
        │
        ▼
┌───────────────────┐
│  FacetRetriever   │ ← 300–5000 facets (CSV) embedded with
│  (sentence-trans) │   sentence-transformers, cached as .npy
└────────┬──────────┘
         │ top-K most relevant facets (default 50)
         ▼
┌───────────────────┐
│  ConversationScor │   Batches of 20 facets per LLM call
│  er (batched)     │   ← NO one-shot prompting
└────────┬──────────┘
         │ per-facet: score (1-5) + confidence + reasoning
         ▼
┌───────────────────┐
│   EvalResult      │   JSON-serialisable output
│   (Pydantic)      │
└───────────────────┘
```

### Scale to 5000+ Facets

| Facets | Strategy | LLM Calls |
|--------|----------|-----------|
| ≤ 300  | Score all (no retrieval) | 15 calls @ 20/batch |
| 5000   | Retrieve top-50, then score | 3 calls @ 20/batch |
| 50000  | Retrieve top-50, then score | 3 calls @ 20/batch |

The retrieval step is the only change — the scorer is untouched.

### Supported Backends
- **Ollama** (recommended for local dev) — `llama3:8b`, `qwen2:8b`, `mistral:7b`
- **HuggingFace Transformers** — any chat model ≤ 16B
- **OpenAI-compatible** — vLLM, LM Studio, Together AI, etc.

### Score Scale
| Score | Label |
|-------|-------|
| 1 | Very Low / Strongly Absent |
| 2 | Low / Slightly Present |
| 3 | Moderate / Somewhat Present |
| 4 | High / Mostly Present |
| 5 | Very High / Strongly Present |
    """)
