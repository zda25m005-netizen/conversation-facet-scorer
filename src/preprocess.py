"""
preprocess.py
-------------
Cleans the raw facets CSV and enriches it with additional columns:
  - facet_id       : stable integer key
  - facet_name     : cleaned human-readable name
  - category       : high-level group (PERSONALITY, COGNITIVE, EMOTIONAL, …)
  - subcategory    : finer grouping where applicable
  - description    : one-sentence definition
  - polarity       : 'positive', 'negative', or 'neutral'
  - high_label     : what a score of 5 means for this facet
  - low_label      : what a score of 1 means for this facet
  - scoring_rubric : concise rubric string (1→5)
  - keywords       : comma-separated retrieval keywords
  - is_scoreable   : False for section-header rows, True otherwise
"""

import re
import pandas as pd

# ── raw facet list (from CSV) ──────────────────────────────────────────────
RAW_PATH = "data/facets_raw.csv"
OUT_PATH  = "data/facets_processed.csv"

# ── category mapping keywords ──────────────────────────────────────────────
CATEGORY_RULES = [
    # (regex_pattern_on_name, category, subcategory)
    (r"leadership|delegate|delegation|authority|management|transactional|democratic", "LEADERSHIP", "Leadership Style"),
    (r"spiritual|sufi|dhikr|quran|seerah|kirtan|bhagavad|vrata|yoga|ridvan|shabbat|gnostic|kabbalah|sephira|zohar|i ching|hexagram|buddhist|eightfold|jewish|sukkot|sikh|hindu|islamic|pilgrimage|mantra|meditation|ego dissolution|satya|holiness|aura|channeling|reiki|energy.heal|astrology", "SPIRITUAL", "Spiritual Practice"),
    (r"neuroticism|extraversion|agreeableness|conscientiousness|openness|psychoticism|hysteria|hypomania|depression|anxiety|schizophrenia|paranoia|social desirability|operant|acculturative|identity diffusion|perfectionistic|consummatory|resilience.trait|hope scale|psychological safety|self.compassion|executive.function|cultural intelligence|eye.contact avoidance|faux pas|mentalizing", "PSYCHOLOGICAL", "Psychological Construct"),
    (r"memory|recall|retention|auditory memory|sequential memory|working memory|information retention", "COGNITIVE", "Memory"),
    (r"reasoning|intelligence|iq|spatial|numerical|logical|analytical|estimat|arithmetic|synthesis|comprehension|understanding|cognitive measure|cognitive processing", "COGNITIVE", "Reasoning & Intelligence"),
    (r"attention|inattentive|divided attention|focus", "COGNITIVE", "Attention"),
    (r"emotional|emotion|affect|mood|sentiment|empathy|compassion fatigue|burnout|stress|anxiety|sadness|hopelessness|hysteria", "EMOTIONAL", "Emotional Traits"),
    (r"communication|verbal|non.verbal|listening|storytelling|language|sentence|spelling|brevity|outspoken|talkativeness|eye.contact duration", "COMMUNICATION", "Communication Skills"),
    (r"social|interpersonal|collaboration|cooperation|peer|community|participation|relationship|affiliation|collectedness|network|interaction|belonging|civility|cordiality", "SOCIAL", "Social Skills"),
    (r"creativity|creative|originality|innovation|artistic|aesthetic|imagination|quirkiness", "CREATIVE", "Creativity"),
    (r"ethical|honesty|integrity|moral|justice|decency|dignity|fairness|equitable|impartial|dishonest|unethical", "ETHICAL", "Ethics & Integrity"),
    (r"health|medical|fsH|hormone|basophil|immune|metabolic|sleep|caffeine|chronic pain|polygenic|chromatin|parathyroid|serotonin|vision|drug.use", "HEALTH", "Health & Biology"),
    (r"motivation|achievement|intrinsic|extrinsic|drive|ambition|goal|aspiration|desire|need for", "MOTIVATIONAL", "Motivation"),
    (r"lifestyle|diet|nutrition|exercise|sleep|travel|cooking|dance|sport|outdoor|commute|transport|volunteer|eco|tourism|graffiti|choir|museum", "LIFESTYLE", "Lifestyle & Habits"),
    (r"personality|hexaco|big five|enneagram|mbti|judging|perceiving|assertive|submissive|dominant|introvert|extravert|neurotic|open|conscien|agreeable", "PERSONALITY", "Personality Trait"),
    (r"leadership", "LEADERSHIP", "Leadership"),
    (r"data|computer|technical|network|troubleshoot|filing|alphabetical|numeric|analysis", "TECHNICAL", "Technical Skills"),
    (r"cultural|multicultural|nationality|ethnocentric|patriot|value orientation|identity|collectiv|individual", "CULTURAL", "Cultural Identity"),
    (r"self.esteem|self.efficacy|self.direct|self.control|self.improve|self.reflection|self.righteous|self.effacement|self.perspective|dignity|esteem", "SELF", "Self-Concept"),
    (r"behavioral|tendency|compulsive|impulsive|rebellious|passive.aggressive|stubborn|avoidance|conformity|conventional|casual", "BEHAVIORAL", "Behavioral Tendency"),
]

# ── polarity lookup ────────────────────────────────────────────────────────
POSITIVE_KEYWORDS = {
    "compassion","assertiveness","bravery","courage","dauntlessness","enthusiasm",
    "hardworking","determinedness","perseverance","genuine","honesty","integrity",
    "kindness","warmheartedness","civility","cordiality","decency","dignity",
    "openness","creativity","originality","adaptability","cooperation","collaboration",
    "leadership","self.improvement","self.efficacy","self.esteem","confidence",
    "happiness","contentment","joyfulness","blissfulness","merriness","high.spirited",
    "patience","peacefulness","equitableness","justice","ethical","sportsmanship",
    "chivalrousness","generosity","big.heartedness","affection","compassion",
    "empathy","flexibility","resilience","initiative","vivacity","ardency",
    "exemplariness","frankness","independence","individuality","listening",
    "storytelling","data analysis","critical reasoning","logical","synthesis",
    "brevity","orderliness","organized","meeting deadlines","delegation","doggedness",
}
NEGATIVE_KEYWORDS = {
    "naivety","hostility","dishonesty","hatefulness","coarseness","cantankerousness",
    "immaturity","slothfulness","inefficiency","impracticalness","disrespect",
    "disagreeableness","impudence","brazenness","suspicion","selfishness",
    "passive.aggressive","martyrdom","self.righteous","ethnocentrism","conformity",
    "submission","servility","withdrawnness","aloofness","moroseness","depression",
    "burnout","compassion fatigue","compulsive","hysteria","psychoticism",
    "inattentiveness","unassertiveness","hesitation","discontentment","desperation",
    "overprotectiveness","seeking approval","sensationalism","harmfulness",
    "rebelliousness","clumsiness","effeteness","boredom susceptibility",
}

# ── rubric templates ───────────────────────────────────────────────────────
RUBRIC_POSITIVE = "1=Strongly Absent | 2=Slightly Present | 3=Moderate | 4=Mostly Present | 5=Strongly Present"
RUBRIC_NEGATIVE = "1=Strongly Absent (good) | 2=Slightly Present | 3=Moderate | 4=Mostly Present | 5=Strongly Present (bad)"
RUBRIC_NEUTRAL  = "1=Very Low | 2=Low | 3=Moderate | 4=High | 5=Very High"


def clean_name(raw: str) -> str:
    """Strip leading numbering like '644. ' or '800.' and trailing ':'."""
    s = re.sub(r"^\d+\.\s*", "", raw.strip())   # leading number
    s = re.sub(r"\s*:\s*$", "", s)               # trailing colon
    return s.strip()


def is_header(raw: str) -> bool:
    """Rows that end with ':' are section headers, not scoreable facets."""
    cleaned = re.sub(r"^\d+\.\s*", "", raw.strip())
    return cleaned.endswith(":")


def classify_category(name: str):
    """Return (category, subcategory) based on keyword rules."""
    lower = name.lower()
    for pattern, cat, sub in CATEGORY_RULES:
        if re.search(pattern, lower):
            return cat, sub
    return "GENERAL", "General"


def get_polarity(name: str) -> str:
    lower = name.lower()
    for kw in POSITIVE_KEYWORDS:
        if kw in lower:
            return "positive"
    for kw in NEGATIVE_KEYWORDS:
        if kw in lower:
            return "negative"
    return "neutral"


def make_description(name: str, category: str) -> str:
    """Generate a concise one-line description."""
    templates = {
        "PERSONALITY":    f"Personality trait measuring the degree of {name.lower()} exhibited in behaviour and thought.",
        "COGNITIVE":      f"Cognitive ability measuring {name.lower()} in thinking and problem-solving tasks.",
        "EMOTIONAL":      f"Emotional dimension capturing the intensity of {name.lower()} in affective responses.",
        "COMMUNICATION":  f"Communication skill reflecting {name.lower()} in verbal and non-verbal exchanges.",
        "SOCIAL":         f"Social competency indicating {name.lower()} in interpersonal interactions.",
        "CREATIVE":       f"Creative trait measuring the level of {name.lower()} in idea generation and expression.",
        "ETHICAL":        f"Ethical disposition reflecting {name.lower()} in moral decision-making.",
        "HEALTH":         f"Health/biological metric: {name.lower()} as measured clinically or behaviourally.",
        "MOTIVATIONAL":   f"Motivational driver capturing the strength of {name.lower()} as an internal force.",
        "LIFESTYLE":      f"Lifestyle factor measuring frequency or degree of {name.lower()} in daily life.",
        "LEADERSHIP":     f"Leadership quality reflecting {name.lower()} in guiding and influencing others.",
        "SPIRITUAL":      f"Spiritual metric measuring engagement with {name.lower()} practices or beliefs.",
        "PSYCHOLOGICAL":  f"Psychological construct assessing {name.lower()} as a stable mental characteristic.",
        "TECHNICAL":      f"Technical skill measuring proficiency in {name.lower()}.",
        "CULTURAL":       f"Cultural dimension capturing the degree of {name.lower()} in identity and values.",
        "SELF":           f"Self-concept measure reflecting {name.lower()} in relation to one's own identity.",
        "BEHAVIORAL":     f"Behavioural tendency measuring how often or strongly {name.lower()} manifests in actions.",
        "GENERAL":        f"General facet measuring the extent to which {name.lower()} is present or expressed.",
    }
    return templates.get(category, f"Measures the degree of {name.lower()}.")


def make_rubric(polarity: str) -> str:
    if polarity == "positive":
        return RUBRIC_POSITIVE
    if polarity == "negative":
        return RUBRIC_NEGATIVE
    return RUBRIC_NEUTRAL


def make_labels(name: str, polarity: str):
    if polarity == "positive":
        return f"Very low {name}", f"Very high {name}"
    if polarity == "negative":
        return f"Absence of {name}", f"Strong presence of {name}"
    return f"Minimal {name}", f"Maximal {name}"


def make_keywords(name: str, category: str, subcategory: str) -> str:
    words = set(re.findall(r"[a-zA-Z]+", name.lower()))
    words |= {category.lower(), subcategory.lower().replace(" ", "_")}
    # remove stop words
    stop = {"the","a","an","of","in","and","or","for","to","is","are","as","by","on","at","with","from"}
    words -= stop
    return ",".join(sorted(words))


def run():
    # Load raw CSV (single column)
    df_raw = pd.read_csv(RAW_PATH, header=None, names=["raw"])
    df_raw["raw"] = df_raw["raw"].astype(str).str.strip()

    records = []
    facet_id = 1
    for _, row in df_raw.iterrows():
        raw = row["raw"]
        scoreable = not is_header(raw)
        name = clean_name(raw)
        if not name:
            continue
        cat, sub = classify_category(name)
        polarity = get_polarity(name)
        low_label, high_label = make_labels(name, polarity)
        records.append({
            "facet_id":      facet_id,
            "facet_name":    name,
            "raw_name":      raw,
            "category":      cat,
            "subcategory":   sub,
            "description":   make_description(name, cat),
            "polarity":      polarity,
            "low_label":     low_label,
            "high_label":    high_label,
            "scoring_rubric": make_rubric(polarity),
            "keywords":      make_keywords(name, cat, sub),
            "is_scoreable":  scoreable,
        })
        facet_id += 1

    df = pd.DataFrame(records)
    df.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(df)} rows ({df['is_scoreable'].sum()} scoreable facets) → {OUT_PATH}")
    print(df["category"].value_counts().to_string())
    return df


if __name__ == "__main__":
    run()
