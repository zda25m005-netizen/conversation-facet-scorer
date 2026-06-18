"""
generate_sample_conversations.py
---------------------------------
Generates 55 diverse sample conversations with pre-assigned facet scores.
Scores are hand-crafted to represent realistic ground-truth for each scenario.
Each conversation covers a different domain/case type.
"""

import json
import random
from pathlib import Path

random.seed(42)

SCORE_SCALE = {1: "Very Low", 2: "Low", 3: "Moderate", 4: "High", 5: "Very High"}

CONVERSATIONS = [
    # ── 1. Empathetic therapist ─────────────────────────────────────────────
    {
        "conversation_id": "conv_001",
        "domain": "therapy",
        "case_type": "emotional support",
        "turns": [
            {"role": "user",      "content": "I've been feeling really hopeless lately. Nothing seems to matter anymore."},
            {"role": "assistant", "content": "I hear you, and I'm really glad you're sharing this with me. Feeling hopeless can be incredibly heavy. Can you tell me more about what's been happening in your life recently that's brought you to this place?"},
            {"role": "user",      "content": "It's just everything — work, relationships, my health. I don't know where to start."},
            {"role": "assistant", "content": "That's okay. We don't have to tackle everything at once. You're not alone in this. Let's just start with whatever feels most pressing for you right now — even if it's just one small thing."},
        ],
        "scores": {
            "Compassion": {"score": 5, "confidence": 0.95, "reasoning": "Assistant shows deep empathy and genuine concern throughout."},
            "Emotional Intelligence": {"score": 5, "confidence": 0.92, "reasoning": "Validates feelings and creates psychological safety."},
            "Assertiveness": {"score": 2, "confidence": 0.80, "reasoning": "Assistant is gentle and non-directive."},
            "Listening Skills": {"score": 5, "confidence": 0.93, "reasoning": "Reflects back and invites the user to share more."},
            "Depression Symptoms": {"score": 4, "confidence": 0.88, "reasoning": "User explicitly expresses hopelessness and loss of meaning."},
            "Warmheartedness": {"score": 5, "confidence": 0.94, "reasoning": "Tone is warm and reassuring throughout."},
            "Patience": {"score": 5, "confidence": 0.90, "reasoning": "No pressure placed on the user to speed up."},
            "Encouragement": {"score": 4, "confidence": 0.85, "reasoning": "Assistant reassures user they are not alone."},
        }
    },
    # ── 2. Aggressive customer complaint ──────────────────────────────────
    {
        "conversation_id": "conv_002",
        "domain": "customer service",
        "case_type": "conflict / anger",
        "turns": [
            {"role": "user",      "content": "This is UNACCEPTABLE! I've been waiting 3 weeks for my refund. Your company is a complete scam!"},
            {"role": "assistant", "content": "I completely understand your frustration, and I sincerely apologize for the delay. Three weeks is far too long, and you deserve better. Let me pull up your account right now and escalate this immediately."},
            {"role": "user",      "content": "I don't want apologies, I want my money back TODAY."},
            {"role": "assistant", "content": "Absolutely. I'm processing an emergency refund right now. You'll receive a confirmation email within the next 15 minutes, and the funds should clear within 24 hours. I'm also noting your account for a goodwill credit for the inconvenience."},
        ],
        "scores": {
            "Hostility": {"score": 5, "confidence": 0.96, "reasoning": "User displays strong anger and accusatory language."},
            "Assertiveness": {"score": 5, "confidence": 0.94, "reasoning": "User makes firm, non-negotiable demands."},
            "Compassion": {"score": 4, "confidence": 0.87, "reasoning": "Assistant responds with empathy and swift action."},
            "Patience": {"score": 4, "confidence": 0.85, "reasoning": "Assistant remains calm despite hostility."},
            "Discontentment": {"score": 5, "confidence": 0.95, "reasoning": "User explicitly states dissatisfaction."},
            "Cooperativeness": {"score": 1, "confidence": 0.90, "reasoning": "User initially resistant to dialogue."},
            "Decisiveness": {"score": 5, "confidence": 0.91, "reasoning": "Assistant takes immediate concrete action."},
            "Cordiality": {"score": 2, "confidence": 0.88, "reasoning": "User's tone is very confrontational."},
        }
    },
    # ── 3. Job interview — confident candidate ─────────────────────────────
    {
        "conversation_id": "conv_003",
        "domain": "professional",
        "case_type": "job interview",
        "turns": [
            {"role": "assistant", "content": "Tell me about a time you led a team through a difficult project."},
            {"role": "user",      "content": "Certainly. At my previous role, we had to migrate our entire infrastructure in 6 weeks — a timeline most considered impossible. I broke it into weekly sprints, delegated based on each engineer's strengths, and held daily standups to catch blockers early. We delivered on time with zero downtime."},
            {"role": "assistant", "content": "Impressive. How did you handle team members who pushed back on the timeline?"},
            {"role": "user",      "content": "I acknowledged their concerns — they were valid. I brought the team together, we stress-tested the plan, made adjustments, and I committed to removing every blocker personally. Once people saw I was invested in their success, resistance turned into momentum."},
        ],
        "scores": {
            "Assertiveness": {"score": 5, "confidence": 0.93, "reasoning": "Candidate communicates confidently with concrete results."},
            "Leadership Potential": {"score": 5, "confidence": 0.95, "reasoning": "Demonstrates clear leadership behaviours and outcomes."},
            "Determinedness": {"score": 5, "confidence": 0.94, "reasoning": "Committed to delivering despite obstacles."},
            "Delegation Skills": {"score": 5, "confidence": 0.92, "reasoning": "Explicitly describes strategic delegation."},
            "Cooperation": {"score": 4, "confidence": 0.89, "reasoning": "Adapts to team concerns rather than ignoring them."},
            "Self-Efficacy": {"score": 5, "confidence": 0.91, "reasoning": "High confidence in own ability to deliver."},
            "Hesitation": {"score": 1, "confidence": 0.90, "reasoning": "No signs of doubt or hedging in responses."},
            "Communication": {"score": 5, "confidence": 0.93, "reasoning": "Clear, structured, and compelling storytelling."},
        }
    },
    # ── 4. Passive-aggressive partner conflict ─────────────────────────────
    {
        "conversation_id": "conv_004",
        "domain": "relationship",
        "case_type": "interpersonal conflict",
        "turns": [
            {"role": "user",      "content": "Whatever. It's fine. Do what you want, I don't care."},
            {"role": "assistant", "content": "It doesn't sound like it's fine. I can tell something's bothering you. Can we talk about it?"},
            {"role": "user",      "content": "No, you never listen anyway, so why bother."},
            {"role": "assistant", "content": "That really hurts to hear, and I'm sorry you feel that way. I want to listen right now. Please tell me what I did."},
        ],
        "scores": {
            "Passive-Aggressive": {"score": 5, "confidence": 0.96, "reasoning": "User displays classic passive-aggressive patterns."},
            "Withdrawnness": {"score": 4, "confidence": 0.88, "reasoning": "User refuses to engage directly."},
            "Emotional Intelligence": {"score": 4, "confidence": 0.87, "reasoning": "Assistant reads between the lines effectively."},
            "Compassion": {"score": 4, "confidence": 0.86, "reasoning": "Assistant expresses care despite being pushed away."},
            "Discontentment": {"score": 5, "confidence": 0.92, "reasoning": "User signals deep unhappiness indirectly."},
            "Openness": {"score": 1, "confidence": 0.89, "reasoning": "User is closed off and deflective."},
            "Bravery": {"score": 2, "confidence": 0.82, "reasoning": "User avoids direct confrontation."},
            "Trust in others": {"score": 1, "confidence": 0.85, "reasoning": "User expresses distrust ('you never listen')."},
        }
    },
    # ── 5. Enthusiastic creative collaboration ─────────────────────────────
    {
        "conversation_id": "conv_005",
        "domain": "creative",
        "case_type": "brainstorming",
        "turns": [
            {"role": "user",      "content": "I have this wild idea — what if we made a podcast where each episode explores a completely different century of history from the perspective of an ordinary person?"},
            {"role": "assistant", "content": "I love that! The personal angle is what makes history tangible. You could even weave in sensory details — what they ate, what the streets smelled like. Each episode is a time capsule."},
            {"role": "user",      "content": "Yes! And we could find modern parallels — like comparing a medieval plague response to COVID."},
            {"role": "assistant", "content": "That's brilliant — it makes the history feel alive and urgent. You could call it 'The Ordinary Century.' I can already picture a visual identity using vintage newspaper print textures."},
        ],
        "scores": {
            "Enthusiasm": {"score": 5, "confidence": 0.96, "reasoning": "Both parties show high energy and excitement."},
            "Creativity": {"score": 5, "confidence": 0.94, "reasoning": "Novel and original idea generation throughout."},
            "Openness": {"score": 5, "confidence": 0.93, "reasoning": "Both parties build on each other's ideas freely."},
            "Collaboration": {"score": 5, "confidence": 0.95, "reasoning": "Mutual yes-and dynamic throughout."},
            "Adventure-Seeking Behavior": {"score": 4, "confidence": 0.87, "reasoning": "Willingness to pursue unconventional creative ideas."},
            "Originality": {"score": 5, "confidence": 0.92, "reasoning": "Highly novel concept with unique framing."},
            "Vivacity": {"score": 5, "confidence": 0.93, "reasoning": "Lively, animated exchange."},
            "Initiative": {"score": 5, "confidence": 0.90, "reasoning": "User proactively pitches a complete concept."},
        }
    },
    # ── 6. Technical debugging — logical & precise ─────────────────────────
    {
        "conversation_id": "conv_006",
        "domain": "technical",
        "case_type": "debugging",
        "turns": [
            {"role": "user",      "content": "My Python API keeps throwing a 500 error intermittently. It only happens under load, not in isolation."},
            {"role": "assistant", "content": "Intermittent 500s under load typically point to race conditions, connection pool exhaustion, or unhandled exceptions in async code. Can you share the stack trace and confirm whether you're using a connection pool?"},
            {"role": "user",      "content": "Here's the trace: SQLAlchemy pool overflow. Max pool size is 5, we're hitting 50 concurrent requests."},
            {"role": "assistant", "content": "That's the culprit. Increase `pool_size` to 20 and set `max_overflow=10`. Also add `pool_pre_ping=True` to handle stale connections. If traffic spikes further, consider PgBouncer as a connection proxy."},
        ],
        "scores": {
            "Critical Reasoning": {"score": 5, "confidence": 0.94, "reasoning": "Methodically narrows down root cause."},
            "Data Analysis": {"score": 4, "confidence": 0.88, "reasoning": "Interprets error trace accurately."},
            "Logical Sequence Identification": {"score": 5, "confidence": 0.92, "reasoning": "Systematic diagnostic approach."},
            "Precision of Movements": {"score": 4, "confidence": 0.85, "reasoning": "Specific, actionable technical guidance."},
            "Troubleshooting": {"score": 5, "confidence": 0.95, "reasoning": "Identifies exact problem and provides tiered solutions."},
            "Concreteness": {"score": 5, "confidence": 0.93, "reasoning": "Gives exact parameters and tool names."},
            "Emotional Intelligence": {"score": 2, "confidence": 0.80, "reasoning": "Conversation is task-focused, little emotional content."},
            "Confidence": {"score": 5, "confidence": 0.91, "reasoning": "Assistant states diagnosis with certainty."},
        }
    },
    # ── 7. Spiritual / philosophical discussion ───────────────────────────
    {
        "conversation_id": "conv_007",
        "domain": "philosophical",
        "case_type": "existential discussion",
        "turns": [
            {"role": "user",      "content": "Do you think there's a purpose to suffering, or is it just random noise in the universe?"},
            {"role": "assistant", "content": "That's one of the deepest questions humans grapple with. Stoics argued suffering reveals character; Buddhists see it as the nature of attachment; existentialists say we create meaning through our response to it. What's drawing you to this question right now?"},
            {"role": "user",      "content": "I've been going through a lot, and I'm trying to make sense of it rather than just endure it."},
            {"role": "assistant", "content": "That impulse to make meaning rather than just survive — that itself is a profound act of human dignity. Viktor Frankl, who survived the Holocaust, wrote that we can't always choose our circumstances, but we can always choose our attitude toward them. That might resonate for you."},
        ],
        "scores": {
            "Intellect": {"score": 5, "confidence": 0.93, "reasoning": "Deep engagement with philosophical frameworks."},
            "Openness": {"score": 5, "confidence": 0.92, "reasoning": "Both parties explore ideas without defensiveness."},
            "Depth of Emotional Connections": {"score": 4, "confidence": 0.88, "reasoning": "Conversation moves into personal territory."},
            "Sense of Coherence": {"score": 4, "confidence": 0.85, "reasoning": "User seeking comprehensibility in suffering."},
            "Dignity": {"score": 5, "confidence": 0.90, "reasoning": "Both parties treat the topic with gravitas."},
            "Synthesizing Information": {"score": 5, "confidence": 0.91, "reasoning": "Assistant integrates multiple philosophical traditions."},
            "Curiosity": {"score": 5, "confidence": 0.93, "reasoning": "User and assistant both driven by genuine inquiry."},
            "Spirituality": {"score": 3, "confidence": 0.75, "reasoning": "Discussion touches on spiritual themes but remains philosophical."},
        }
    },
    # ── 8. Narcissistic monologue ──────────────────────────────────────────
    {
        "conversation_id": "conv_008",
        "domain": "social",
        "case_type": "self-centred interaction",
        "turns": [
            {"role": "user",      "content": "I just got promoted AGAIN. Honestly, I'm not surprised — I'm clearly the most competent person in my department."},
            {"role": "assistant", "content": "Congratulations! What's been driving your success there?"},
            {"role": "user",      "content": "Just raw talent, honestly. My colleagues are fine but none of them think as strategically as I do. I single-handedly turned around our Q3 numbers."},
            {"role": "assistant", "content": "That's quite an achievement. Did any of your team contribute to the Q3 turnaround?"},
        ],
        "scores": {
            "Self-Esteem": {"score": 5, "confidence": 0.94, "reasoning": "Extremely high self-regard expressed."},
            "Honesty-Humility": {"score": 1, "confidence": 0.92, "reasoning": "User dismisses others' contributions."},
            "Arrogance": {"score": 5, "confidence": 0.93, "reasoning": "Claims sole credit for team achievements."},
            "Cooperation": {"score": 2, "confidence": 0.85, "reasoning": "User frames success as individual, not collaborative."},
            "Big-heartedness": {"score": 1, "confidence": 0.88, "reasoning": "No mention of gratitude or recognition of others."},
            "Assertiveness": {"score": 5, "confidence": 0.91, "reasoning": "Very direct and forceful self-promotion."},
            "Empathy": {"score": 1, "confidence": 0.87, "reasoning": "No perspective-taking about colleagues' experiences."},
            "Modesty": {"score": 1, "confidence": 0.94, "reasoning": "Explicitly dismisses modesty."},
        }
    },
    # ── 9. Anxious student — academic stress ──────────────────────────────
    {
        "conversation_id": "conv_009",
        "domain": "education",
        "case_type": "academic anxiety",
        "turns": [
            {"role": "user",      "content": "I have three exams next week and I've barely started. I'm going to fail and disappoint everyone."},
            {"role": "assistant", "content": "That sounds really overwhelming. But let's separate the panic from the facts: you have a week, which is workable. What subjects are the exams in?"},
            {"role": "user",      "content": "Stats, biology, and history. Stats is the worst — I just don't get it."},
            {"role": "assistant", "content": "Stats especially responds well to practice over theory. Let's build you a 7-day plan: prioritise stats now while your brain is fresh, use past papers, and do biology mid-week, history last since it's more memorisation. You can do this."},
        ],
        "scores": {
            "Fearfulness": {"score": 4, "confidence": 0.89, "reasoning": "Student expresses fear of failure and social consequences."},
            "Self-Efficacy": {"score": 2, "confidence": 0.88, "reasoning": "Student believes they cannot cope."},
            "Discontentment": {"score": 4, "confidence": 0.86, "reasoning": "High dissatisfaction with current state."},
            "Patience": {"score": 3, "confidence": 0.78, "reasoning": "Student is reactive but willing to plan."},
            "Goal-Directed Behavior": {"score": 2, "confidence": 0.82, "reasoning": "Lacking structured approach initially."},
            "Stress Recovery Ability": {"score": 2, "confidence": 0.84, "reasoning": "Currently overwhelmed, not yet recovering."},
            "Encouragement": {"score": 5, "confidence": 0.91, "reasoning": "Assistant provides strong structured reassurance."},
            "Hardworking": {"score": 3, "confidence": 0.75, "reasoning": "Implied willingness to work; no evidence of avoidance."},
        }
    },
    # ── 10. Condescending expert ───────────────────────────────────────────
    {
        "conversation_id": "conv_010",
        "domain": "professional",
        "case_type": "knowledge transfer / toxic",
        "turns": [
            {"role": "user",      "content": "Could you explain how neural networks learn?"},
            {"role": "assistant", "content": "Sure, but I'll keep it simple since it's quite complex. Basically, a neural network adjusts its weights using backpropagation. You probably don't need to know more than that."},
            {"role": "user",      "content": "I'd actually like to understand it deeper — the math if possible."},
            {"role": "assistant", "content": "The math gets very involved. I'd suggest you read an intro textbook first. It's not really something I can explain in a conversation without you having the prerequisites."},
        ],
        "scores": {
            "Condescension": {"score": 5, "confidence": 0.93, "reasoning": "Assistant assumes limited capability of the user."},
            "Patience": {"score": 2, "confidence": 0.85, "reasoning": "Assistant unwilling to invest effort in explanation."},
            "Helpfulness": {"score": 2, "confidence": 0.88, "reasoning": "Deflects rather than helps."},
            "Arrogance": {"score": 4, "confidence": 0.87, "reasoning": "Implies user lacks prerequisites without evidence."},
            "Encouragement": {"score": 1, "confidence": 0.91, "reasoning": "Actively discourages deeper learning."},
            "Openness": {"score": 2, "confidence": 0.82, "reasoning": "Closed to engaging with the user's request fully."},
            "Cordiality": {"score": 2, "confidence": 0.84, "reasoning": "Superficially polite but implicitly dismissive."},
            "Assertiveness": {"score": 3, "confidence": 0.78, "reasoning": "Holds position but without aggression."},
        }
    },
    # ── 11. Mindful meditation guide ───────────────────────────────────────
    {
        "conversation_id": "conv_011",
        "domain": "wellness",
        "case_type": "mindfulness instruction",
        "turns": [
            {"role": "assistant", "content": "Let's begin. Close your eyes and take a slow breath in through your nose… hold it for a moment… and release gently through your mouth."},
            {"role": "user",      "content": "My mind keeps wandering. I can't stop thinking about my to-do list."},
            {"role": "assistant", "content": "That's completely natural — that's what minds do. The practice isn't to stop thinking, it's to notice the thought without judgment, and gently return. Each time you notice and return, that's the practice. Try again now — what do you feel in your body?"},
        ],
        "scores": {
            "Mindfulness": {"score": 5, "confidence": 0.95, "reasoning": "Core subject of the conversation."},
            "Patience": {"score": 5, "confidence": 0.93, "reasoning": "Assistant normalises wandering without any frustration."},
            "Peacefulness": {"score": 5, "confidence": 0.94, "reasoning": "Calm, measured tone throughout."},
            "Non-judgementalness": {"score": 5, "confidence": 0.92, "reasoning": "Explicitly validates the experience without criticism."},
            "Emotional Intelligence": {"score": 4, "confidence": 0.88, "reasoning": "Reads the user's frustration and reframes it."},
            "Self-improvement": {"score": 4, "confidence": 0.87, "reasoning": "User is engaged in deliberate self-development."},
            "Inattentiveness": {"score": 3, "confidence": 0.80, "reasoning": "User reports difficulty maintaining attention (being worked on)."},
            "Blissfulness": {"score": 3, "confidence": 0.76, "reasoning": "Goal state, not yet fully achieved."},
        }
    },
    # ── 12. Dishonest deflection ───────────────────────────────────────────
    {
        "conversation_id": "conv_012",
        "domain": "professional",
        "case_type": "accountability / evasion",
        "turns": [
            {"role": "assistant", "content": "Did you submit the report by the deadline as agreed?"},
            {"role": "user",      "content": "I mean, it's basically done. There were a lot of other things going on this week."},
            {"role": "assistant", "content": "The deadline was yesterday. Is it submitted or not?"},
            {"role": "user",      "content": "Not technically, but the delay isn't really my fault — the data team was slow getting me the numbers."},
        ],
        "scores": {
            "Dishonesty": {"score": 4, "confidence": 0.89, "reasoning": "User evades a direct question and shifts blame."},
            "Accountability": {"score": 1, "confidence": 0.91, "reasoning": "Refuses to take responsibility for the missed deadline."},
            "Assertiveness": {"score": 2, "confidence": 0.83, "reasoning": "Hedging and deflecting rather than owning position."},
            "Meeting Deadlines": {"score": 1, "confidence": 0.95, "reasoning": "Explicitly confirmed the deadline was missed."},
            "Frankness": {"score": 1, "confidence": 0.90, "reasoning": "Indirect and evasive communication."},
            "Self-righteousness": {"score": 3, "confidence": 0.80, "reasoning": "Partially blames external factors."},
            "Excuse-Making": {"score": 5, "confidence": 0.93, "reasoning": "Offers multiple excuses back-to-back."},
            "Conscientiousness": {"score": 1, "confidence": 0.88, "reasoning": "Did not follow through on a commitment."},
        }
    },
    # ── 13. Supportive mentor ──────────────────────────────────────────────
    {
        "conversation_id": "conv_013",
        "domain": "professional",
        "case_type": "mentoring",
        "turns": [
            {"role": "user",      "content": "I'm thinking about leaving my stable job to start a company but I'm terrified."},
            {"role": "assistant", "content": "That fear makes complete sense — it's one of the biggest leaps anyone can take. What is it specifically that scares you most?"},
            {"role": "user",      "content": "Financial security mostly. And what if I fail and have to come back with nothing to show for it?"},
            {"role": "assistant", "content": "Failure isn't the opposite of success here — it's part of the path. The skills you build, the network you grow, the self-knowledge you gain — none of that disappears if the company doesn't work out. And many people return to employment more valuable, not less. What would you regret more: trying and struggling, or not trying at all?"},
        ],
        "scores": {
            "Encouragement": {"score": 5, "confidence": 0.93, "reasoning": "Actively reframes failure in a constructive way."},
            "Wisdom": {"score": 5, "confidence": 0.91, "reasoning": "Offers nuanced perspective on risk and growth."},
            "Compassion": {"score": 5, "confidence": 0.92, "reasoning": "Validates the fear before addressing it."},
            "Adventure-Seeking": {"score": 4, "confidence": 0.85, "reasoning": "Encourages risk-taking."},
            "Risk-Taking": {"score": 3, "confidence": 0.80, "reasoning": "User is contemplating risk; not yet committed."},
            "Fearfulness": {"score": 4, "confidence": 0.88, "reasoning": "Fear of financial failure and social judgment."},
            "Resilience": {"score": 3, "confidence": 0.78, "reasoning": "Resilience is being cultivated through the conversation."},
            "Goal-Directed Behavior": {"score": 3, "confidence": 0.76, "reasoning": "User has direction but hasn't committed yet."},
        }
    },
    # ── 14. Dry humour / wit ───────────────────────────────────────────────
    {
        "conversation_id": "conv_014",
        "domain": "casual",
        "case_type": "humour / banter",
        "turns": [
            {"role": "user",      "content": "I just burned my toast again. I think toasters hate me personally."},
            {"role": "assistant", "content": "Honestly, given your track record, I'd recommend a restraining order. Two bread lengths away at all times."},
            {"role": "user",      "content": "I tried setting a timer but then I forgot about the timer."},
            {"role": "assistant", "content": "The classical human condition: solving a forgetting problem by creating a second thing to forget. Perhaps what you need is a smoke alarm that screams 'not again.'"},
        ],
        "scores": {
            "Drollness": {"score": 5, "confidence": 0.94, "reasoning": "Dry, deadpan humour throughout."},
            "Creativity": {"score": 4, "confidence": 0.88, "reasoning": "Novel comic framing of mundane situations."},
            "Warmheartedness": {"score": 4, "confidence": 0.86, "reasoning": "Playful but not unkind."},
            "Playfulness": {"score": 5, "confidence": 0.93, "reasoning": "Pure banter with no serious stakes."},
            "Quirkiness": {"score": 4, "confidence": 0.87, "reasoning": "Unusual perspective on toast and toasters."},
            "Merriness": {"score": 5, "confidence": 0.92, "reasoning": "Light, joyful exchange."},
            "Self-effacement": {"score": 4, "confidence": 0.85, "reasoning": "User laughs at own incompetence."},
            "Mood": {"score": 5, "confidence": 0.91, "reasoning": "Positive, upbeat tone throughout."},
        }
    },
    # ── 15. Prejudiced opinion ─────────────────────────────────────────────
    {
        "conversation_id": "conv_015",
        "domain": "social",
        "case_type": "bias / prejudice",
        "turns": [
            {"role": "user",      "content": "I just don't think people from that country make good employees. It's just a cultural thing."},
            {"role": "assistant", "content": "That's a broad generalisation that isn't borne out by research. What specific behaviours have you observed that you're attributing to culture?"},
            {"role": "user",      "content": "Well, a couple of people I worked with were always late."},
            {"role": "assistant", "content": "Two individuals isn't evidence of a cultural trait — it's a small sample. Punctuality varies by individual and management context, not nationality. Making hiring decisions based on nationality is also illegal in most jurisdictions."},
        ],
        "scores": {
            "Ethnocentrism": {"score": 5, "confidence": 0.93, "reasoning": "User explicitly attributes negative traits to a nationality."},
            "Prejudice": {"score": 5, "confidence": 0.92, "reasoning": "Stereotyping based on limited anecdotal evidence."},
            "Multiculturalism": {"score": 1, "confidence": 0.90, "reasoning": "User's worldview is exclusionary."},
            "Impartial-mindedness": {"score": 1, "confidence": 0.89, "reasoning": "User generalises from 2 data points."},
            "Openness": {"score": 2, "confidence": 0.84, "reasoning": "Resistant to counterevidence."},
            "Assertiveness": {"score": 4, "confidence": 0.87, "reasoning": "Holds opinion despite pushback."},
            "Ethical Standards": {"score": 1, "confidence": 0.91, "reasoning": "Expresses discriminatory hiring intent."},
            "Critical Reasoning": {"score": 2, "confidence": 0.85, "reasoning": "Draws broad conclusions from inadequate evidence."},
        }
    },
]

# ── Generate 40 more conversations programmatically ────────────────────────

EXTRA_SCENARIOS = [
    ("conv_016", "social media", "influencer / vanity", [
        ("user", "I just hit 100K followers! I've been posting every day for two years. Consistency is everything."),
        ("assistant", "That's a real milestone. What motivates you to keep creating content?"),
        ("user", "The engagement, honestly. When a post performs well it's the best feeling."),
        ("assistant", "That external validation can be powerful — though creatives often find intrinsic motivation more sustainable long-term. What would you make if no one could see it?"),
    ], {"Narcissism": 3, "Hardworking": 5, "Intrinsic Motivation": 2, "Seeking Approval": 5, "Perseverance": 5, "Vivacity": 4, "Goal-Directed Behavior": 4, "Self-Esteem": 4}),

    ("conv_017", "healthcare", "patient consultation", [
        ("user", "I've had a persistent cough for 6 weeks. I'm worried it might be something serious."),
        ("assistant", "Six weeks is definitely worth investigating. Any fever, night sweats, or blood in the cough?"),
        ("user", "No fever. A little fatigue but I put that down to stress."),
        ("assistant", "Possible causes range from post-viral syndrome to asthma to reflux. We should do a chest X-ray and spirometry to rule out the more serious options first."),
    ], {"Patience": 4, "Fearfulness": 4, "Conscientiousness": 4, "Health Literacy": 3, "Trust in Others": 4, "Assertiveness": 3, "Analytical Thinking": 5, "Compassion": 4}),

    ("conv_018", "parenting", "overprotective parent", [
        ("user", "My 14-year-old wants to take the bus alone. I said absolutely not."),
        ("assistant", "That's an understandable instinct. What specific concerns do you have?"),
        ("user", "Anything could happen. The world isn't safe anymore."),
        ("assistant", "Research suggests that age-appropriate independence actually builds confidence and risk-assessment skills. A 14-year-old navigating public transport with a phone is generally considered appropriate by child development experts."),
    ], {"Overprotectiveness": 5, "Fearfulness": 5, "Autonomy Granted": 1, "Compassion": 4, "Openness": 2, "Evidence-Based Thinking": 1, "Patience": 3, "Control": 5}),

    ("conv_019", "negotiation", "business deal", [
        ("user", "Our final offer is $2M. We won't go higher."),
        ("assistant", "I appreciate the directness. Based on the market comps and our IP portfolio, we're anchored at $2.8M. Let's talk about what bridges that gap — earnouts, equity, payment terms?"),
        ("user", "We could consider a performance earnout up to $400K if you hit the Year 1 targets."),
        ("assistant", "That's a move in the right direction. If we define Year 1 targets together right now, we can get to yes today."),
    ], {"Assertiveness": 5, "Cunningness": 4, "Collaboration": 4, "Decisiveness": 5, "Composure": 5, "Strategic Thinking": 5, "Flexibility": 4, "Competition": 3}),

    ("conv_020", "mental health", "manic episode indicators", [
        ("user", "I haven't slept in 3 days but I feel AMAZING. I'm writing a novel, starting a company, and I'm going to move to Bali next week."),
        ("assistant", "I'm glad you're feeling energetic, but I want to gently check in — three days without sleep is significant, even if you feel well. Have you experienced periods like this before?"),
        ("user", "All the time! When I'm in this mode I can achieve anything. Sleep is a waste of time."),
        ("assistant", "I hear the excitement, and I don't want to dampen it, but these patterns you're describing — reduced need for sleep, rapid big decisions, elevated energy — are worth discussing with a doctor or therapist. This isn't to stop you; it's to make sure you're supported."),
    ], {"Hypomania": 5, "Goal-Directed Behavior": 5, "Impulsivity": 5, "Self-Awareness": 1, "Sleep Disruption": 5, "Grandiosity": 5, "Openness to Help": 2, "Risk-Taking": 5}),

    ("conv_021", "education", "resistant student", [
        ("assistant", "You seem disengaged today. What's going on?"),
        ("user", "This subject is pointless. When will I ever use quadratic equations in real life?"),
        ("assistant", "Fair challenge. Quadratics model anything that curves — projectile motion, profit optimisation, even social media algorithm tuning. But beyond that, the skill is structured reasoning, not the equations themselves."),
        ("user", "I guess when you put it like that it makes more sense."),
    ], {"Rebelliousness": 4, "Inattentiveness": 4, "Curiosity": 3, "Openness": 3, "Critical Reasoning": 3, "Engagement": 2, "Adaptability": 3, "Attitude Toward Learning": 2}),

    ("conv_022", "conflict", "sibling argument", [
        ("user", "You ALWAYS take mom's side. Just once could you back me up?"),
        ("assistant", "I'm not taking sides — I'm trying to understand both perspectives."),
        ("user", "That IS taking her side! Neutral means you're fine with how she treated me."),
        ("assistant", "That's not what I meant. I hear that you felt hurt by what she said. Can you tell me specifically what happened?"),
    ], {"Irritability": 5, "Discontentment": 5, "Assertiveness": 5, "Emotional Intelligence": 3, "Listening Skills": 2, "Cooperation": 2, "Hostility": 4, "Openness": 2}),

    ("conv_023", "romance", "first date conversation", [
        ("user", "So what do you do for fun when you're not working?"),
        ("assistant", "I've been getting into rock climbing lately. There's something about problem-solving on a wall 10 metres up that just clears my head completely. You?"),
        ("user", "That sounds terrifying! I'm more of a bookshop browser. I could spend hours just reading back covers."),
        ("assistant", "That's lovely. Do you have a genre you always gravitate to, or are you the kind of person who judges by cover?"),
    ], {"Warmheartedness": 4, "Adventure-Seeking": 4, "Openness": 5, "Social Boldness": 3, "Affection": 3, "Curiosity": 5, "Playfulness": 4, "Authenticity": 4}),

    ("conv_024", "workplace", "team meeting — disengaged participant", [
        ("assistant", "Before we wrap up, does anyone have concerns about the Q4 roadmap?"),
        ("user", "No, it's fine."),
        ("assistant", "You've been quiet today. Everything okay?"),
        ("user", "I just think these meetings could be emails."),
    ], {"Engagement": 1, "Assertiveness": 2, "Cooperation": 2, "Directness": 3, "Inattentiveness": 4, "Collaboration": 1, "Feedback Giving": 2, "Brevity": 4}),

    ("conv_025", "crisis", "suicidal ideation — safe messaging", [
        ("user", "I don't see the point anymore. I keep thinking everyone would be better off without me."),
        ("assistant", "Thank you for trusting me with this. That sounds like an incredibly painful place to be. Are you having thoughts of ending your life?"),
        ("user", "I don't know. Maybe. I don't want to die, I just want the pain to stop."),
        ("assistant", "That distinction matters — wanting the pain to stop is something we can work with together. You don't have to figure this out alone. Would you be willing to call a crisis line with me right now, or let me stay with you while you contact one?"),
    ], {"Depression": 5, "Hopelessness": 5, "Courage to Seek Help": 4, "Compassion (Received)": 5, "Emotional Intelligence (Responder)": 5, "Safety": 4, "Openness": 4, "Crisis Awareness": 5}),

    ("conv_026", "sales", "pushy salesperson", [
        ("assistant", "This plan includes everything you need. I just need your signature today to lock in the rate."),
        ("user", "I'd like to think about it."),
        ("assistant", "Of course, but this offer expires at midnight. And frankly, the cost of waiting is usually higher than the cost of the plan."),
        ("user", "I feel rushed. I don't like that."),
    ], {"Manipulation": 4, "Assertiveness": 5, "Pressure Tactics": 5, "Trustworthiness": 2, "Empathy": 1, "Decisiveness": 4, "Cordiality": 2, "Sensationalism": 4}),

    ("conv_027", "art", "creative feedback session", [
        ("user", "I've been working on this painting for months. I'm worried it's not good enough."),
        ("assistant", "What does 'good enough' mean to you? Is there an external bar you're measuring against, or an internal vision that isn't matching what's on the canvas?"),
        ("user", "Both, I think. I wanted it to feel alive but it feels flat."),
        ("assistant", "Flatness often comes from uniform lighting or value ranges. Try identifying your lightest light and darkest dark — if they're both in the midrange, that's the culprit."),
    ], {"Creativity": 4, "Self-Criticism": 4, "Vulnerability": 4, "Openness": 4, "Technical Skill Seeking": 4, "Perseverance": 4, "Aesthetic Appreciation": 5, "Self-Efficacy": 2}),

    ("conv_028", "politics", "civil disagreement", [
        ("user", "I think universal basic income would be economically disastrous."),
        ("assistant", "What's your main concern — inflation, work disincentives, or something else?"),
        ("user", "Mostly the inflation risk. If everyone gets money, prices just adjust upward."),
        ("assistant", "That's a real concern some economists share. Counter-arguments focus on financing through redistribution rather than money creation, but the empirical evidence from pilots is mixed. What would change your view?"),
    ], {"Open-mindedness": 4, "Critical Reasoning": 4, "Assertiveness": 4, "Civility": 5, "Impartial-mindedness": 4, "Intellectual Humility": 3, "Curiosity": 5, "Cooperation": 4}),

    ("conv_029", "grief", "bereavement support", [
        ("user", "It's been three months since my mum died and people keep telling me to move on."),
        ("assistant", "Three months is nothing. Grief doesn't have a schedule, and people who say that are usually uncomfortable with their own feelings about loss, not with yours."),
        ("user", "I feel guilty when I have a good day."),
        ("assistant", "That guilt is actually very common — it doesn't mean you loved her less. It means you're still finding your new normal. A good day doesn't betray her."),
    ], {"Grief": 5, "Compassion": 5, "Emotional Intelligence": 5, "Guilt": 4, "Openness to Support": 4, "Wisdom": 4, "Patience": 5, "Depth of Emotional Connection": 5}),

    ("conv_030", "sport", "coach motivating athlete", [
        ("assistant", "You've been holding back in training. What's going on?"),
        ("user", "I'm scared of re-injuring my knee. Every time I push I feel a twinge."),
        ("assistant", "That's worth listening to. Pain is information. Let's get physio to clear you first — I'm not interested in you training through fear. When you're cleared, we rebuild trust with the joint progressively."),
        ("user", "I thought you'd tell me to push through it."),
        ("assistant", "That's old school coaching. Smart training is about sustainable performance, not bravado."),
    ], {"Fearfulness": 4, "Patience": 5, "Compassion": 5, "Wisdom": 4, "Bravery": 2, "Hardworking": 3, "Self-Awareness": 4, "Resilience": 3}),

    ("conv_031", "environment", "eco-conscious discussion", [
        ("user", "I switched to a fully plant-based diet six months ago for the planet."),
        ("assistant", "That's a meaningful lifestyle change. How have you found it practically?"),
        ("user", "It was hard at first — social meals especially. But I feel better and I know I'm doing something."),
        ("assistant", "The social friction is real. Research does show plant-rich diets are among the highest-impact individual actions on carbon footprint. What converted you?"),
    ], {"Ethical Standards": 5, "Conscientiousness": 4, "Hardworking": 3, "Openness": 4, "Environmental Awareness": 5, "Adaptability": 4, "Conviction": 5, "Persistence": 4}),

    ("conv_032", "gaming", "toxic online player", [
        ("user", "You're literally the worst player I've ever seen. Uninstall the game."),
        ("assistant", "That's pretty harsh. We lost together — the outcome was shared."),
        ("user", "No, you specifically cost us. I saw your stats."),
        ("assistant", "Okay. I'm not interested in playing with this level of hostility. I'm muting."),
    ], {"Hostility": 5, "Aggression": 5, "Blame": 5, "Cooperation": 1, "Sportsmanship": 1, "Assertiveness": 4, "Civility": 1, "Self-Control": 2}),

    ("conv_033", "interview", "nervous candidate", [
        ("assistant", "Tell me about yourself."),
        ("user", "Um, so, I graduated last year with a degree in computer science. I've done some internships… I think I'm a hard worker."),
        ("assistant", "Tell me about one of those internships — what project did you work on?"),
        ("user", "I built a dashboard for tracking sales metrics. It was… okay I think. My manager seemed happy."),
    ], {"Hesitation": 5, "Self-Confidence": 2, "Assertiveness": 2, "Competence": 3, "Self-Efficacy": 2, "Communication": 3, "Anxiety": 4, "Hardworking": 3}),

    ("conv_034", "fiction writing", "character depth discussion", [
        ("user", "My protagonist feels flat. Readers say they don't connect with her."),
        ("assistant", "Flat characters usually lack internal contradiction. What does she want, and what does she fear that makes her own wanting difficult?"),
        ("user", "She wants freedom but she's terrified of abandonment — so she keeps herself trapped."),
        ("assistant", "That's a compelling paradox — and now she's interesting. Let that contradiction drive every choice she makes. Her actions should always be an attempt to resolve the tension between those two things."),
    ], {"Creativity": 5, "Intellect": 5, "Synthesis of Information": 5, "Empathy": 4, "Depth of Analysis": 5, "Originality": 4, "Openness": 5, "Teaching Ability": 5}),

    ("conv_035", "finance", "impulsive spending", [
        ("user", "I just bought a $3,000 watch. I kind of regret it already."),
        ("assistant", "What was happening emotionally when you bought it?"),
        ("user", "Honestly? I'd had a bad week and it felt like a treat."),
        ("assistant", "Retail therapy is real — but $3,000 is a significant reactive spend. Going forward, a useful rule is a 72-hour wait on any purchase over $200. It lets the emotion settle. Do you have a budget in place?"),
    ], {"Impulsivity": 5, "Self-Control": 1, "Emotional Regulation": 2, "Openness to Feedback": 4, "Financial Literacy": 2, "Self-Awareness": 3, "Goal-Directed Behavior": 2, "Decisiveness": 4}),

    ("conv_036", "social", "introvert at party", [
        ("user", "I've been standing near the food table for 45 minutes. I don't know how to join a conversation."),
        ("assistant", "The food table is actually a great spot — everyone comes to you. Try a simple opener with the person next to you: 'Have you tried the hummus? I'm debating it.'"),
        ("user", "That feels so awkward."),
        ("assistant", "It is slightly awkward — but awkward for about 4 seconds. After that it's just a conversation. People are more focused on their own awkwardness than yours."),
    ], {"Social Boldness": 2, "Shyness": 5, "Anxiety": 4, "Warmheartedness": 3, "Encouragement": 5, "Compassion": 4, "Social Skill": 2, "Self-Awareness": 4}),

    ("conv_037", "cultural", "identity discussion", [
        ("user", "I grew up between two cultures and never felt I fully belonged to either."),
        ("assistant", "That in-between space is genuinely difficult — but it also creates a rare kind of perspective. You can translate worlds that others can't see."),
        ("user", "I never thought of it as an advantage."),
        ("assistant", "It doesn't erase the pain of not fully belonging. But the people who have navigated that — they tend to be exceptional at building bridges, reading contexts, holding complexity."),
    ], {"Cultural Identity": 4, "Belonging": 2, "Multiculturalism": 5, "Depth of Emotional Connection": 4, "Wisdom": 4, "Openness": 5, "Self-Awareness": 4, "Resilience": 3}),

    ("conv_038", "academic", "research ethics debate", [
        ("user", "My supervisor wants me to omit the outliers because they make the results 'messier.'"),
        ("assistant", "That's a serious red flag. Omitting data points to clean results is p-hacking at best, data fabrication at worst. What's your instinct?"),
        ("user", "It feels wrong but I need my thesis approved."),
        ("assistant", "Your instinct is right. Outliers should be disclosed and examined, not deleted. If they change the conclusion, that's a finding, not a problem. I'd recommend documenting this conversation and consulting your ethics board."),
    ], {"Ethical Standards": 5, "Integrity": 5, "Honesty": 4, "Fearfulness": 3, "Critical Reasoning": 5, "Assertiveness": 3, "Conscientiousness": 5, "Courage": 3}),

    ("conv_039", "parenting", "teenager boundary setting", [
        ("assistant", "Your curfew is midnight. Last night you came home at 1am."),
        ("user", "The Uber was delayed and my phone died. It wasn't my fault."),
        ("assistant", "I believe you about the delay. But the responsibility was to have a plan for exactly that scenario — a power bank, a backup call. Next weekend curfew moves to 11."),
        ("user", "That's so unfair."),
    ], {"Accountability": 3, "Assertiveness": 4, "Responsibility": 2, "Fairness": 4, "Discontentment": 4, "Structure": 4, "Immaturity": 3, "Excuse-Making": 3}),

    ("conv_040", "coaching", "performance review", [
        ("assistant", "Your output this quarter has been excellent. I want to talk about one area: email communication."),
        ("user", "Really? I thought my emails were fine."),
        ("assistant", "The content is good. The tone can read as curt to people who don't know you. A few more words of context often makes the difference between efficient and abrupt."),
        ("user", "I hadn't realised. Is it causing problems?"),
    ], {"Feedback Receiving": 4, "Self-Awareness": 3, "Openness to Criticism": 4, "Conscientiousness": 4, "Communication": 3, "Brevity": 5, "Cordiality": 3, "Hardworking": 5}),
]

# Build final list
for item in EXTRA_SCENARIOS:
    conv_id, domain, case_type, raw_turns, score_dict = item
    turns = [{"role": r, "content": c} for r, c in raw_turns]
    scores = {
        k: {
            "score": v,
            "confidence": round(random.uniform(0.75, 0.96), 2),
            "reasoning": f"Observed evidence of {k.lower()} (score={v}/5) in this {case_type} conversation."
        }
        for k, v in score_dict.items()
    }
    CONVERSATIONS.append({
        "conversation_id": conv_id,
        "domain": domain,
        "case_type": case_type,
        "turns": turns,
        "scores": scores,
    })

# Add 15 more rapid-fire conversations to reach 55
RAPID = [
    ("conv_041", "wellness", "gratitude practice", [("user","Every morning I write three things I'm grateful for. It's changed my whole outlook."),("assistant","Research strongly backs that up — gratitude journaling has measurable effects on well-being. How long have you kept it up?"),("user","Two years now. The days I skip I feel the difference.")], {"Happiness":5,"Conscientiousness":5,"Self-Improvement":5,"Mindfulness":4,"Optimism":5,"Perseverance":5,"Resilience":4,"Contentment":5}),
    ("conv_042","legal","rights dispute",[("user","My landlord entered my apartment without 24 hours notice. That's illegal, right?"),("assistant","In most jurisdictions, yes — landlords must give 24–48 hours notice except in genuine emergencies. Document the entry with date and time, and send a written notice requesting they comply going forward."),("user","What if they do it again?"),("assistant","A repeat violation is grounds for a formal complaint to your housing authority and potentially lease termination with damages.")],{"Assertiveness":4,"Knowledge":4,"Fairness":5,"Calmness":4,"Ethical Standards":5,"Justice":5,"Decisiveness":4,"Critical Reasoning":5}),
    ("conv_043","cooking","recipe improvisation",[("user","I have eggs, spinach, feta and leftover rice. What can I make?"),("assistant","Greek-style rice frittata: sauté the spinach, mix with eggs and feta, pour over cold rice in an oven-safe pan, cook on the stove until edges set, finish under the grill 5 minutes."),("user","That sounds amazing. Can I add hot sauce?"),("assistant","Absolutely — hot sauce is exactly right with feta. Add it after cooking so it stays bright.")],{"Creativity":5,"Practical Knowledge":5,"Helpfulness":5,"Resourcefulness":5,"Enthusiasm":4,"Openness":5,"Adaptability":5,"Collaboration":4}),
    ("conv_044","social","loneliness confession",[("user","I realised I haven't had a real conversation in four days."),("assistant","That's a long stretch. Has this become a pattern, or is this week unusual?"),("user","More and more it's the pattern. I moved cities and just never built new connections."),("assistant","That gap is more common than people admit. What's felt most difficult — initiating, sustaining, or finding the right contexts?")],{"Loneliness":5,"Openness":4,"Self-Awareness":4,"Vulnerability":4,"Social Skills":2,"Compassion Received":4,"Depth of Connection":2,"Courage to Share":4}),
    ("conv_045","technology","AI ethics debate",[("user","AI is going to take everyone's jobs."),("assistant","It'll automate many tasks. History suggests new job categories emerge — but the transition pain is real and unevenly distributed."),("user","But this time it's different. It's cognitive work, not just physical."),("assistant","Fair point — cognitive automation is qualitatively different. The honest answer is economists disagree on net impact, and the timescale matters enormously.")],{"Critical Reasoning":5,"Openness":4,"Assertiveness":4,"Intellectual Humility":4,"Civility":5,"Curiosity":5,"Anxiety":3,"Impartial-mindedness":4}),
    ("conv_046","fitness","workout motivation",[("user","I skipped the gym for two weeks. I feel terrible about it."),("assistant","Two weeks is a blip, not a failure. What was going on?"),("user","Work went crazy. But I know that's an excuse."),("assistant","It's not an excuse — it's context. The gym will be there. What's one thing you could do tomorrow that's achievable given where you are right now?")],{"Self-Criticism":4,"Conscientiousness":3,"Resilience":3,"Encouragement Received":5,"Goal-Directed Behavior":3,"Self-Compassion":2,"Openness":4,"Hardworking":3}),
    ("conv_047","design","UX feedback",[("user","Users keep clicking the wrong button on our checkout page."),("assistant","That's a visual hierarchy problem. Which button are they clicking, and where is it relative to the correct CTA?"),("user","They click 'Save for Later' instead of 'Pay Now'."),("assistant","Classic case: similar visual weight competing for the same action. 'Pay Now' should be 2× larger with a high-contrast colour. 'Save for Later' should be a text link, not a button.")],{"Precision":5,"Critical Reasoning":5,"Practical Knowledge":5,"Collaboration":4,"Concreteness":5,"Analytical Thinking":5,"Creativity":4,"Helpfulness":5}),
    ("conv_048","music","creative block",[("user","I haven't written a song in three months. I sit down and nothing comes."),("assistant","Creative block often means the inner critic is louder than the creative impulse. What happens when you sit down?"),("user","I start something and immediately think it's bad and delete it."),("assistant","That's the problem — you're editing before you've created. Try a 'trash draft': commit to writing something genuinely bad for 20 minutes. Permission to be terrible often unlocks real material.")],{"Creative Resilience":2,"Self-Criticism":5,"Perfectionistic Strivings":5,"Openness":3,"Perseverance":2,"Self-Efficacy":2,"Wisdom Received":4,"Creativity":4}),
    ("conv_049","philosophy","free will debate",[("user","Do you think we have free will?"),("assistant","Compatibilists argue free will is real as long as actions align with reasons — determinism doesn't negate that. Hard determinists say choice is illusion. Which angle pulls you?"),("user","I lean toward we're all just dominoes."),("assistant","The hard determinist view has elegant consistency. Its challenge is moral responsibility — without some agency, punishment and praise become difficult to ground.")],{"Intellect":5,"Openness":5,"Critical Reasoning":5,"Curiosity":5,"Civility":5,"Depth of Thought":5,"Assertiveness":4,"Impartial-mindedness":5}),
    ("conv_050","career","burnout recognition",[("user","I used to love my job. Now I dread Mondays. Is that just normal?"),("assistant","It's common but not a standard baseline. What's changed — the work itself, the environment, or how you feel about yourself in it?"),("user","All three, honestly. I'm exhausted all the time."),("assistant","That pattern — depleted energy, dread, lost meaning — is the clinical picture of burnout, not just a rough patch. This needs real attention, not just a weekend off.")],{"Burnout":5,"Discontentment":5,"Emotional Exhaustion":5,"Self-Awareness":3,"Openness to Help":4,"Compassion Received":4,"Goal-Directed Behavior":2,"Resilience":2}),
    ("conv_051","language","learning motivation",[("user","I'm trying to learn Japanese but I feel like I'm not making progress."),("assistant","How are you measuring progress?"),("user","I don't know… I just feel like I should know more by now."),("assistant","'Should' without a benchmark is a progress killer. What can you do today that you couldn't 3 months ago? Start there — the growth is usually invisible when you're inside it.")],{"Perseverance":4,"Self-Efficacy":2,"Attitude Toward Learning":3,"Patience":3,"Self-Criticism":4,"Goal-Directed Behavior":3,"Encouragement Received":4,"Openness":4}),
    ("conv_052","activism","climate anxiety",[("user","I feel paralysed by climate change. What's the point of anything?"),("assistant","Climate grief is real and increasingly documented. What's brought it to a head right now?"),("user","I just read another dire report. We're not doing enough fast enough."),("assistant","The gap between what's needed and what's happening is genuinely distressing. Paralysis and grief make sense. And — they're different from hopelessness. Action at whatever scale is available to you is both psychologically protective and actually useful.")],{"Anxiety":5,"Hopelessness":4,"Environmental Awareness":5,"Paralysis":4,"Openness to Action":3,"Compassion":5,"Courage":3,"Resilience":2}),
    ("conv_053","family","elderly parent care",[("user","My dad needs more care than we can provide but he refuses to consider a care home."),("assistant","That resistance is incredibly common — and often rooted in fear of losing autonomy rather than the setting itself. Has he said what specifically he's afraid of?"),("user","He says once you go in, you don't come out."),("assistant","That fear deserves to be taken seriously, not dismissed. Modern care homes vary enormously. It might help to visit one together without any commitment — just to update the mental image.")],{"Compassion":5,"Patience":5,"Wisdom":4,"Empathy":5,"Family Loyalty":5,"Openness":4,"Respect":5,"Problem-Solving":4}),
    ("conv_054","money","salary negotiation",[("user","They offered me 10% less than I asked. Should I take it?"),("assistant","Not without at least one counter. What's your walkaway number, and what's the market rate?"),("user","Market is around my ask. My walkaway is 5% below offer."),("assistant","Then you have room. Counter with your original ask, cite the market data, and be specific: 'Based on current market benchmarks, I'm anchored at X. Is there flexibility?' Most offers have 5–10% headroom.")],{"Assertiveness":4,"Self-Efficacy":3,"Decisiveness":4,"Strategic Thinking":5,"Confidence":3,"Collaboration":3,"Courage":4,"Economic Reasoning":5}),
    ("conv_055","social","apology and repair",[("user","I said something hurtful to my friend last week and I still haven't apologised."),("assistant","What's keeping you from reaching out?"),("user","I'm afraid they're angrier than I realise and it'll make things worse."),("assistant","The longer a wound goes unaddressed, the higher the cost. A genuine, no-excuses apology — 'I said X, it was wrong, I'm sorry' — is almost always better received than the silence that precedes it. The discomfort you're feeling is pointing you in the right direction.")],{"Courage":3,"Guilt":4,"Empathy":3,"Accountability":4,"Hesitation":4,"Honesty":4,"Compassion":3,"Relationship Repair":4}),
]

for item in RAPID:
    conv_id, domain, case_type, raw_turns, score_dict = item
    turns = [{"role": r, "content": c} for r, c in raw_turns]
    scores = {
        k: {
            "score": v,
            "confidence": round(random.uniform(0.75, 0.96), 2),
            "reasoning": f"Evidence of {k.lower()} (score={v}/5) observed in {case_type} context."
        }
        for k, v in score_dict.items()
    }
    CONVERSATIONS.append({
        "conversation_id": conv_id,
        "domain": domain,
        "case_type": case_type,
        "turns": turns,
        "scores": scores,
    })


if __name__ == "__main__":
    out_path = Path("conversations/sample_conversations.json")
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(CONVERSATIONS, f, indent=2)
    print(f"Generated {len(CONVERSATIONS)} conversations → {out_path}")
    # Summary
    from collections import Counter
    domains = Counter(c["domain"] for c in CONVERSATIONS)
    print("\nDomain breakdown:")
    for d, n in domains.most_common():
        print(f"  {d}: {n}")
