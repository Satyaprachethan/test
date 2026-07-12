"""Persona engine: score assessment, build profile, generate clone test responses."""

import json
import re
from pathlib import Path
from collections import defaultdict
from typing import Any

from llm_clone import build_system_prompt, detect_llm_mode, generate_natural_response

BASE = Path(__file__).parent

NUMERIC_DIMS = [
    "social_energy", "assertiveness", "risk_appetite",
    "empathy", "procedural", "ownership",
]

CORPORATE_WEIGHT_QUESTIONS = {"Q4", "Q5", "Q9", "Q10", "Q11", "Q12", "Q13", "Q14", "Q15"}

DIMENSION_LABELS = {
    "social_energy": "Social Energy",
    "assertiveness": "Assertiveness",
    "risk_appetite": "Risk Appetite",
    "empathy": "Empathy",
    "procedural": "Process Orientation",
    "ownership": "Ownership",
}

ARCHETYPE_RULES = [
    (lambda p: p["numeric"]["empathy"] >= 2.5 and p["categorical"].get("manager_style") in ("accommodating", "empathetic_listener", "coach"), "The Empathetic Coach"),
    (lambda p: p["numeric"]["assertiveness"] >= 2.2 and p["categorical"].get("conflict_style") == "direct", "The Direct Driver"),
    (lambda p: p["categorical"].get("decision_lens") == "vision" and p["categorical"].get("explanation_style") == "story", "The Visionary Storyteller"),
    (lambda p: p["numeric"]["procedural"] >= 2.5, "The Strategic Analyst"),
    (lambda p: p["numeric"]["social_energy"] >= 2.5, "The Connector"),
    (lambda p: True, "The Diplomatic Builder"),
]


def load_json(name: str) -> dict:
    return json.loads((BASE / name).read_text(encoding="utf-8"))


def numeric_label(value: float | None) -> str:
    if value is None:
        return "unknown"
    if value < 1.0:
        return "low"
    if value < 2.0:
        return "moderate"
    return "high"


def score_mcq(mcq: dict[str, str], scoring: dict) -> dict[str, Any]:
    numeric_sums: dict[str, float] = defaultdict(float)
    numeric_weights: dict[str, float] = defaultdict(float)
    categorical: dict[str, list[str]] = defaultdict(list)
    tags: list[str] = []
    raw_choices: dict[str, str] = {}

    for qid, choice in mcq.items():
        if qid not in scoring:
            continue
        option_scores = scoring[qid].get(choice.upper())
        if not option_scores:
            continue
        raw_choices[qid] = choice.upper()
        weight = 1.5 if qid in CORPORATE_WEIGHT_QUESTIONS else 1.0

        for dim in NUMERIC_DIMS:
            if dim in option_scores:
                numeric_sums[dim] += option_scores[dim] * weight
                numeric_weights[dim] += weight

        for key, val in option_scores.items():
            if key == "tags":
                tags.extend(val)
            elif key not in NUMERIC_DIMS:
                categorical[key].append(str(val))

    profile: dict[str, Any] = {
        "numeric": {},
        "categorical": {},
        "interest_tags": list(dict.fromkeys(tags)),
        "raw_choices": raw_choices,
    }

    for dim in NUMERIC_DIMS:
        w = numeric_weights[dim]
        profile["numeric"][dim] = round(numeric_sums[dim] / w, 2) if w else 0.0

    for key, vals in categorical.items():
        profile["categorical"][key] = max(set(vals), key=vals.count) if vals else None

    return profile


def extract_voice(open_answers: dict[str, str]) -> dict[str, Any]:
    o1 = open_answers.get("O1", "").strip()
    o2 = open_answers.get("O2", "").strip()
    words_o2 = o2.split()

    opener = "hey man" if re.search(r"\bhey\b|\bman\b", o2, re.I) else "hey"
    casual = bool(re.search(r"\bman\b|\bvibe\b|\byeah\b", o1 + o2, re.I))

    return {
        "O1_text": o1,
        "O2_text": o2,
        "opener": opener,
        "casual": casual,
        "sample_phrases": [s.strip() for s in re.split(r"[.!?]", o2) if s.strip()][:2],
    }


def leadership_score(profile: dict) -> float:
    n = profile["numeric"]
    c = profile["categorical"]
    score = (
        n.get("empathy", 0) * 0.2 +
        n.get("ownership", 0) * 0.15 +
        n.get("procedural", 0) * 0.15 +
        n.get("social_energy", 0) * 0.1 +
        (2.5 if c.get("explanation_style") == "story" else 1.5) * 0.15 +
        (2.5 if c.get("manager_style") in ("coach", "empathetic_listener", "accommodating") else 1.5) * 0.15 +
        (2.0 if c.get("decision_lens") == "vision" else 1.5) * 0.1
    )
    return round(min(10, score / 3 * 10), 1)


def detect_archetype(profile: dict) -> str:
    for rule, name in ARCHETYPE_RULES:
        if rule(profile):
            return name
    return "The Diplomatic Builder"


def estimate_accuracy(profile: dict, voice: dict) -> dict:
    mcq_count = len(profile.get("raw_choices", {}))
    has_o1 = len(voice.get("O1_text", "")) > 20
    has_o2 = len(voice.get("O2_text", "")) > 15

    behavioral = min(95, 70 + mcq_count * 1.2)
    voice_score = 60
    if has_o1:
        voice_score += 18
    if has_o2:
        voice_score += 17
    factual = 70
    overall = round(behavioral * 0.5 + voice_score * 0.3 + factual * 0.2, 1)

    return {
        "behavioral_pct": round(behavioral, 1),
        "voice_pct": round(voice_score, 1),
        "factual_pct": factual,
        "overall_pct": overall,
    }


def _opener(voice: dict, name: str) -> str:
    if voice.get("casual"):
        return voice.get("opener", "hey")
    return f"Hi — I'm {name}"


CLONE_SCENARIOS = [
    {
        "id": "underperformer",
        "title": "Manager — Underperforming Team Member",
        "prompt": "Your direct report keeps missing deadlines but works hard and is well-liked. What do you do?",
        "tags": ["Leadership", "People Management"],
    },
    {
        "id": "client_crisis",
        "title": "Crisis — Wrong Data Sent to Client",
        "prompt": "Someone on your team sends wrong data to an important client. The client hasn't noticed yet.",
        "tags": ["Crisis", "Ownership"],
    },
    {
        "id": "friend_quitting",
        "title": "Personal — Friend Wants to Quit",
        "prompt": "A friend says: 'I'm thinking of quitting my job with no backup plan. Bad idea?'",
        "tags": ["Communication", "Voice"],
    },
]


def generate_clone_response(scenario_id: str, name: str, profile: dict, voice: dict, system_prompt: str) -> tuple[str, str]:
    """Generate response via LLM; returns (text, mode)."""
    fallback = _template_response(scenario_id, name, profile, voice)

    scenario_prompts = {
        "underperformer": (
            "Your direct report keeps missing deadlines but works hard and is well-liked. "
            "After two warnings already, what do you do? Answer as yourself in this exact situation."
        ),
        "client_crisis": (
            "Someone on your team sends wrong data to an important client. "
            "The client hasn't noticed yet. What's your first move? Answer as yourself."
        ),
        "friend_quitting": (
            "A friend texts you: 'I'm thinking of quitting my job with no backup plan. Bad idea?' "
            "Write your exact reply to them — casual, natural, like a real message."
        ),
    }

    user_message = scenario_prompts.get(scenario_id, "Respond naturally to a workplace situation.")
    return generate_natural_response(system_prompt, user_message, fallback=fallback)


def _template_response(scenario_id: str, name: str, profile: dict, voice: dict) -> str:
    c = profile["categorical"]
    raw = profile["raw_choices"]
    opener = _opener(voice, name)
    o2 = voice.get("O2_text", "")

    if scenario_id == "underperformer":
        q9 = raw.get("Q9", "C")
        if q9 == "A":
            body = (
                "I'd put them on a formal PIP with clear 30-day metrics. "
                "I respect the effort, but the team can't carry this load anymore."
            )
        elif q9 == "B":
            body = (
                "I'd reduce their scope first — smaller milestones, one clear deliverable, weekly check-ins. "
                "They're well-liked and working hard; I want to see if the role just doesn't fit their pace before going harder."
            )
        elif q9 == "D":
            body = (
                "One honest conversation. Here's what I see, here's what needs to change in 30 days — "
                "your call to fix it or we talk about fit."
            )
        else:
            body = (
                "I'd pair them with a mentor and restructure how they work — "
                "clear milestones, tighter check-ins, support before punishment."
            )

    elif scenario_id == "client_crisis":
        q4 = raw.get("Q4", "A")
        if q4 == "A":
            body = (
                "I contact the client myself and own the correction. "
                "Then root cause with the team — no public blame, full accountability."
            )
        elif q4 == "B":
            body = (
                "Pull the team member aside first — understand how it happened. "
                "Then fix with the client together. Learn before you react."
            )
        elif q4 == "D":
            body = (
                "Escalate to leadership before external action — "
                "align on messaging, then fix with a coordinated response."
            )
        else:
            body = (
                "Fix it quietly before they notice if we still can. "
                "Correct data ready, verify root cause, tighten review so it doesn't repeat."
            )

    else:
        if o2 and len(o2) > 10:
            lead = o2.split(".")[0].strip()
            if "quitting" in lead.lower() or "why" in lead.lower():
                body = (
                    f"{lead}. "
                    "Before you jump, list what the current job still gives you — income, network, runway. "
                    "If it's toxic, different story. What's actually driving it?"
                )
            else:
                body = (
                    f"{opener} — why are you thinking of leaving? "
                    "Walk me through it before you decide. Quitting with zero backup is risky unless the situation is truly broken."
                )
        else:
            body = (
                f"{opener} — tell me what's pushing you to quit. "
                "No backup plan adds pressure fast. Let's figure out if it's the role, the boss, or burnout before you jump."
            )

    expl = c.get("explanation_style", "logic")
    if expl == "story" and scenario_id != "friend_quitting":
        body = f"Think of it this way — {body[0].lower()}{body[1:]}"

    return body


def build_persona(name: str, mcq: dict, open_answers: dict) -> dict:
    scoring = load_json("scoring-map.json")["mcq_scoring"]
    profile = score_mcq(mcq, scoring)
    voice = extract_voice(open_answers)
    system_prompt = build_system_prompt(name, profile, voice)
    llm_mode = detect_llm_mode()
    archetype = detect_archetype(profile)
    leadership = leadership_score(profile)
    accuracy = estimate_accuracy(profile, voice)

    scenarios = []
    response_modes = []
    for s in CLONE_SCENARIOS:
        text, mode = generate_clone_response(s["id"], name, profile, voice, system_prompt)
        scenarios.append({**s, "clone_response": text})
        response_modes.append(mode)

    # Use whichever mode succeeded most (or template if all fell back)
    active_mode = "openai" if "openai" in response_modes else "ollama" if "ollama" in response_modes else "template"

    strengths = []
    growth = []
    n = profile["numeric"]
    if n.get("empathy", 0) >= 2.3:
        strengths.append("High empathy — people trust you quickly")
    if n.get("procedural", 0) >= 2.3:
        strengths.append("Process-oriented — you gather facts before acting")
    if profile["categorical"].get("explanation_style") == "story":
        strengths.append("Strong communicator — story-first explanations")
    if n.get("assertiveness", 0) < 1.8:
        growth.append("Push back earlier in meetings — don't wait for 1:1s")
    if profile["categorical"].get("manager_style") == "accommodating":
        growth.append("Set harder deadlines when accommodation isn't working")
    if not growth:
        growth.append("Add CV/resume data to improve factual accuracy")

    return {
        "name": name,
        "profile": profile,
        "voice": voice,
        "system_prompt": system_prompt,
        "response_mode": active_mode,
        "llm_available": llm_mode != "template",
        "archetype": archetype,
        "leadership_score": leadership,
        "accuracy": accuracy,
        "scenarios": scenarios,
        "strengths": strengths[:4],
        "growth_edges": growth[:3],
        "dimensions": [
            {"key": k, "label": DIMENSION_LABELS[k], "value": profile["numeric"][k], "max": 3}
            for k in NUMERIC_DIMS
        ],
        "tags": {
            "conflict_style": profile["categorical"].get("conflict_style", "diplomatic"),
            "manager_style": profile["categorical"].get("manager_style", "coach"),
            "explanation_style": profile["categorical"].get("explanation_style", "logic"),
            "decision_lens": profile["categorical"].get("decision_lens", "logic"),
            "pressure_mode": profile["categorical"].get("pressure_mode", "analyze"),
        },
    }
