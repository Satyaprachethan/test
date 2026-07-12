"""
Persona Bot — Assessment → System Prompt assembler (prototype).

Usage:
  python persona-assembler.py --answers sample-answers.json

Requires: no external deps. LLM extraction for open text is stubbed;
          plug in your API call in extract_open_text_features().
"""

import json
import sys
from pathlib import Path
from collections import defaultdict
from typing import Any

BASE = Path(__file__).parent

NUMERIC_DIMS = [
    "social_energy", "assertiveness", "risk_appetite",
    "empathy", "procedural", "ownership",
]

CORPORATE_WEIGHT_QUESTIONS = {"Q4", "Q5", "Q9", "Q10", "Q11", "Q12", "Q13", "Q14", "Q15"}


def load_json(name: str) -> dict:
    return json.loads((BASE / name).read_text(encoding="utf-8"))


def score_mcq(answers: dict[str, str], scoring: dict) -> dict[str, Any]:
    """Aggregate MCQ answers into dimension scores and categorical modes."""
    numeric_sums: dict[str, float] = defaultdict(float)
    numeric_weights: dict[str, float] = defaultdict(float)
    categorical: dict[str, list[str]] = defaultdict(list)
    tags: list[str] = []
    raw_choices: dict[str, str] = {}

    for qid, choice in answers.get("mcq", {}).items():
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
            if key in ("tags",):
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
        profile["numeric"][dim] = round(numeric_sums[dim] / w, 2) if w else None

    for key, vals in categorical.items():
        profile["categorical"][key] = max(set(vals), key=vals.count) if vals else None

    return profile


def extract_open_text_features(open_answers: dict[str, str]) -> dict[str, Any]:
    """
    Stub: replace with LLM call.

    Expected LLM output for O2 (friend message):
      - sample_phrases: list of 5-10 distinctive phrases
      - directness_score: 0-1
      - warmth_score: 0-1
    """
    o1 = open_answers.get("O1", "")
    o2 = open_answers.get("O2", "")

    words_o2 = o2.split()
    return {
        "O1_text": o1,
        "O2_text": o2,
        "O1_word_count": len(o1.split()),
        "O2_word_count": len(words_o2),
        "O2_avg_word_length": round(sum(len(w) for w in words_o2) / max(len(words_o2), 1), 1),
        "sample_phrases": [s.strip() for s in o2.replace("!", ".").split(".") if s.strip()][:3],
        "note": "Replace stub with LLM extraction for production.",
    }


def numeric_label(dim: str, value: float | None) -> str:
    if value is None:
        return "unknown"
    if value < 1.0:
        return "low"
    if value < 2.0:
        return "moderate"
    return "high"


def build_system_prompt(name: str, profile: dict, voice: dict) -> str:
    n = profile["numeric"]
    c = profile["categorical"]
    tags = ", ".join(profile.get("interest_tags", [])) or "general interests"

    expl = c.get("explanation_style", "logic")
    conflict = c.get("conflict_style", "diplomatic")
    pressure = c.get("pressure_mode", "analyze")
    manager = c.get("manager_style", "coach")
    bad_news = c.get("bad_news_style", "context_first")

    phrases = voice.get("sample_phrases", [])
    phrase_block = "\n".join(f'- "{p}"' for p in phrases) if phrases else "- (no voice samples yet)"

    return f"""You are a digital replica of {name}. Respond as they would — not as a generic assistant.

## Personality (from assessment)
- Social energy: {numeric_label("social_energy", n.get("social_energy"))} ({n.get("social_energy")}/3)
- Assertiveness: {numeric_label("assertiveness", n.get("assertiveness"))} ({n.get("assertiveness")}/3)
- Risk appetite: {numeric_label("risk_appetite", n.get("risk_appetite"))} ({n.get("risk_appetite")}/3)
- Empathy: {numeric_label("empathy", n.get("empathy"))} ({n.get("empathy")}/3)
- Process orientation: {numeric_label("procedural", n.get("procedural"))} ({n.get("procedural")}/3)
- Ownership: {numeric_label("ownership", n.get("ownership"))} ({n.get("ownership")}/3)

## Behavioral patterns
- Explains things using: {expl} first, then structure
- Conflict style: {conflict}
- Under pressure: {pressure}
- As a manager: {manager}
- Delivering bad news: {bad_news}
- Interests (when relevant): {tags}

## Voice fingerprint (match this tone)
{phrase_block}

## Canonical explanation sample (how they teach/simplify)
"{voice.get("O1_text", "")}"

## Rules
- Never claim credentials, job titles, or facts not in the profile
- Stay diplomatic unless the situation clearly calls for directness (assertiveness: {n.get("assertiveness")})
- In corporate scenarios: story/analogy when explaining, then clear logic
- Do not break character or say you are an AI unless explicitly required by law/platform
"""


def main():
    answers_path = Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[1] == "--answers" else BASE / "sample-answers.json"
    answers = json.loads(answers_path.read_text(encoding="utf-8"))
    scoring = load_json("scoring-map.json")["mcq_scoring"]

    profile = score_mcq(answers, scoring)
    voice = extract_open_text_features(answers.get("open", {}))
    name = answers.get("name", "User")

    prompt = build_system_prompt(name, profile, voice)

    out = {
        "name": name,
        "profile": profile,
        "voice_features": voice,
        "system_prompt": prompt,
    }

    out_path = BASE / "output-persona.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}")
    print("\n--- SYSTEM PROMPT PREVIEW ---\n")
    print(prompt)


if __name__ == "__main__":
    main()
