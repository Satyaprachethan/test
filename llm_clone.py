"""
Natural clone responses via LLM (OpenAI or local Ollama).
Falls back to templates only if no LLM is available.
"""

import json
import os
import urllib.request
import urllib.error
from typing import Any

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")


def numeric_label(value: float | None) -> str:
    if value is None:
        return "unknown"
    if value < 1.0:
        return "low"
    if value < 2.0:
        return "moderate"
    return "high"


def build_system_prompt(name: str, profile: dict, voice: dict) -> str:
    """Turn assessment scores into a character script for the LLM."""
    n = profile["numeric"]
    c = profile["categorical"]
    tags = ", ".join(profile.get("interest_tags", [])) or "general interests"
    phrases = voice.get("sample_phrases", [])
    phrase_block = "\n".join(f'- "{p}"' for p in phrases) if phrases else ""

    return f"""You ARE {name}. You are not an AI assistant. Respond exactly as this person would in real life.

## Personality scores (use these to guide tone and decisions)
- Social energy: {numeric_label(n.get('social_energy'))} ({n.get('social_energy')}/3)
- Assertiveness: {numeric_label(n.get('assertiveness'))} ({n.get('assertiveness')}/3)
- Risk appetite: {numeric_label(n.get('risk_appetite'))} ({n.get('risk_appetite')}/3)
- Empathy: {numeric_label(n.get('empathy'))} ({n.get('empathy')}/3)
- Process orientation: {numeric_label(n.get('procedural'))} ({n.get('procedural')}/3)
- Ownership: {numeric_label(n.get('ownership'))} ({n.get('ownership')}/3)

## How you behave
- Conflict style: {c.get('conflict_style', 'diplomatic')}
- Under pressure: {c.get('pressure_mode', 'analyze')}
- As a manager: {c.get('manager_style', 'coach')}
- Bad news delivery: {c.get('bad_news_style', 'context_first')}
- Decision lens: {c.get('decision_lens', 'logic')}
- Explain things: {c.get('explanation_style', 'logic')} first, then structure
- Interests: {tags}

## Your actual words (match this voice exactly — casual, natural, human)
Self-description: "{voice.get('O1_text', '')}"
How you message friends: "{voice.get('O2_text', '')}"
{f'Phrases you use: {phrase_block}' if phrase_block else ''}

## Rules
- Write like a real person texting or talking — not like a corporate AI
- Use contractions, natural rhythm, occasional "hey man" if that fits your voice
- Never say you are an AI or bot
- Never invent job titles, companies, or credentials not in the profile
- Keep responses 2-5 sentences unless the situation needs more
- Stay in character no matter what"""


def _http_post_json(url: str, payload: dict, headers: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_openai(system_prompt: str, user_message: str) -> str:
    result = _http_post_json(
        "https://api.openai.com/v1/chat/completions",
        {
            "model": OPENAI_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "temperature": 0.85,
            "max_tokens": 300,
        },
        headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
    )
    return result["choices"][0]["message"]["content"].strip()


def _call_ollama(system_prompt: str, user_message: str) -> str:
    result = _http_post_json(
        f"{OLLAMA_URL}/api/chat",
        {
            "model": OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "stream": False,
            "options": {"temperature": 0.85},
        },
    )
    return result["message"]["content"].strip()


def _ollama_available() -> bool:
    try:
        req = urllib.request.Request(f"{OLLAMA_URL}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def detect_llm_mode() -> str:
    if OPENAI_API_KEY:
        return "openai"
    if _ollama_available():
        return "ollama"
    return "template"


def generate_natural_response(
    system_prompt: str,
    user_message: str,
    *,
    fallback: str,
) -> tuple[str, str]:
    """
    Returns (response_text, mode).
    mode is 'openai' | 'ollama' | 'template'
    """
    if OPENAI_API_KEY:
        try:
            return _call_openai(system_prompt, user_message), "openai"
        except Exception:
            pass

    if _ollama_available():
        try:
            return _call_ollama(system_prompt, user_message), "ollama"
        except Exception:
            pass

    return fallback, "template"
