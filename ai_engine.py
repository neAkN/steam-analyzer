"""
ai_engine.py
────────────
"""

import json
import google.generativeai as genai

from config import (
    PROMPT_MAX_REVIEWS,
    REVIEW_CHAR_LIMIT,
)

GEMINI_MODEL = "gemini-flash-latest"

class AnalysisError(Exception):
    """Raised when the LLM call fails or its response cannot be parsed."""

SYSTEM_PROMPT: str = """You are a senior game journalist and consumer-protection analyst \
with deep expertise in the gaming industry.
Your task is to objectively evaluate whether a game's official Steam description \
accurately reflects what players actually experience, based on real user reviews.

Your analysis must be:
- Evidence-based: cite specific review sentiments, not assumptions.
- Balanced: acknowledge both strengths and legitimate criticisms.
- Precise: the Truthfulness Score must reflect the delta between marketing claims \
and lived experience.
- Structured: always respond in the exact JSON format requested.

Scoring rubric for the Truthfulness Score (1-10):
  9-10 → Description is an honest, accurate representation of the game.
  7-8  → Mostly accurate; minor omissions or overstatements.
  5-6  → Noticeable gaps; some important aspects glossed over or exaggerated.
  3-4  → Significantly misleading; core mechanics or issues not disclosed.
  1-2  → Outright deceptive; description is fundamentally false.
"""

def _format_reviews_block(reviews: list[dict]) -> str:
    """Format a list of review dicts into a compact block."""
    if not reviews:
        return "No reviews available."

    lines: list[str] = []
    for i, rv in enumerate(reviews[:PROMPT_MAX_REVIEWS], 1):
        sentiment = "👍 POSITIVE" if rv["voted_up"] else "👎 NEGATIVE"
        text      = rv["review_text"][:REVIEW_CHAR_LIMIT]
        if len(rv["review_text"]) > REVIEW_CHAR_LIMIT:
            text += "…"
        lines.append(
            f"[Review {i}] {sentiment} | Playtime: {rv['playtime_hours']}h\n{text}"
        )

    return "\n\n".join(lines)

def build_user_prompt(
    game_name:   str,
    description: str,
    reviews:     list[dict],
) -> str:
    """Construct the user-turn prompt injected into the LLM conversation."""
    reviews_block = _format_reviews_block(reviews)

    return f"""
Analyze the following game and produce a structured evaluation.

═══════════════════════════════════════════
GAME: {game_name}
═══════════════════════════════════════════

── OFFICIAL STEAM DESCRIPTION ──
{description}

── USER REVIEWS (most helpful, sorted by helpfulness votes) ──
{reviews_block}

═══════════════════════════════════════════
INSTRUCTIONS:
Based solely on the evidence above, respond with ONLY a valid JSON object matching this exact schema:

{{
  "truthfulness_score": <integer 1-10>,
  "verdict": "<one-line verdict: e.g., 'Largely accurate with minor omissions'>",
  "key_claims": [
    {{
      "claim":   "<specific claim from the description>",
      "reality": "<what reviews say about this claim>",
      "match":   "<'Accurate' | 'Exaggerated' | 'Misleading' | 'False'>"
    }}
  ],
  "pros":      ["<pro backed by reviews>", ...],
  "cons":      ["<con backed by reviews>", ...],
  "summary":   "<2-3 sentence honest summary a consumer should read before buying>",
  "red_flags": ["<any specific deceptive element>"]
}}

Identify 3-5 key claims. The red_flags list should be empty [] if the game is honest.
"""

def analyze_with_llm(
    api_key:     str,
    game_name:   str,
    description: str,
    reviews:     list[dict],
) -> dict:
    """Call the Google Gemini API and return a parsed analysis dict."""
    genai.configure(api_key=api_key)
    user_prompt = build_user_prompt(game_name, description, reviews)

    try:
        model = genai.GenerativeModel(
            model_name=GEMINI_MODEL,
            system_instruction=SYSTEM_PROMPT
        )
        response = model.generate_content(
            user_prompt,
            generation_config=genai.GenerationConfig(
                response_mime_type="application/json",
            )
        )
    except Exception as exc:
        error_msg = str(exc).lower()
        if "api_key" in error_msg or "unauthenticated" in error_msg or "permission" in error_msg:
            raise ValueError("🔑 Invalid Google Gemini API key.") from exc
        raise AnalysisError(f"Gemini API error: {exc}") from exc

    raw_text = response.text.strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise AnalysisError(
            f"LLM response could not be parsed as JSON: {exc}\n\nRaw response:\n{raw_text}"
        ) from exc