"""
steam_api.py
────────────
Responsibility: all HTTP communication with the Steam Reviews API.

Public API:
    fetch_reviews(appid, retries) → list[dict]

Design decisions:
  • Zero Streamlit imports — this module is pure Python and is independently
    testable without a running Streamlit server.
  • Errors are surfaced as a ReviewFetchError exception so the caller
    (app.py) can decide how to display them in the UI.
  • Exponential back-off (1s, 2s, 4s) on transient failures.
"""

import logging
import time

import requests

from config import (
    REVIEWS_FETCH_RETRIES,
    STEAM_REVIEWS_PARAMS,
    STEAM_REVIEWS_URL,
)

logger = logging.getLogger(__name__)


# ── Custom Exception ───────────────────────────────────────────────────────────

class ReviewFetchError(Exception):
    """Raised when the Steam Reviews API cannot be reached after all retries."""


# ── Public Functions ───────────────────────────────────────────────────────────

def fetch_reviews(
    appid: int,
    retries: int = REVIEWS_FETCH_RETRIES,
) -> list[dict]:
    """
    Fetch the most-helpful English reviews for a Steam app.

    Each returned dict contains:
        voted_up        (bool)  — True = positive review
        playtime_hours  (float) — reviewer's total playtime in hours
        review_text     (str)   — raw review text

    Args:
        appid:   Steam application ID (integer).
        retries: Maximum number of HTTP attempts before giving up.

    Returns:
        A list of review dicts (may be empty if the game has no reviews).

    Raises:
        ReviewFetchError: after all retries are exhausted.
    """
    url = STEAM_REVIEWS_URL.format(appid=appid)

    for attempt in range(retries):
        try:
            response = requests.get(url, params=STEAM_REVIEWS_PARAMS, timeout=15)
            response.raise_for_status()
            data = response.json()

            # Steam returns success=1 even for missing apps; handle gracefully
            if data.get("success") != 1:
                logger.warning("Steam API returned success=%s for appid=%d", data.get("success"), appid)
                return []

            return _parse_reviews(data.get("reviews", []))

        except (requests.RequestException, ValueError) as exc:
            logger.warning("Attempt %d/%d failed for appid=%d: %s", attempt + 1, retries, appid, exc)
            if attempt < retries - 1:
                time.sleep(2 ** attempt)   # 1s, 2s, 4s …
            else:
                raise ReviewFetchError(
                    f"Could not fetch reviews for appid={appid} after {retries} attempts: {exc}"
                ) from exc

    return []


# ── Private Helpers ────────────────────────────────────────────────────────────

def _parse_reviews(raw_reviews: list[dict]) -> list[dict]:
    """
    Transform the raw Steam API review objects into a minimal, clean format.
    Reviews with empty text are discarded.

    Args:
        raw_reviews: The 'reviews' list from the Steam API JSON response.

    Returns:
        List of cleaned review dicts.
    """
    parsed: list[dict] = []

    for review in raw_reviews:
        text = review.get("review", "").strip()
        if not text:
            continue

        playtime_minutes = review.get("author", {}).get("playtime_forever", 0)

        parsed.append(
            {
                "voted_up":       review.get("voted_up", True),
                "playtime_hours": round(playtime_minutes / 60, 1),
                "review_text":    text,
            }
        )

    return parsed
