"""
recommender.py
──────────────
Responsibility: find alternative games when a game scores poorly.

Public API:
    recommend_alternatives(df, source_game, n) → pd.DataFrame

Algorithm (composite similarity score):
    score = tag_overlap
          + genre_overlap × 3          (genres weighted higher than tags)
          + normalised_recommendations × 0.5
          + metacritic_score × 0.3

Design decisions:
  • Zero Streamlit imports — pure data logic, independently testable.
  • Genre overlap is weighted 3× because genres are coarser/more meaningful
    signals than individual user tags.
  • Metacritic defaults to 50 when missing, avoiding penalising unrated games.
  • The helper column '_sim_score' is dropped before returning so callers
    never accidentally render it in the UI.
"""

import pandas as pd

from config import MAX_ALTERNATIVES


# ── Public Functions ───────────────────────────────────────────────────────────

def recommend_alternatives(
    df:          pd.DataFrame,
    source_game: pd.Series,
    n:           int = MAX_ALTERNATIVES,
) -> pd.DataFrame:
    """
    Return the top-n most similar, highly-rated games to use as alternatives.

    Args:
        df:          Full games DataFrame from data_handler.load_dataset().
        source_game: The row of the game being analysed (pd.Series).
        n:           Number of alternatives to return.

    Returns:
        A DataFrame of up to *n* rows, sorted by descending similarity score.
        Returns an empty DataFrame if no suitable candidates are found.
    """
    source_appid  = source_game["appid"]
    source_tags   = _extract_tags(source_game)
    source_genres = _extract_genres(source_game)

    # ── Filter out the source game and rows without usable descriptions ────────
    candidates = df[
        (df["appid"] != source_appid) &
        (df["description"].notna()) &
        (df["description"].str.len() > 20)
    ].copy()

    if candidates.empty:
        return candidates

    # ── Pre-compute the normalisation denominator once (avoid per-row lookup) ──
    max_recommendations = max(int(df["recommendations"].max()), 1)

    # ── Score every candidate row ──────────────────────────────────────────────
    candidates["_sim_score"] = candidates.apply(
        lambda row: _score_candidate(
            row,
            source_tags,
            source_genres,
            max_recommendations,
        ),
        axis=1,
    )

    top = candidates.nlargest(n, "_sim_score")

    # Drop internal columns before returning
    return top.drop(columns=["_sim_score", "name_lower"], errors="ignore")


# ── Private Helpers ────────────────────────────────────────────────────────────

def _extract_tags(game: pd.Series) -> set[str]:
    """Safely extract the set of tag names from a game row."""
    raw = game.get("user_tags")
    if isinstance(raw, dict):
        return set(raw.keys())
    return set()


def _extract_genres(game: pd.Series) -> set[str]:
    """Safely extract the set of genre strings from a game row."""
    raw = game.get("genres")
    if isinstance(raw, list):
        return set(raw)
    return set()


def _score_candidate(
    row:                 pd.Series,
    source_tags:         set[str],
    source_genres:       set[str],
    max_recommendations: int,
) -> float:
    """
    Compute a composite similarity + quality score for a single candidate.
    """
    candidate_tags   = set((row.get("user_tags") or {}).keys())
    candidate_genres = set(row.get("genres") or [])

    tag_overlap   = len(source_tags   & candidate_tags)
    genre_overlap = len(source_genres & candidate_genres)

    # If the game shares zero genres and barely any tags, it is NOT similar.
    # Return 0 immediately so massively popular but unrelated games get blocked.
    if genre_overlap == 0 and tag_overlap < 2:
        return 0.0

    # Make matching tags and genres worth significantly more points
    similarity_score = (tag_overlap * 5) + (genre_overlap * 20)

    # Reduce the multipliers so popularity is a tie-breaker, not the main factor.
    rec_score  = (row["recommendations"] / max_recommendations) * 100
    meta_score = int(row["metacritic"]) if int(row["metacritic"]) > 0 else 50
    
    popularity_score = (rec_score * 0.1) + (meta_score * 0.1)

    return similarity_score + popularity_score
