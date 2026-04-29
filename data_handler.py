"""
data_handler.py
───────────────
Responsibility: everything that touches the local JSONL dataset.

Public API:
    load_dataset(path)       → pd.DataFrame
    find_game(df, query)     → pd.Series | None
    get_dataset_stats(df)    → dict

No Streamlit rendering logic lives here.
The @st.cache_data decorator is the only intentional Streamlit coupling:
it is a pure performance annotation (caching), not UI logic.
"""

import json
import re

import pandas as pd
import streamlit as st  # only used for @st.cache_data


# ── Public Functions ───────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_dataset(path: str) -> pd.DataFrame:
    """
    Parse a JSONL file into a DataFrame.

    Each line must be a valid JSON object. Malformed lines are silently skipped
    so a single bad record never aborts the entire load.

    Adds a lowercase 'name_lower' column used internally by find_game().

    Args:
        path: Absolute or relative path to the .jsonl file.

    Returns:
        pd.DataFrame with one row per game.

    Raises:
        FileNotFoundError: if *path* does not exist (let the caller handle it).
    """
    records: list[dict] = []

    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # skip corrupted lines

    df = pd.DataFrame(records)

    # ── Normalise numeric columns ──────────────────────────────────────────────
    df["recommendations"] = (
        pd.to_numeric(df.get("recommendations", 0), errors="coerce")
        .fillna(0)
        .astype(int)
    )
    df["metacritic"] = (
        pd.to_numeric(df.get("metacritic", 0), errors="coerce")
        .fillna(0)
        .astype(int)
    )

    # ── Search helper column (never shown in the UI) ───────────────────────────
    df["name_lower"] = df["name"].str.lower().str.strip()

    return df


def find_game(df: pd.DataFrame, query: str) -> pd.Series | None:
    """
    Locate a game by name using a two-pass strategy:
      1. Exact match  (case-insensitive)
      2. Substring match (case-insensitive, returns the first hit)

    Args:
        df:    DataFrame produced by load_dataset().
        query: User-supplied game name.

    Returns:
        The matching row as a pd.Series, or None if no match is found.
    """
    q = query.lower().strip()

    # Pass 1 — exact
    exact = df[df["name_lower"] == q]
    if not exact.empty:
        return exact.iloc[0]

    # Pass 2 — partial substring
    partial = df[df["name_lower"].str.contains(re.escape(q), na=False)]
    if not partial.empty:
        return partial.iloc[0]

    return None


def get_dataset_stats(df: pd.DataFrame) -> dict:
    """
    Compute summary statistics about the loaded dataset.
    Used by the sidebar to show dataset health at a glance.

    Returns:
        dict with keys: total_games, has_metacritic, has_description
    """
    return {
        "total_games":     len(df),
        "has_metacritic":  int((df["metacritic"] > 0).sum()),
        "has_description": int(df["description"].notna().sum()),
    }
