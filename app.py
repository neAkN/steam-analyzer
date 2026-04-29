"""
app.py  (entry point)
─────────────────────
Responsibility: ONLY Streamlit UI logic.

What lives here:
  • st.set_page_config  (must be the first Streamlit call)
  • CSS injection
  • All render_*() functions (pure UI: st.markdown, st.columns, etc.)
  • render_sidebar() — collects user input, shows dataset stats
  • main()           — orchestrates the full user flow

What does NOT live here:
  • Dataset I/O          → data_handler.py
  • HTTP calls           → steam_api.py
  • Prompt / LLM logic   → ai_engine.py
  • Recommendation algo  → recommender.py
  • Constants / CSS text → config.py
"""

from pathlib import Path

import google.genai as genai
import pandas as pd
import streamlit as st

# ── Local modules ──────────────────────────────────────────────────────────────
from ai_engine import (
    SYSTEM_PROMPT,
    AnalysisError,
    analyze_with_llm,
    build_user_prompt,
)
from config import (
    CSS_STYLES,
    DEFAULT_JSONL_PATH,
    LOW_SCORE_THRESHOLD,
    MAX_ALTERNATIVES,
)
from data_handler import find_game, get_dataset_stats, load_dataset
from recommender import recommend_alternatives
from steam_api import ReviewFetchError, fetch_reviews

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG  — must be the very first Streamlit call in the process
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Steam Truthfulness Analyzer",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CSS_STYLES, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# RENDER HELPERS
# Pure UI functions — each takes data, produces st.* calls, returns nothing.
# ═════════════════════════════════════════════════════════════════════════════

def render_sidebar(df: pd.DataFrame | None) -> tuple[str, str, int]:
    """
    Draw the sidebar and return the user's configuration choices.

    Args:
        df: Loaded dataset (None if not yet loaded).

    Returns:
        Tuple of (api_key, jsonl_path, low_score_threshold).
    """
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        st.divider()

        api_key = st.text_input(
            "🔑 Google Gemini API Key",
            type="password",
            placeholder="sk-ant-...",
            help="Get yours at ai.google.com",
            key="unique_api_key_sidebar"
        )

        jsonl_path = st.text_input(
            "📂 JSONL Dataset Path",
            value=DEFAULT_JSONL_PATH,
            help="Relative or absolute path to steam_games_enriched.jsonl",
        )

        st.divider()
        st.markdown("## 🎯 Analysis Settings")

        threshold = st.slider(
            "Low-score threshold for recommendations",
            min_value=1, max_value=9, value=LOW_SCORE_THRESHOLD,
            help="Games scoring AT or BELOW this value trigger the recommender",
        )

        st.divider()

        if df is not None:
            stats = get_dataset_stats(df)
            st.markdown("## 📊 Dataset Stats")
            st.markdown(
                f"""
                <div class="info-box">
                    <div class="game-meta">🎮 Total games:
                        <strong style="color:#e6edf3;">{stats['total_games']:,}</strong>
                    </div>
                    <div class="game-meta" style="margin-top:4px;">🏷️ Has metacritic:
                        <strong style="color:#e6edf3;">{stats['has_metacritic']:,}</strong>
                    </div>
                    <div class="game-meta" style="margin-top:4px;">📝 Has description:
                        <strong style="color:#e6edf3;">{stats['has_description']:,}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown(
            "<div style='color:#8b949e;font-size:0.75rem;text-align:center;'>"
            "AI & Prompt Engineering · Final Project<br>"
            "Powered by Google Gemini + Steam API"
            "</div>",
            unsafe_allow_html=True,
        )

    return api_key, jsonl_path, threshold


def render_game_header(game: pd.Series) -> None:
    """Render the top-of-page game identity block: name, metrics, tags, description."""
    appid       = int(game["appid"])
    game_name   = game["name"]
    user_tags   = dict(game.get("user_tags") or {})

    st.markdown(f"### 🎮 {game_name}")

    meta_cols = st.columns(4)
    meta_cols[0].metric("App ID",          f"#{appid}")
    meta_cols[1].metric("Recommendations", f"{game['recommendations']:,}")
    meta_cols[2].metric("Metacritic",      game["metacritic"] if game["metacritic"] > 0 else "N/A")
    meta_cols[3].metric("Price",           f"${game.get('price', 0):.2f}" if game.get("price") else "Free")

    top_tags = list(user_tags.keys())[:10]
    tag_html = " ".join(f'<span class="tag-pill">{t}</span>' for t in top_tags)
    st.markdown(f'<div style="margin:8px 0;">{tag_html}</div>', unsafe_allow_html=True)

    description = str(game.get("description") or "No description available.")
    with st.expander("📄 Official Steam Description"):
        st.markdown(
            f'<div style="color:#c9d1d9;line-height:1.7;font-size:0.95rem;">{description}</div>',
            unsafe_allow_html=True,
        )


def render_reviews_section(reviews: list[dict]) -> None:
    """Render the review fetch summary and an optional scrollable preview."""
    if reviews:
        pos = sum(1 for r in reviews if r["voted_up"])
        neg = len(reviews) - pos
        st.markdown(
            f'<div class="success-box">✅ Fetched <strong>{len(reviews)}</strong> reviews — '
            f'👍 {pos} positive &nbsp;·&nbsp; 👎 {neg} negative</div>',
            unsafe_allow_html=True,
        )
        with st.expander("💬 Raw Reviews Preview"):
            html_parts: list[str] = []
            for i, rv in enumerate(reviews[:10], 1):
                icon = "👍" if rv["voted_up"] else "👎"
                snippet = rv["review_text"][:300]
                if len(rv["review_text"]) > 300:
                    snippet += "…"
                html_parts.append(
                    f'<div style="border-bottom:1px solid #21262d;padding:8px 0;">'
                    f'<span style="color:#8b949e;font-family:Share Tech Mono,monospace;font-size:0.75rem;">'
                    f'{icon} Review {i} | {rv["playtime_hours"]}h played</span><br>'
                    f'<span style="font-size:0.88rem;color:#c9d1d9;">{snippet}</span>'
                    f'</div>'
                )
            st.markdown(
                f'<div class="review-scroll">{"".join(html_parts)}</div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            '<div class="warn-box">⚠️ No reviews could be fetched. '
            'Analysis will be based on the description alone — results may be limited.</div>',
            unsafe_allow_html=True,
        )


def render_score(score: int) -> None:
    """Render the large coloured truthfulness score badge."""
    cls = (
        "score-high" if score >= 8 else
        "score-mid"  if score >= 5 else
        "score-low"
    )
    label = (
        "✅ Trustworthy"  if score >= 8 else
        "⚠️ Questionable" if score >= 5 else
        "🚨 Misleading"
    )
    st.markdown(
        f'<div class="score-badge {cls}">{score}/10</div> &nbsp; '
        f'<span style="font-family:Rajdhani,sans-serif;font-size:1.1rem;font-weight:600;">{label}</span>',
        unsafe_allow_html=True,
    )


def render_key_claims(claims: list[dict]) -> None:
    """Render each claim/reality/match triple as a styled card."""
    icons = {"Accurate": "✅", "Exaggerated": "⚠️", "Misleading": "❌", "False": "🚫"}
    colors = {
        "Accurate":    "#3fb950",
        "Exaggerated": "#d29922",
        "Misleading":  "#f85149",
        "False":       "#f85149",
    }
    for claim in claims:
        match = claim.get("match", "")
        icon  = icons.get(match, "•")
        color = colors.get(match, "#8b949e")
        st.markdown(
            f"""
            <div style="background:#161b22;border:1px solid #30363d;
                        border-radius:8px;padding:12px 16px;margin:6px 0;">
                <div style="font-family:Rajdhani,sans-serif;font-weight:600;color:#e6edf3;">
                    {icon} {claim.get('claim', '')}
                </div>
                <div style="color:#8b949e;font-size:0.88rem;margin-top:4px;">
                    {claim.get('reality', '')}
                </div>
                <div style="margin-top:6px;">
                    <span style="background:#21262d;color:{color};border-radius:4px;
                                 padding:2px 10px;font-size:0.78rem;
                                 font-family:Share Tech Mono,monospace;">{match}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_analysis(analysis: dict) -> None:
    """Render the full LLM analysis section: score, verdict, claims, pros/cons, flags."""
    score   = int(analysis.get("truthfulness_score", 5))
    verdict = analysis.get("verdict", "")

    # ── Score + Verdict row ────────────────────────────────────────────────────
    score_col, verdict_col = st.columns([1, 3])
    with score_col:
        st.markdown('<div class="section-accent">TRUTHFULNESS SCORE</div>', unsafe_allow_html=True)
        render_score(score)
    with verdict_col:
        st.markdown('<div class="section-accent">VERDICT</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div style="font-family:Rajdhani,sans-serif;font-size:1.15rem;'
            f'color:#e6edf3;margin-top:8px;">{verdict}</div>',
            unsafe_allow_html=True,
        )

    # ── Consumer Summary ───────────────────────────────────────────────────────
    summary = analysis.get("summary", "")
    if summary:
        st.markdown(
            f'<div class="info-box" style="margin-top:12px;">'
            f'<div class="section-accent" style="margin-bottom:8px;">📋 CONSUMER SUMMARY</div>'
            f'<div style="color:#c9d1d9;line-height:1.7;">{summary}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ── Key Claims ─────────────────────────────────────────────────────────────
    claims = analysis.get("key_claims", [])
    if claims:
        st.markdown("#### 🔎 Key Claim Analysis")
        render_key_claims(claims)

    # ── Pros & Cons ────────────────────────────────────────────────────────────
    pros = analysis.get("pros", [])
    cons = analysis.get("cons", [])
    if pros or cons:
        pro_col, con_col = st.columns(2)
        with pro_col:
            st.markdown("#### ✅ Real Pros")
            for pro in pros:
                st.markdown(f'<div style="color:#3fb950;margin:4px 0;">▸ {pro}</div>', unsafe_allow_html=True)
        with con_col:
            st.markdown("#### ❌ Real Cons")
            for con in cons:
                st.markdown(f'<div style="color:#f85149;margin:4px 0;">▸ {con}</div>', unsafe_allow_html=True)

    # ── Red Flags ──────────────────────────────────────────────────────────────
    red_flags = analysis.get("red_flags", [])
    if red_flags:
        flags_html = "".join(f"<li style='margin:4px 0;'>{f}</li>" for f in red_flags)
        st.markdown(
            f'<div class="warn-box">'
            f'<div class="section-accent" style="margin-bottom:8px;">🚩 RED FLAGS DETECTED</div>'
            f'<ul style="margin:0;padding-left:20px;color:#f0883e;">{flags_html}</ul>'
            f'</div>',
            unsafe_allow_html=True,
        )

    return score  # propagated to the recommender decision


def render_prompt_debug(game_name: str, description: str, reviews: list[dict]) -> None:
    """Show the exact prompts sent to Gemini inside a collapsible expander."""
    with st.expander("🔬 View Full Prompt Sent to Gemini"):
        st.markdown("**System Prompt:**")
        st.code(SYSTEM_PROMPT, language="text")
        st.markdown("**User Prompt (first 3 reviews shown):**")
        st.code(build_user_prompt(game_name, description, reviews[:3]), language="text")


def render_game_card(row: pd.Series, rank: int) -> None:
    """Render a single recommended game as a styled card."""
    tags      = list((row.get("user_tags") or {}).keys())[:6]
    genres    = ", ".join(row.get("genres") or [])
    rec_count = row["recommendations"]
    rec_k     = f"{rec_count // 1000}K" if rec_count >= 1000 else str(rec_count)
    meta      = row["metacritic"] if row["metacritic"] > 0 else "N/A"
    tag_pills = "".join(f'<span class="tag-pill">{t}</span>' for t in tags)
    price     = f"${row['price']:.2f}" if pd.notna(row.get("price")) and row.get("price") else "Free / N/A"
    desc      = str(row.get("description", ""))
    snippet   = desc[:220] + ("…" if len(desc) > 220 else "")

    st.markdown(
        f"""
        <div class="game-card">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;">
                <div>
                    <span style="color:#8b949e;font-family:Share Tech Mono,monospace;font-size:0.8rem;">#{rank}</span>
                    <div class="game-title">{row['name']}</div>
                    <div class="game-meta">{genres} &nbsp;|&nbsp; {price}</div>
                </div>
                <div style="text-align:right;">
                    <div style="font-family:Share Tech Mono,monospace;color:#3fb950;font-size:1.1rem;">👍 {rec_k}</div>
                    <div style="font-family:Share Tech Mono,monospace;color:#58a6ff;font-size:0.9rem;">Meta: {meta}</div>
                </div>
            </div>
            <div style="margin:10px 0 6px;">{tag_pills}</div>
            <div style="font-size:0.85rem;color:#8b949e;line-height:1.5;">{snippet}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_recommendations(
    df:                  pd.DataFrame,
    game:                pd.Series,
    score:               int,
    low_score_threshold: int,
) -> None:
    """Decide whether to show recommendations and render them."""
    show_recs = score <= low_score_threshold

    st.markdown("## 🎯 Game Recommendations")

    if not show_recs:
        col_msg, col_btn = st.columns([4, 1])
        with col_msg:
            st.markdown(
                f'<div class="success-box">'
                f'This game scored <strong>{score}/10</strong> — it appears to be '
                f'well-represented by its description. '
                f'Recommendations are auto-triggered for scores ≤ {low_score_threshold}.'
                f'</div>',
                unsafe_allow_html=True,
            )
        with col_btn:
            show_recs = st.button("Show Anyway", use_container_width=True)
    else:
        st.markdown(
            f'<div class="warn-box">'
            f'⚠️ Score of <strong>{score}/10</strong> is below the threshold of '
            f'{low_score_threshold}. Here are {MAX_ALTERNATIVES} better-rated '
            f'alternatives with similar tags/genres.'
            f'</div>',
            unsafe_allow_html=True,
        )

    if show_recs:
        with st.spinner("🔍 Finding similar, better-rated games…"):
            alts = recommend_alternatives(df, game, n=MAX_ALTERNATIVES)

        if alts.empty:
            st.info("No suitable alternatives found in the current dataset.")
        else:
            for rank, (_, row) in enumerate(alts.iterrows(), 1):
                render_game_card(row, rank)


# ═════════════════════════════════════════════════════════════════════════════
# MAIN ORCHESTRATOR
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """
    Top-level app flow:
      1. Render page header
      2. Load dataset silently in the background
      3. Render sidebar with dataset stats
      4. Accept game query + ANALYZE button
      5. Find game in dataset
      6. Fetch Steam reviews (steam_api)
      7. Call LLM for analysis (ai_engine)
      8. Render analysis results
      9. Render recommendations (recommender)
    """

    # ── Page header ───────────────────────────────────────────────────────────
    st.markdown(
        """
        <div style="text-align:center;padding:10px 0 4px;">
            <h1>🎮 STEAM TRUTHFULNESS ANALYZER</h1>
            <p style="color:#8b949e;font-family:Share Tech Mono,monospace;
                      font-size:0.9rem;letter-spacing:2px;">
                AI-POWERED GAME DESCRIPTION vs. REALITY CHECK
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    # ── Dataset loading BEFORE rendering sidebar ──────────────────────────────
    # We load the dataset using the default path from config first.
    if not Path(DEFAULT_JSONL_PATH).exists():
        st.error(
            f"❌ Dataset not found at `{DEFAULT_JSONL_PATH}`. "
            "Please place the file in the working directory."
        )
        st.stop()

    with st.spinner("📦 Loading Steam dataset…"):
        df = load_dataset(DEFAULT_JSONL_PATH)

    # ── Sidebar (Rendered ONLY ONCE, now with data) ───────────────────────────
    api_key, jsonl_path, low_score_threshold = render_sidebar(df)

    # ── Search bar ────────────────────────────────────────────────────────────
    col_input, col_btn = st.columns([5, 1])
    with col_input:
        game_query = st.text_input(
            "🔍 Enter a Steam game name",
            placeholder="e.g.  Counter-Strike,  Cyberpunk 2077,  Hollow Knight…",
            label_visibility="collapsed",
        )
    with col_btn:
        analyze_btn = st.button("ANALYZE", use_container_width=True)

    # ✅ FIX: Store the active search in session_state so it survives reruns
    if analyze_btn and game_query.strip():
        st.session_state.active_query = game_query.strip()

    # ── Show landing screen until the user submits ────────────────────────────
    # ✅ FIX: Check session_state instead of the button press
    if "active_query" not in st.session_state or not st.session_state.active_query:
        st.markdown(
            """
            <div class="info-box" style="margin-top:30px;text-align:center;">
                <div style="font-family:Rajdhani,sans-serif;font-size:1.3rem;
                            font-weight:600;color:#e6edf3;">How it works</div>
                <div style="color:#8b949e;margin-top:8px;font-size:0.9rem;line-height:1.8;">
                    1. Enter a Steam game name above<br>
                    2. We fetch real player reviews from Steam's API<br>
                    3. Gemini compares official promises vs. player reality<br>
                    4. If the score is low, we suggest better alternatives from the dataset
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    if not api_key:
        st.error("🔑 Please enter your Google Gemini API key in the sidebar.")
        return

# ── Step 1: Find game ─────────────────────────────────────────────────────
    # ✅ FIX: Use the query stored in session_state
    game = find_game(df, st.session_state.active_query)
    if game is None:
        st.error(
            f'🔍 **"{st.session_state.active_query}"** was not found in the dataset.\n\n'
            "Try a different spelling or a partial name."
        )
        st.stop()

    render_game_header(game)
    st.divider()

    description = str(game.get("description") or "No description available.")

    # ── Step 2: Fetch reviews ─────────────────────────────────────────────────
    with st.spinner("🌐 Fetching Steam reviews…"):
        try:
            reviews = fetch_reviews(int(game["appid"]))
        except ReviewFetchError as exc:
            st.warning(f"⚠️ {exc}")
            reviews = []

    render_reviews_section(reviews)
    st.divider()

    # ── Step 3: LLM analysis ──────────────────────────────────────────────────
    st.markdown("## 🤖 AI Truthfulness Analysis")

    with st.spinner("🧠 Gemini is analyzing the game…"):
        try:
            analysis = analyze_with_llm(api_key, game["name"], description, reviews)
        except ValueError:
            st.error("🔑 Invalid API key. Please check your Gemini key in the sidebar.")
            st.stop()
        except AnalysisError as exc:
            st.error(f"⚠️ Analysis failed: {exc}")
            st.stop()

    # ── Step 4: Render analysis ───────────────────────────────────────────────
    score = render_analysis(analysis)

    render_prompt_debug(game["name"], description, reviews)
    st.divider()

    # ── Step 5: Recommendations ───────────────────────────────────────────────
    render_recommendations(df, game, score, low_score_threshold)

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()