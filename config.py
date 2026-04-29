"""
config.py
─────────
Central configuration file.
All magic numbers, API parameters, and the CSS theme live here.
Any module that needs a constant imports it from this file —
never hard-codes it inline.
"""

# ── Dataset ────────────────────────────────────────────────────────────────────
DEFAULT_JSONL_PATH: str = "steam_games_enriched.jsonl"

# ── Recommender ────────────────────────────────────────────────────────────────
LOW_SCORE_THRESHOLD: int = 6   # scores ≤ this trigger the recommender
MAX_ALTERNATIVES:    int = 3   # how many alternative games to return

# ── Steam Reviews API ──────────────────────────────────────────────────────────
STEAM_REVIEWS_URL: str = "https://store.steampowered.com/appreviews/{appid}?json=1"
STEAM_REVIEWS_PARAMS: dict = {
    "filter":        "helpful",
    "language":      "english",
    "num_per_page":  20,
    "review_type":   "all",
    "purchase_type": "all",
}
REVIEWS_FETCH_RETRIES: int = 3

# ── LLM / Prompt ──────────────────────────────────────────────────────────────
GEMINI_MODEL:    str = "gemini-2.0-flash"
GEMINI_MAX_TOKENS: int = 1800
REVIEW_CHAR_LIMIT:  int = 400   # characters per review sent to the LLM
PROMPT_MAX_REVIEWS: int = 15    # max reviews included in the prompt

# ── CSS Theme ──────────────────────────────────────────────────────────────────
CSS_STYLES: str = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;600;700&family=Share+Tech+Mono&family=Inter:wght@300;400;500&display=swap');

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0d0f14;
    color: #c9d1d9;
}
.stApp { background: #0d0f14; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #12151e 0%, #0d0f14 100%);
    border-right: 1px solid #21262d;
}

/* ── Headers ── */
h1 { font-family: 'Rajdhani', sans-serif !important; font-weight: 700 !important;
     font-size: 2.6rem !important; letter-spacing: 2px !important;
     background: linear-gradient(90deg, #58a6ff, #a371f7);
     -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
h2, h3 { font-family: 'Rajdhani', sans-serif !important; font-weight: 600 !important;
          letter-spacing: 1px !important; color: #e6edf3 !important; }

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: #161b22; border: 1px solid #30363d;
    border-radius: 10px; padding: 16px !important;
}
[data-testid="metric-container"] label {
    color: #8b949e !important; font-size: 0.78rem !important;
    text-transform: uppercase; letter-spacing: 1px;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #58a6ff !important; font-family: 'Share Tech Mono'; font-size: 2rem !important;
}

/* ── Inputs ── */
.stTextInput input {
    background: #161b22 !important; border: 1px solid #30363d !important;
    border-radius: 8px !important; color: #e6edf3 !important;
    font-family: 'Inter', sans-serif !important;
}
.stTextInput input:focus {
    border-color: #58a6ff !important;
    box-shadow: 0 0 0 3px rgba(88,166,255,0.15) !important;
}

/* ── Buttons ── */
.stButton button {
    background: linear-gradient(135deg, #238636, #2ea043) !important;
    color: white !important; border: none !important; border-radius: 8px !important;
    font-family: 'Rajdhani', sans-serif !important; font-weight: 600 !important;
    font-size: 1rem !important; letter-spacing: 1px !important;
    padding: 0.5rem 1.5rem !important; transition: all 0.2s !important;
}
.stButton button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 15px rgba(46,160,67,0.4) !important;
}

/* ── Expanders ── */
.streamlit-expanderHeader {
    background: #161b22 !important; border: 1px solid #21262d !important;
    border-radius: 8px !important; color: #e6edf3 !important;
    font-family: 'Rajdhani', sans-serif !important; font-weight: 600 !important;
}
.streamlit-expanderContent {
    background: #0d1117 !important; border: 1px solid #21262d !important;
}

/* ── Score badge ── */
.score-badge {
    display: inline-block; padding: 6px 18px; border-radius: 20px;
    font-family: 'Share Tech Mono', monospace; font-size: 1.8rem; font-weight: 700;
    margin: 8px 0;
}
.score-high { background: #1a3a2a; color: #3fb950; border: 1px solid #2ea043; }
.score-mid  { background: #3a2e14; color: #d29922; border: 1px solid #9e6a03; }
.score-low  { background: #3a1a1a; color: #f85149; border: 1px solid #da3633; }

/* ── Info / warning / success boxes ── */
.info-box {
    background: #0c1929; border: 1px solid #1f4068;
    border-radius: 10px; padding: 16px 20px; margin: 12px 0;
}
.warn-box {
    background: #1e1a0f; border: 1px solid #6e4c0a;
    border-radius: 10px; padding: 16px 20px; margin: 12px 0;
}
.success-box {
    background: #0d1f16; border: 1px solid #1a4a2a;
    border-radius: 10px; padding: 16px 20px; margin: 12px 0;
}

/* ── Game card ── */
.game-card {
    background: #161b22; border: 1px solid #30363d; border-radius: 12px;
    padding: 20px; margin: 10px 0; transition: border-color 0.2s;
}
.game-card:hover { border-color: #58a6ff; }
.game-title { font-family: 'Rajdhani', sans-serif; font-size: 1.3rem; font-weight: 700; color: #58a6ff; }
.game-meta  { font-family: 'Share Tech Mono', monospace; font-size: 0.78rem; color: #8b949e; }
.tag-pill   {
    display: inline-block; background: #21262d; color: #8b949e;
    border-radius: 4px; padding: 2px 8px; font-size: 0.72rem; margin: 2px;
}

/* ── Divider ── */
hr { border-color: #21262d !important; }

/* ── Scrollable review box ── */
.review-scroll {
    max-height: 280px; overflow-y: auto;
    background: #0d1117; border: 1px solid #21262d; border-radius: 8px;
    padding: 12px; font-size: 0.85rem; line-height: 1.6;
}
.review-scroll::-webkit-scrollbar { width: 6px; }
.review-scroll::-webkit-scrollbar-track { background: #161b22; }
.review-scroll::-webkit-scrollbar-thumb { background: #30363d; border-radius: 3px; }

/* ── Section header accent ── */
.section-accent {
    border-left: 3px solid #58a6ff; padding-left: 12px;
    font-family: 'Rajdhani', sans-serif; font-size: 1.1rem;
    font-weight: 600; color: #e6edf3; text-transform: uppercase; letter-spacing: 1px;
}
</style>
"""
