# 🎮 Steam Truthfulness Analyzer

![Python Version](https://img.shields.io/badge/python-3.9%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35.0%2B-FF4B4B)
![Google Gemini](https://img.shields.io/badge/AI-Google%20Gemini-orange)

An AI-powered consumer-protection web application that acts as a reality check for gamers. By comparing a game's official marketing description against real, live player reviews, this tool uses Google's Gemini API to evaluate whether the developer's promises match the actual player experience.

If a game is found to be misleading, the built-in recommendation engine automatically suggests higher-rated alternatives with similar genres and tags.

---

## ✨ Key Features

- **🧠 AI Truthfulness Analysis**: Utilizes `gemini-2.0-flash` to analyze the delta between marketing claims and lived player experiences, assigning a Truthfulness Score (1-10).
- **🌐 Live Review Fetching**: Pulls the most "helpful" English reviews directly from the official Steam Reviews API with built-in retry and exponential backoff logic.
- **🎯 Smart Recommender System**: Automatically suggests up to 3 similar, higher-quality games if a game's Truthfulness Score falls below the configured threshold (default: 6). 
- **📊 Offline Dataset Processing**: Quickly searches and parses game metadata from a localized JSONL dataset (`steam_games_enriched.jsonl`).
- **🎨 Custom Dark UI**: Built with Streamlit but heavily customized with custom CSS for a modern, gaming-oriented aesthetic.

---

## 📁 Project Architecture

The codebase is modular, separating UI logic from data processing and API communication.

| File | Responsibility |
| :--- | :--- |
| **`app.py`** | Main entry point. Handles UI rendering and session management. |
| **`ai_engine.py`** | Handles LLM integration, prompt engineering, and parsing. |
| **`steam_api.py`** | Manages communication with the Steam Reviews API. |
| **`recommender.py`** | Logic for calculating alternative game recommendations. |
| **`data_handler.py`** | Responsible for loading and searching the local JSONL dataset. |
| **`config.py`** | Stores magic numbers, API parameters, and global CSS theme. |
| **`requirements.txt`** | Lists the required Python dependencies. |

---

## 🚀 Installation & Setup

### 1. Clone the Repository
```bash
git clone [https://github.com/yourusername/steam-truthfulness-analyzer.git](https://github.com/yourusername/steam-truthfulness-analyzer.git)
cd steam-truthfulness-analyzer