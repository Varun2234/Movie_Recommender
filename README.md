# Movie Recommendation Engine

Content-based movie recommendations using TF-IDF and cosine similarity.

## How It Works

| File                | Function                                                           |
| ------------------- | ------------------------------------------------------------------ |
| `data_loader.py`    | Loads CSVs, merges data, extracts genres/keywords/cast/director    |
| `feature_engine.py` | Creates TF-IDF vectors (5000 features), computes similarity matrix |
| `recommender.py`    | Finds similar movies, supports hybrid scoring                      |
| `api.py`            | FastAPI server with endpoints                                      |
| `cli.py`            | Command-line interface                                             |

## Commands

```bash
# Setup
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt

# Tests
python -m pytest tests/ -v

# CLI
python -m src.cli --movie "The Dark Knight" --count 5
python -m src.cli --genre "Sci-Fi" --count 5
python -m src.cli --movie "Inception" --hybrid --count 5

# API
python -m uvicorn src.api:app --reload
curl http://localhost:8000/api/health
curl "http://localhost:8000/api/recommend?movie=Inception&count=3"
# Docs: http://localhost:8000/docs
```
