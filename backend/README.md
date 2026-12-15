# Research-X Backend API

FastAPI backend for the Research-X multilingual paper discovery system: it expands a query into several languages, searches the web for each, merges the results and ranks them with an MMR diversity-aware re-ranker.

## Architecture

- **Framework**: FastAPI with async/await
- **Search**: DuckDuckGo via `langchain-community`
- **LLM**: Google Gemini (`langchain-google-genai`) for query translation, batch translation, cluster labels and summaries
- **Embeddings**: `all-MiniLM-L6-v2` through `sentence-transformers`, loaded lazily
- **Ranking / clustering**: NumPy, scikit-learn (KMeans), TF-IDF keywords
- **Cache**: Redis, falling back to fakeredis, then to a plain dict
- **Rate limiting**: slowapi, 60 requests/minute per IP

There is no database yet. `MONGODB_URL`, `SEMANTIC_SCHOLAR_API_KEY`, `CORE_API_KEY` and `ARXIV_API_URL` exist in `app/core/config.py`, but no code reads them: search currently goes through DuckDuckGo only.

## Project structure

```
backend/
├── app/
│   ├── main.py                  # FastAPI app, middleware, rate limiter, /api/metrics
│   ├── core/
│   │   ├── config.py            # environment-driven settings
│   │   ├── logging.py           # logging setup
│   │   └── middleware.py        # request latency logging
│   ├── routers/
│   │   ├── health.py            # GET /health
│   │   ├── search.py            # POST /api/search/
│   │   ├── research.py          # POST /api/research/process, /api/research/translate-url
│   │   └── insights.py          # POST /api/data/insights, /api/data/suggest
│   └── services/
│       ├── research_agent.py    # multilingual search pipeline
│       ├── ranking_service.py   # SemanticRanker, DiversityRanker (MMR), HybridRanker
│       ├── clustering_service.py# KMeans topic clustering
│       ├── nlp_service.py       # TF-IDF keyword extraction
│       ├── embedding_service.py # sentence-transformers wrapper
│       └── cache_service.py     # Redis / in-memory response cache
├── experiments/                 # experiment runner, dataset, graph generation
├── scripts/                     # experiment and manual test scripts
├── tests/                       # pytest suite
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## Setup

### Prerequisites

- Python 3.11
- A Google API key for the LLM features (query translation, cluster labels, summaries). Without it the multilingual pipeline degrades to English-only search.

### Installation

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate     # Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file (see `.env.example`):
```
DEBUG=True
GOOGLE_API_KEY=your_key_here
DEBUG_RANKING=True
```

4. Run the server:
```bash
uvicorn app.main:app --reload
```

The API is then available at `http://localhost:8000`, with interactive docs at `/docs`.

## Endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/api/search/` | Multilingual search with HMDR ranking and topic clustering |
| POST | `/api/research/process` | Search for one article and translate it |
| POST | `/api/research/translate-url` | Fetch a URL and translate its content |
| POST | `/api/data/insights` | Language and topic insights for a query |
| POST | `/api/data/suggest` | Related query suggestions |
| GET | `/api/metrics` | Service and model status |

`POST /api/search/` accepts `query`, `preferred_language`, `limit`, `offset` and `lambda_param`. `lambda_param` sets the relevance/diversity balance of the re-ranker: `1.0` ranks on relevance alone, `0.0` on diversity alone, and the default is `0.65`.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

The ranking tests pass fixed embedding vectors, so they do not download the sentence-transformers model.
