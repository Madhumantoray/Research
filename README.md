# Research-X

Multilingual academic paper discovery. Research-X takes one English query, expands it into several languages with an LLM, searches in parallel, and re-ranks the combined results so you see relevant papers from different languages and sources instead of near-duplicates.

Full write-up of the method: [PAPER.md](PAPER.md)

## How it works

1. **Multilingual query generation.** Gemini 2.0 Flash (via LangChain) produces equivalent queries in other languages.
2. **Parallel search.** The queries run concurrently in ten languages and results are merged and de-duplicated.
3. **Embeddings.** Titles and snippets are embedded with `all-MiniLM-L6-v2` (sentence-transformers). That model is trained on English, so non-English titles are compared approximately: the multilingual coverage comes from searching in ten languages, not from a cross-lingual encoder.
4. **Hybrid ranking.** `HybridRanker` ranks the whole candidate set, combining semantic similarity to the query with a Maximal Marginal Relevance diversity penalty:
   `score = lambda * sim(query, doc) - (1 - lambda) * max sim(doc, already selected)`
   Default `lambda = 0.65`, adjustable per request (`lambda_param`). Ranking runs on the retrieved titles and snippets, before translation.
5. **Pagination and translation.** The ranked list is paginated with `offset`/`limit`, and that page is translated into the requested language with Gemini.
6. **Topic clustering.** KMeans on the embeddings, TF-IDF keywords per cluster, Gemini-generated cluster labels.
7. **Explainability.** When `DEBUG_RANKING=True`, responses include semantic score, diversity score, a confidence band and a short reason per result.

## Tech stack

- Backend: Python 3.11, FastAPI, Uvicorn/Gunicorn, sentence-transformers, scikit-learn, LangChain + Google Gemini, Redis (falls back to in-memory fakeredis), slowapi rate limiting (60 requests/min per IP)
- Frontend: Next.js, React, TypeScript, Tailwind CSS, Recharts
- Deploy config: `render.yaml` (backend on Render)

## Project structure

```
backend/
  app/
    main.py            FastAPI app, middleware, rate limiter, /api/metrics
    core/              config, logging, latency middleware
    routers/           search, research, insights, health
    services/          ranking, clustering, embedding, nlp, cache, research agent
  experiments/         experiment_runner.py, generate_graphs.py, test_dataset.json
  scripts/             run_experiments.py, dataset.json, test scripts
frontend/
  app/  components/  lib/  types/
PAPER.md
render.yaml
```

## Getting started

### Backend

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env     # then fill in your keys
uvicorn app.main:app --reload --port 8000
```

API docs: http://localhost:8000/docs

### Tests

```bash
cd backend
pip install -r requirements-dev.txt
python -m pytest tests -q
```

The ranking tests pass fixed embedding vectors, so they run without downloading the sentence-transformers model.

### Frontend

```bash
cd frontend
npm install
echo "NEXT_PUBLIC_API_URL=http://localhost:8000" > .env.local
npm run dev
```

Open http://localhost:3000

## Configuration

| Variable | Purpose |
|---|---|
| `GOOGLE_API_KEY` | Gemini (query translation, cluster labels, summaries) |
| `SEMANTIC_SCHOLAR_API_KEY`, `CORE_API_KEY` | Optional academic source keys |
| `MONGODB_URL` | MongoDB connection string (default `mongodb://localhost:27017`) |
| `CORS_ORIGINS` | Comma-separated allowed origins |
| `DEBUG_RANKING` | Include ranking scores and reasons in responses |

## API

| Method | Path | What it does |
|---|---|---|
| POST | `/api/search/` | Multilingual search with ranking and clustering |
| POST | `/api/research/process` | Search and process a topic with the research agent |
| POST | `/api/research/translate-url` | Fetch and translate an article |
| POST | `/api/data/insights` | Insights for a query |
| POST | `/api/data/suggest` | Query suggestions |
| GET | `/api/metrics` | Service and model status |

## Experiments

`backend/experiments/experiment_runner.py` compares four variants (English-only, translated-to-English, multilingual without ranking, multilingual with HybridRanker) on diversity, relevance, novelty and latency, and reports mean, standard deviation, min and max. `backend/scripts/run_experiments.py` and `generate_graphs.py` produce the plots.

## Limitations

- Results depend on web search coverage and on Gemini translation quality.
- The embedding model is English (`all-MiniLM-L6-v2`), so similarity scores for non-English titles and snippets are approximate. The pipeline works around this by searching in many languages rather than by using a cross-lingual encoder; a multilingual model is future work.
- Relevance in the experiments is measured with embedding similarity or an LLM judge, not a human-labelled benchmark.
- Requires a Google API key for the LLM features.
