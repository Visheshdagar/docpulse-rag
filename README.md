# DocPulse RAG

![CI](https://github.com/Visheshdagar/docpulse-rag/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue.svg)

**Production-style Hybrid Retrieval-Augmented Generation (RAG) & Document QA API** built with FastAPI, Pydantic v2, heading-aware chunking, Okapi BM25, sublinear TF-IDF cosine retrieval, Reciprocal Rank Fusion (RRF), citation-grounded synthesis, and an automated evaluation harness.

> **[Try the Live Interactive Demo →](https://visheshdagar.github.io/docpulse-rag/)** (runs in-browser with zero cold start)

## Architecture

```mermaid
flowchart LR
    D["Markdown Corpus"] --> C["Heading-Aware Chunker<br/>(90 words, 20 overlap)"]
    C --> B["Okapi BM25 Index<br/>(k1=1.5, b=0.75)"]
    C --> V["TF-IDF Vector Index<br/>(sublinear TF, L2 norm)"]
    Q["User Query"] --> B
    Q --> V
    B --> R["Reciprocal Rank Fusion<br/>(RRF, k=60)"]
    V --> R
    R --> G["Grounded Synthesizer<br/>(Extractive or OpenAI/Gemini)"]
    G --> O["Cited Answer [S1][S2]<br/>+ Abstention Guard"]
```

## Key Features

- **Heading-Aware Overlapping Chunking:** Preserves markdown section context across sliding word windows (`chunk_size=90`, `overlap=20`).
- **True Hybrid Retrieval:** Combines **Okapi BM25** lexical scoring and **sublinear TF-IDF cosine** vector scoring via **Reciprocal Rank Fusion (RRF, k=60)**.
- **Hallucination / Abstention Guard:** Refuses to answer when retrieval evidence falls below confidence threshold (`min_confidence=0.08`).
- **Inline Citation Grounding:** Every synthesized claim carries traceable `[S1]`, `[S2]` source markers linked to `chunk_id`, document title, section, and exact score breakdown.
- **Pluggable LLM Adapter:** Runs **zero-API-key** out of the box with extractive grounded synthesis; optionally switches to OpenAI or Gemini via `DOCPULSE_LLM_PROVIDER=openai|gemini`.
- **Automated Evaluation Harness:** Reports `Recall@1`, `Recall@K`, `MRR`, `Keyword Coverage`, and average latency across all three retrieval modes.
- **Dynamic Ingestion API:** Live `POST /ingest` and `DELETE /documents/{doc_id}` endpoints rebuild the index cleanly without downtime.

## Offline Benchmark Results

Evaluated on the bundled 6-document engineering handbook corpus and 12 ground-truth queries (`eval/qa_benchmark.json`) using `python -m docpulse.evaluate --mode all`:

| Mode | Recall@1 | Recall@3 | MRR | Keyword Coverage | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 100.00% | 100.00% | 1.0000 | 100.00% | 0.149 ms |
| `vector` | 100.00% | 100.00% | 1.0000 | 100.00% | 0.135 ms |
| `hybrid` | 100.00% | 100.00% | 1.0000 | 100.00% | 0.133 ms |

*Note: This bundled corpus is compact and domain-distinct to serve as a fast CI regression benchmark. Extending `eval/qa_benchmark.json` with adversarial paraphrased queries highlights RRF's tie-breaking and robustness advantages over single-signal retrieval.*

## Quickstart

```bash
git clone https://github.com/Visheshdagar/docpulse-rag.git
cd docpulse-rag
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run tests
PYTHONPATH=src pytest -v

# Run evaluation benchmark
PYTHONPATH=src python -m docpulse.evaluate --mode all

# Start FastAPI server (Swagger UI at http://127.0.0.1:8000/docs)
PYTHONPATH=src uvicorn docpulse.api:app --reload
```

### Docker

```bash
docker build -t docpulse-rag .
docker run -p 8000:8000 docpulse-rag
```

### Optional LLM Synthesis

```bash
export DOCPULSE_LLM_PROVIDER=gemini   # or "openai"
export GEMINI_API_KEY=your_key_here   # or OPENAI_API_KEY
```

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Service health + indexed document/chunk counts |
| `GET` | `/stats` | Index configuration, vocabulary size, and provider |
| `GET` | `/documents` | List indexed documents and chunk counts |
| `POST` | `/ingest` | Ingest or update a markdown document and re-index |
| `DELETE` | `/documents/{doc_id}` | Delete a document from the index |
| `POST` | `/query` | Run `bm25`, `vector`, or `hybrid` RAG query with citations |
| `GET` | `/evaluate` | Run the automated benchmark and return JSON metrics |

### Example Request

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What triggers an automated canary rollback?", "top_k": 3, "mode": "hybrid"}'
```

## Author

**Vishesh Dagar** · [Portfolio](https://visheshdagar.github.io) · [GitHub](https://github.com/Visheshdagar) · [LinkedIn](https://www.linkedin.com/in/vishesh-dagar-76a21b374)
