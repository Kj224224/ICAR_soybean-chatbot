<!-- QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public. -->
# ICAR RAG Prototype - Agricultural Knowledge Retrieval System

> [!WARNING]
> QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.

## Overview

This prototype implements a Retrieval-Augmented Generation (RAG) pipeline for soybean agricultural advisory queries using FAISS vector search, BM25 lexical retrieval, and optional Mistral-7B generation via Ollama. For research organizations such as ICAR, RAG is preferable to fine-tuning because crop advisories and pest recommendations change seasonally; updating the vector index requires minutes without retraining weights and keeps outputs grounded in source documents.

Quick Demo Version - Prototype Only. This is a lightweight demo designed to run in under 2 minutes without GPU / Ollama. Uses Mock LLM by default. To enable full Mistral-7B, set USE_MOCK_LLM=False.

## Architecture

```text
PDF -> Chunk -> Embed -> FAISS -> Retrieve -> Mistral-7B (or MockLLM) -> Answer
```

1. **Ingestion (`src/ingestion.py`)**: Extracts page-level text from PDF files using `pdfplumber` and splits text into configurable overlapping chunks (`CHUNK_SIZE`, `CHUNK_OVERLAP`).
2. **Embedding (`src/embedding.py`)**: Generates normalized 384-dimensional dense vectors using `paraphrase-multilingual-MiniLM-L12-v2`.
3. **Retrieval (`src/retrieval.py`)**: Combines FAISS inner-product search and BM25 lexical search via Reciprocal Rank Fusion (RRF), followed by optional CrossEncoder reranking.
4. **Generation (`src/generation.py`)**: Uses `MockLLM` (`USE_MOCK_LLM=True` by default) to return `"Based on retrieved soybean documents: [chunk 1] + [chunk 2]"`, or queries Mistral-7B via Ollama when `USE_MOCK_LLM=False`.

## Tech Stack

- **Language**: Python 3.10+
- **Vector Index**: `faiss-cpu` (`IndexFlatIP`) + `rank-bm25`
- **Embeddings & Reranking**: `sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`, `ms-marco-MiniLM-L-6-v2`)
- **LLM Integration**: `MockLLM` (Quick Demo Version default) / Mistral-7B via Ollama REST API
- **PDF Parsing**: `pdfplumber`
- **Testing**: `pytest`

<!-- QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public. -->

## How to Run

### 1. Setup Environment

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Quick Demo Version - Prototype Only. This is a lightweight demo designed to run in under 2 minutes without GPU / Ollama. Uses Mock LLM by default. To enable full Mistral-7B, set USE_MOCK_LLM=False.

### 2. Ingest Synthetic PDFs and Query

Six synthetic agricultural PDFs (130 chunks: 100 soybean + 30 wheat/rice distractors) and 20 evaluation questions (`data/eval_qa.json`) are included in `data/`:

```bash
python main.py --ingest --docs data
python main.py --query "What is the recommended soybean seed rate?"
python main.py
```

### 3. Run Retrieval Evaluation and Unit Tests

```bash
python eval.py
pytest -v
```

## Results

> **Quick Demo Version:** Evaluated in offline mode (`python eval.py --offline`) using HashEmbedder for fast demo without downloading models. Retrieval-only evaluation. Reranker disabled in offline mode.

| Method | Hit@1 | Hit@5 | MRR | Notes |
|---|---|---|---|---|
| Baseline (BM25 Only) | 0.85 | 0.95 | 0.90 | Lexical only, 130 chunks, 20 questions |
| RAG Pipeline - Soybean Chatbot (BM25 + FAISS) | 0.80 | 0.95 | 0.88 | HashEmbedder in offline mode, reranker disabled |

**Breakdown by Difficulty (Soybean Chatbot):**
| Difficulty | Hit@1 | Hit@5 | MRR |
|---|---|---|---|
| Easy | 0.57 | 0.86 | 0.71 |
| Medium | 0.86 | 1.00 | 0.93 |
| Hard | 1.00 | 1.00 | 1.00 |

> Note: Offline HashEmbedder does not capture semantics like the real 384-dim `paraphrase-multilingual-MiniLM-L12-v2` model. For real evaluation, run `python eval.py` (without --offline). Results on this small synthetic corpus (130 chunks) are for pipeline verification only, not production accuracy.

Evaluated in Quick Demo Version (Mock LLM mode) - Retrieval-only evaluation.

## Limitations

- **Demo Scope**: Quick Demo Version - Prototype Only. This is a lightweight demo designed to run in under 2 minutes without GPU / Ollama. Uses Mock LLM by default. To enable full Mistral-7B, set USE_MOCK_LLM=False.
- **Synthetic Benchmark**: Reported retrieval metrics are measured on a 130-chunk synthetic agronomy corpus rather than confidential production ICAR documents.
- **Scanned PDFs**: Text extraction assumes machine-readable PDFs; image-only scans require an external OCR pass prior to ingestion.

---
> **Disclaimer / NDA Notice:**
> This repository contains a PROTOTYPE / REPRODUCTION built for demonstration and academic purposes only.
> The actual production build developed during the ICAR internship is NOT publicly available due to a Non-Disclosure Agreement (NDA) with ICAR and data privacy restrictions on internal agricultural datasets.
> The code, sample documents, and evaluation data in this repo are synthetic / publicly available samples used to reproduce the same RAG architecture. No confidential ICAR data, internal documents, or production credentials are included.

<!-- QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public. -->
