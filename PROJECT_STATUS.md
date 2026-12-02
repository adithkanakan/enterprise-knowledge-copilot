# Enterprise Knowledge Copilot — Project Status

**Last updated:** 2 December 2026

**Current state:** Core RAG implementation, FAISS index pipeline, development retrieval evaluation, 20-question RAGAS baseline, application smoke testing, and interaction logging verification are complete. Held-out evaluation and final quality improvements remain outstanding.

## 1. Project Overview

Enterprise Knowledge Copilot is an evidence-based IT Helpdesk assistant built using Retrieval-Augmented Generation (RAG).

The system retrieves relevant passages from enterprise technical documentation and uses Google Gemini to generate answers grounded in the retrieved evidence.

### Technology Stack

- Python
- Streamlit
- LangChain
- Google Gemini 3.5 Flash
- Sentence Transformers (`all-MiniLM-L6-v2`)
- Hugging Face
- FAISS
- RAGAS 0.4.3
- Ollama with Qwen 2.5 3B for local evaluation

### Core Objectives

- Ingest enterprise technical documentation.
- Retrieve relevant evidence for user queries.
- Generate answers grounded in retrieved documents.
- Provide source citations and supporting excerpts.
- Abstain when available documents do not contain sufficient information.
- Log interactions in JSON format.
- Evaluate retrieval and generation quality.

---

## 2. Phase 1 — Index Pipeline Hardening

**Status: Complete**

### Implementation

- [x] Build a reproducible FAISS index-building pipeline.
- [x] Pin the embedding model to an immutable Hugging Face revision.
- [x] Apply consistent embedding configuration during index creation and loading.
- [x] Validate source-document inventory.
- [x] Implement corpus SHA-256 fingerprinting.
- [x] Implement deterministic chunk fingerprinting.
- [x] Validate chunk metadata and structure before embedding.
- [x] Verify corpus consistency before and after index construction.
- [x] Validate vector count and embedding dimensions.
- [x] Generate build manifests and failure reports.
- [x] Implement post-build validation.
- [x] Build a separate V3 index.
- [x] Integrate V3 with the application.

### Verified Build Results

| Metric | Result |
|---|---:|
| PDF documents | 30 |
| Text-bearing pages | 268 |
| Ingestion errors | 0 |
| Chunk size | 800 |
| Chunk overlap | 150 |
| Total chunks | 1,085 |
| FAISS vectors | 1,085 |
| Vector dimension | 384 |
| Embedding output dimension | 384 |
| Build validation failures | 0 |
| Final validation checks | 13/13 |

### Embedding Configuration

- Model: `sentence-transformers/all-MiniLM-L6-v2`
- Revision: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- Revision pinned: Yes

### Index Artifacts

- `indexes/faiss_index_v3/index.faiss`
- `indexes/faiss_index_v3/index.pkl`
- `indexes/faiss_index_v3/build_manifest.json`

**Limitation:** Index-build validation confirms successful construction and basic retrieval functionality. It does not establish overall RAG answer quality.

---

## 3. Phase 2 — Gold Dataset Preparation

**Status: Complete**

### Development Dataset

- [x] Prepare 27 development questions.
- [x] Identify 25 answerable questions.
- [x] Identify 2 unanswerable questions.
- [x] Preserve the original development and held-out split.
- [x] Validate question IDs, reference answers, publishers and source files.

### Gold Passage Dataset

- [x] Prepare manually checked evidence passages for all 25 answerable questions.
- [x] Create 32 gold passage records.
- [x] Cover AWS, Cisco, Google Workspace, Microsoft and Ubuntu.
- [x] Validate passage text against the original PDF pages.
- [x] Validate source-document references.
- [x] Ensure unanswerable questions have no gold passage records.
- [x] Keep held-out questions excluded from development annotations.

### Dataset Summary

| Metric | Result |
|---|---:|
| Development questions | 27 |
| Answerable questions | 25 |
| Unanswerable questions | 2 |
| Gold passage records | 32 |
| Answerable questions with passage coverage | 25/25 |
| Unanswerable questions with passage records | 0 |

### Publisher Coverage

| Publisher | Answerable questions | Passage records |
|---|---:|---:|
| AWS | 5 | 7 |
| Cisco | 5 | 5 |
| Google Workspace | 5 | 7 |
| Microsoft | 5 | 5 |
| Ubuntu | 5 | 8 |
| **Total** | **25** | **32** |

**Limitation:** Dataset preparation does not establish retrieval or generation quality. Those are evaluated separately.

---

## 4. Phase 3 — Passage-Level Retrieval Evaluation

**Status: Complete**

### Implementation

- [x] Define gold passage-to-indexed-chunk mapping.
- [x] Implement Hit@K.
- [x] Implement Recall@K.
- [x] Implement Mean Reciprocal Rank (MRR).
- [x] Implement complete-passage retrieval measurement.
- [x] Evaluate retrieval against frozen development gold passages.
- [x] Compare Similarity Search, MMR and RRF.
- [x] Validate ranking records and independently recalculate metrics.

### Evaluated Configurations

- Similarity Search
- MMR with lambda 0.7
- MMR with lambda 0.85
- Reciprocal Rank Fusion (RRF)

### Evaluation Summary

- Answerable development questions: 25
- Unanswerable development questions: 2 (excluded from passage relevance metrics)
- Gold passages: 32
- Required relevant chunks: 35 unique chunk identities
- Retrieval runs completed: 100
- Ranking records generated: 1,000
- Retrieved chunks per run: 10
- Evaluation cutoffs: K = 1, 3, 4 and 10

### Best Development Results

| Metric | Result | Configuration |
|---|---:|---|
| Hit@K | 92.00% | Similarity, MMR 0.85, RRF at K=10 |
| Recall@K | 84.00% | Similarity at K=10 |
| MRR | Approximately 0.64 | Similarity at K=3 and K=4 |
| Complete-passage retrieval | 82.00% | Similarity, MMR 0.85, RRF at K=10 |

### Similarity Search at K=4

| Metric | Result |
|---|---:|
| Hit@4 | 92.00% |
| Recall@4 | 78.67% |
| MRR | 0.6367 |
| Complete-passage retrieval | 76.00% |

**Limitation:** These are development-set results from 25 answerable questions, not held-out performance estimates.

---

## 5. Phase 4 — Retrieval Optimization and Selection

**Status: Development comparison complete; further experiments deferred**

- [x] Compare Similarity Search, MMR and RRF.
- [x] Measure retrieval metrics at K = 1, 3, 4 and 10.
- [x] Review per-question retrieval rankings.
- [x] Investigate retrieval misses.
- [x] Preserve comparison outputs and run metadata.
- [x] Establish Similarity Search as the reference configuration for development retrieval and RAGAS comparison.
- [x] Implement MMR in the current Streamlit application.
- [ ] Additional BM25 and hybrid retrieval experiments (deferred).
- [ ] Further chunk-size, overlap, metadata-filtering and query-rewriting experiments (deferred).

### Important Configuration Distinction

Two configurations must be distinguished:

**Development evaluation reference:**
- Similarity Search
- K = 4 for the corresponding development and RAGAS comparisons.

**Current Streamlit application:**
- MMR
- K = 4
- Fetch K = 12
- Lambda = 0.7

The development Similarity Search results should not be presented as measurements of the application's current MMR configuration.

---

## 6. Phase 5 — Generation, Grounding and Abstention

**Status: Implemented and evaluated; further quality improvement pending**

- [x] Integrate Gemini 3.5 Flash.
- [x] Generate answers using retrieved document context.
- [x] Include source references and supporting evidence.
- [x] Implement evidence-based abstention.
- [x] Include answerability information in evaluation records.
- [x] Perform application smoke testing.
- [ ] Complete a broader manual grounding and hallucination audit.
- [ ] Improve faithfulness and answer relevancy.
- [ ] Expand testing of conflicting evidence and difficult unanswerable questions.

### Current Observation

The RAGAS baseline identified Faithfulness and Answer Relevancy as the main areas requiring improvement.

The system should not be described as fully optimized.

---

## 7. Phase 6 — RAGAS Evaluation

**Status: 20-question baseline completed**

### Implementation

- [x] Configure RAGAS 0.4.3.
- [x] Configure local Qwen 2.5 3B evaluation judge.
- [x] Generate fresh answers and retrieval contexts.
- [x] Evaluate Faithfulness.
- [x] Evaluate Answer Relevancy.
- [x] Evaluate Context Precision.
- [x] Evaluate Context Recall.
- [x] Save per-question results and summary metrics.
- [x] Record evaluation configuration and latency.
- [ ] Evaluate Context Relevancy.
- [ ] Run representative unanswerable-question evaluation.
- [ ] Review low-scoring answers in detail.

### Evaluation Configuration

| Setting | Value |
|---|---|
| Evaluation date | 1 December 2026 |
| Questions evaluated | 20 |
| Question answerability | All answerable |
| Publisher distribution | 4 each across 5 publishers |
| Retrieval reference | Similarity Search |
| Retrieval K | 4 |
| Generation model | Gemini 3.5 Flash |
| RAGAS version | 0.4.3 |
| Evaluation judge | Local Qwen 2.5 3B |
| Samples scored | 20/20 |
| Average latency | 19.6467 seconds |
| Abstention accuracy | Not measured |

### RAGAS Results

| Metric | Average Score |
|---|---:|
| Faithfulness | 0.4040 |
| Answer Relevancy | 0.6350 |
| Context Precision | 0.9069 |
| Context Recall | 0.8236 |

### Interpretation

- Context Precision: 0.9069
- Context Recall: 0.8236
- Answer Relevancy: 0.6350
- Faithfulness: 0.4040

Faithfulness is the weakest measured metric, followed by Answer Relevancy. Answer grounding and relevance require further improvement.

**Evaluation limitations:**

- The run contains 20 answerable questions.
- It is balanced across five publishers.
- It is not a full 50-question benchmark evaluation.
- No unanswerable questions were included.
- Abstention accuracy was therefore not measured.
- RAGAS results depend on the evaluator and evaluation sample.

---

## 8. Phase 7 — Iterative Optimization

**Status: Deferred after baseline measurement**

- [x] Identify Faithfulness and Answer Relevancy as improvement areas.
- [x] Preserve the current baseline.
- [ ] Optimize generation prompts and other variables.
- [ ] Rerun the same evaluation sample for fair comparison.
- [ ] Compare improvements against the 1 December baseline.
- [ ] Avoid overfitting to the small evaluation sample.

No generation optimization is claimed as complete.

---

## 9. Phase 8 — Application Testing, Logging and Final Evaluation

**Status: Core application testing and logging complete; final evaluation pending**

### Application Smoke Tests

- [x] AWS EC2 SSH connectivity troubleshooting.
- [x] Cisco wireless connectivity troubleshooting.
- [x] Ubuntu network hardware detection.
- [x] Google Workspace migration.
- [x] Unanswerable TechNova annual-leave question.
- [x] Verify answer citations and supporting excerpts.

**Result: 5/5 application smoke tests passed.**

The Ubuntu test was narrowed to network hardware detection based on the evidence available in the knowledge base.

### Interaction Logging

- [x] Implement JSON interaction logging.
- [x] Record the user question.
- [x] Record the generated answer.
- [x] Record retrieved contexts and source metadata.
- [x] Record timestamps.
- [x] Record response latency.
- [x] Verify records in `logs/rag_history.json`.

### Remaining Work

- [ ] Run held-out evaluation.
- [ ] Evaluate abstention on a representative unanswerable-question dataset.
- [ ] Improve generation faithfulness and relevance.
- [ ] Complete architecture and setup documentation.
- [ ] Prepare final evaluation report.
- [ ] Perform final clean GitHub repository review.

---

## 10. Overall Project Status

| Area | Status |
|---|---|
| PDF ingestion | Complete |
| Chunking and metadata | Complete |
| FAISS index pipeline | Complete |
| Embedding revision pinning | Complete |
| Gold development dataset | Complete |
| Passage-level retrieval evaluation | Complete |
| Retrieval configuration comparison | Complete |
| Gemini answer generation | Implemented |
| Evidence-based abstention | Implemented |
| RAGAS baseline | Complete |
| Application smoke testing | 5/5 passed |
| JSON interaction logging | Verified |
| Held-out evaluation | Pending |
| Dedicated abstention evaluation | Pending |
| Generation quality optimization | Pending |
| Final documentation and handoff | Pending |

## 11. Development Principles

1. Answers must be grounded in retrieved evidence.
2. Unsupported answers must not be fabricated.
3. Retrieval and generation must be evaluated separately.
4. Development and held-out datasets must remain separate.
5. Changes must be reproducible and independently verifiable.
6. Evaluation results must be reported transparently.
7. Source documents, API credentials and historical evaluation assets must be protected.

**Overall conclusion:** The core Enterprise Knowledge Copilot application and its development evaluation pipeline are implemented. The project has a reproducible FAISS build process, measured retrieval performance, a 20-question RAGAS baseline, five successful application smoke tests, and verified JSON logging. Held-out evaluation, dedicated abstention evaluation and generation-quality improvements remain necessary before making broader performance claims.