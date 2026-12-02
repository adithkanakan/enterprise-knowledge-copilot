# Enterprise Knowledge Copilot

An evidence-grounded IT Helpdesk assistant built using Retrieval-Augmented Generation (RAG). The application retrieves relevant passages from a curated technical-document corpus, generates answers using Google Gemini, displays source citations and supporting excerpts, abstains when the available documents do not contain sufficient evidence, and records interactions in a JSON log.

## Features

- PDF-based technical knowledge retrieval using FAISS.
- Maximum Marginal Relevance (MMR) retrieval with `k=4`, `fetch_k=12`, and `lambda_mult=0.7`.
- Gemini-powered answers grounded in retrieved document context.
- Source citations with document names, PDF page numbers, and supporting excerpts.
- Evidence-based abstention when the knowledge base does not provide sufficient information.
- JSON interaction logging, including questions, answers, retrieved contexts, source metadata, timestamps, and latency.
- Reproducible FAISS index-building pipeline with source validation and index verification.
- Retrieval evaluation and RAGAS-based generation evaluation.

## Technology Stack

| Component | Technology |
|---|---|
| Application | Python, Streamlit |
| LLM | Google Gemini 3.5 Flash |
| LLM integration | LangChain, LangChain Google GenAI |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding integration | LangChain HuggingFace |
| Vector database | FAISS |
| Document processing | PyPDF, LangChain Text Splitters |
| Evaluation | RAGAS 0.4.3 |
| Local evaluation judge | Ollama with Qwen 2.5 3B |

## Repository Structure

```text
enterprise-knowledge-copilot/
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── PROJECT_STATUS.md
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── ingestion.py
│   ├── chunking.py
│   ├── retrieval.py
│   ├── generation.py
│   ├── logging_utils.py
│   └── evaluation.py
│
├── scripts/
│   └── build_index.py
│
├── data/
│   └── source_manifest.csv
│
└── logs/
    └── .gitkeep
```

**Note:** Original PDF documents, processed documents, generated FAISS indexes, evaluation datasets, evaluation reports, and local diagnostic scripts are excluded from the public repository. They are retained locally where applicable.

## How It Works

1. **Document ingestion:** Technical PDF documents are loaded and their text is extracted.
2. **Chunking:** Extracted text is divided into smaller overlapping chunks with source metadata.
3. **Embedding:** Each chunk is converted into a vector using the Hugging Face sentence-transformer model.
4. **Vector storage:** Embeddings are stored in a FAISS vector index.
5. **Retrieval:** The user's question is used to retrieve relevant document passages using MMR.
6. **Answer generation:** Google Gemini generates an answer using the retrieved evidence.
7. **Grounding and citations:** Relevant document sources, page numbers, and supporting excerpts are displayed.
8. **Abstention:** The assistant avoids inventing answers when the available evidence is insufficient.
9. **Logging:** Each interaction and its retrieval information are recorded in a JSON log.

## System Architecture

Enterprise Knowledge Copilot follows a Retrieval-Augmented Generation (RAG) architecture to retrieve relevant enterprise documentation and generate evidence-grounded IT support responses.

```mermaid
flowchart TB
    subgraph INGEST["DOCUMENT INGESTION & INDEXING"]
        A["30 Enterprise PDF Documents"]
        B["PDF Text Extraction"]
        C["Metadata Extraction"]
        D["Recursive Text Chunking<br/>800 characters · 150 overlap"]
        E["MiniLM Embeddings<br/>all-MiniLM-L6-v2"]
        F[("FAISS Vector Index<br/>1,085 vectors · 384 dimensions")]

        A --> B --> C --> D --> E --> F
    end

    subgraph RETRIEVAL["QUERY & RETRIEVAL"]
        G["User Question"]
        H["Streamlit Interface"]
        I["Query Embedding"]
        J["FAISS MMR Retrieval<br/>K=4 · fetch_k=12"]
        K["Retrieved Context<br/>+ Source Metadata"]

        G --> H --> I --> J --> K
    end

    subgraph GENERATION["ANSWER GENERATION"]
        L["Prompt Construction"]
        M["Google Gemini LLM"]
        N["Evidence-Based Answer<br/>with Source References"]

        K --> L --> M --> N
    end

    subgraph LOGGING["INTERACTION LOGGING"]
        O[("JSON Interaction History")]
        P["Question · Answer · Context<br/>Timestamp · Latency"]

        O --> P
    end

    F --> J
    H --> O
    N --> O

    classDef ingestion fill:#24445f,color:#fff,stroke:#4b86b5
    classDef retrieval fill:#514025,color:#fff,stroke:#b28a45
    classDef generation fill:#244b3e,color:#fff,stroke:#5baf8a
    classDef storage fill:#42345e,color:#fff,stroke:#9475c7

    class A,B,C,D,E ingestion
    class G,H,I,J,K retrieval
    class L,M,N generation
    class F,O,P storage
```

## Current Implementation Status

### Application testing

The Streamlit application was smoke-tested with five scenarios:

- AWS EC2 SSH connectivity troubleshooting.
- Cisco wireless connectivity troubleshooting.
- Ubuntu network hardware detection.
- Google Workspace migration.
- An unanswerable question to test evidence-based abstention.

All five application smoke tests passed. The Ubuntu test was narrowed to network hardware detection based on the available document evidence.

### Retrieval evaluation

On 25 answerable development questions, the following results were obtained using Similarity Search:

| Metric | Similarity Search (K=4) |
|---|---:|
| Hit@4 | 92.00% |
| Recall@4 | 78.67% |
| MRR | 0.6367 |
| Complete-passage retrieval | 76.00% |

These results belong to a development-set retrieval experiment. They are not held-out performance estimates and should not be confused with the MMR configuration currently used by the application.

### Generation evaluation

A RAGAS evaluation was completed using 20 answerable questions balanced across five publishers.

| RAGAS Metric | Score |
|---|---:|
| Faithfulness | 0.4040 |
| Answer Relevancy | 0.6350 |
| Context Precision | 0.9069 |
| Context Recall | 0.8236 |

### Interaction logging

Interaction logging was verified in `logs/rag_history.json`. The log records:

- User question.
- Generated answer.
- Retrieved document contexts.
- Source and page metadata.
- Timestamp.
- Response latency.

## Evaluation Limitations

- Retrieval metrics were calculated using 25 answerable development questions.
- RAGAS results were calculated using a separate 20-question answerable sample.
- The RAGAS evaluation did not measure abstention accuracy.
- A held-out evaluation remains outstanding.
- Faithfulness and answer relevancy require further improvement.

The current results should be interpreted as development-stage evaluation rather than evidence of production-level performance.

## Setup and Installation

### 1. Clone the repository

```powershell
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd enterprise-knowledge-copilot
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file using the provided example:

```powershell
Copy-Item .env.example .env
```

Add your own Gemini API key:

```env
GEMINI_API_KEY=your_actual_api_key
GEMINI_MODEL=gemini-3.5-flash
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Never commit your `.env` file or expose API credentials.

### 5. Provide the source documents

Place the required technical PDF documents inside:

```text
data/raw/
```

The index-building script expects the 30 configured PDF sources in their specified publisher folders.

The original document corpus is not included in this repository.

### 6. Build the FAISS index

Run the reproducible index-building script from the project root:

```powershell
python scripts/build_index.py
```

The script validates the source documents, extracts text, creates chunks, generates embeddings, builds the FAISS index, reloads it, and performs validation checks.

The generated index is stored in:

```text
indexes/faiss_index_v3/
```

The script does not overwrite an existing target index.

### 7. Launch the application

```powershell
streamlit run app.py
```

The application requires a compatible FAISS index and a valid Gemini API key.

## Future Improvements

1. Complete held-out retrieval evaluation.
2. Evaluate abstention using a representative unanswerable-question dataset.
3. Improve answer faithfulness and relevance.
4. Compare retrieval configurations and optimize the selected configuration.
5. Complete final architecture and evaluation documentation.

## Project Objective

The objective of Enterprise Knowledge Copilot is to demonstrate how Retrieval-Augmented Generation can be applied to enterprise IT support by combining document-grounded retrieval, large language models, source attribution, evidence-based abstention, and interaction logging into a reproducible application.