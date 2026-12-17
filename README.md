# 🧠 Enterprise RAG Agent

> A domain-specific **Retrieval-Augmented Generation** agent built with **Python** and **LangGraph** for grounded, citation-backed enterprise Q&A over your own PDFs.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-orchestration-1C3C3C)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Groq-F55036)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

- 🔎 **Hybrid retrieval**: dense vector search (FAISS + `bge-small-en-v1.5`) combined with keyword search (BM25).
- 🔀 **Reciprocal Rank Fusion** merges both result lists into one ranking.
- 🎯 **Cross-encoder reranking** with `bge-reranker-base` for precise top-k context.
- 🛡️ **Guardrails**: the agent *abstains* when retrieval confidence is low instead of hallucinating.
- 📌 **Citations**: every answer references numbered sources `[1]`, `[2]` (file and page).
- ✅ **Verification step** flags answers that lack citations.
- 💬 **Streamlit chat UI** with an expandable view of retrieved chunks and reranker scores.

## 🏗️ Architecture

```
          ┌──────────┐   ┌───────┐   ┌──────────┐   ┌────────┐
 Query ─▶ │ Retrieve │─▶ │ Grade │─▶ │ Generate │─▶ │ Verify │─▶ Answer
          └────┬─────┘   └───┬───┘   └────┬─────┘   └───┬────┘
               │             │            │             │
      FAISS + BM25 → RRF     │      LLM (Groq) with     │
      → Cross-encoder        │      cited context       │
                      score < threshold            checks citations
                      → abstain
```

| Stage | What it does |
|---|---|
| **Retrieve** | Dense + BM25 search, RRF fusion, cross-encoder rerank (top 4) |
| **Grade** | Checks the top reranker score against a relevance threshold |
| **Generate** | Answers *only* from context, with citations, or abstains |
| **Verify** | Marks the answer `VERIFIED` or `WARNING` based on citations |

## 🚀 Quick Start

### 1. Clone and install

```bash
git clone https://github.com/Shweta08-byte/enterprise-rag-agent.git
cd enterprise-rag-agent

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> The first run downloads about 1.5 GB of embedding and reranker models.

### 2. Add your Groq API key

Get a free key at [console.groq.com/keys](https://console.groq.com/keys), then:

```bash
cp .env.example .env
# edit .env and set GROQ_API_KEY=your_key_here
```

### 3. Run

```bash
streamlit run app.py
```

Open **http://localhost:8501**.

## 🧪 Try It

A sample PDF is included at `sample_docs/acme_handbook.pdf`.

1. Upload it in the sidebar and click **Build Hybrid Index**.
2. Ask some questions:

| Question | Expected |
|---|---|
| How many days of paid annual leave do employees get? | 24 days |
| What is the hotel cap in metro cities? | INR 6,000 per night |
| How quickly must a security incident be reported? | Within 2 hours |
| Which form is used for expense claims? | EXP-204 |
| Who won the 2018 World Cup? | *Abstains* ✋ |

## 📁 Project Structure

```
enterprise-rag-agent/
├── app.py                      # Streamlit UI
├── rag_engine.py               # Hybrid retriever + LangGraph pipeline
├── requirements.txt
├── .env.example                # Template for your API key
├── sample_docs/
│   └── acme_handbook.pdf       # Sample knowledge base
└── enterprise_rag_agent.ipynb  # Original Colab notebook
```

## ⚙️ Configuration

Edit the constants in `rag_engine.py`:

| Setting | Default | Purpose |
|---|---|---|
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Dense embeddings |
| `RERANK_MODEL` | `BAAI/bge-reranker-base` | Cross-encoder reranker |
| LLM | `openai/gpt-oss-120b` via Groq | Answer generation |
| `chunk_size` / `chunk_overlap` | `700` / `120` | PDF chunking |
| Relevance threshold | `-2.5` | Below this score, the agent abstains |

## 🛠️ Troubleshooting

- **`model_not_found` error**: Groq retires models over time. List the models your key can use at `https://api.groq.com/openai/v1/models` and update the model name in `rag_engine.py`.
- **Always abstains or never abstains**: tune the relevance threshold in `grade_node`.
- **Empty answers from a PDF**: scanned (image-only) PDFs aren't supported, since there is no OCR.

## ☁️ Run on Google Colab

Open `enterprise_rag_agent.ipynb` in Colab, add `GROQ_API_KEY` to Colab secrets, and run all cells.

## 📄 License

Released under the [MIT License](LICENSE).
