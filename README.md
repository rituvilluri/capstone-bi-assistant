# InsightForge BI Assistant

An AI-powered Business Intelligence assistant built with Streamlit and LangChain. Ask natural language questions about your sales data and get grounded, context-rich answers — backed by your CSV data, uploaded research PDFs, and live Wikipedia context.

---

## What It Does

InsightForge combines three data sources to answer business questions:

| Source | What it provides |
|---|---|
| `sales_data.csv` | 2,500 sales transactions with region, product, age, gender breakdowns |
| `pdf-files/` | 4 BI research papers embedded into a FAISS vector store (RAG) |
| Wikipedia | Live search context injected at query time |

Every response synthesizes all three sources, giving you data-grounded insights rather than generic LLM answers.

---

## Architecture

```
User Question
      │
      ├──▶ Sales CSV summary (pandas aggregations)
      │
      ├──▶ FAISS vector store (PDF retrieval via semantic search)
      │
      ├──▶ Wikipedia API (live context)
      │
      └──▶ LLM (Groq llama-3.3-70b or OpenAI GPT-3.5)
                  │
                  └──▶ Combined answer with conversation memory
```

**Stack:**
- **UI**: Streamlit
- **LLM**: Groq `llama-3.3-70b-versatile` (free) or OpenAI `gpt-3.5-turbo`
- **Embeddings**: HuggingFace `sentence-transformers/all-mpnet-base-v2` (free, cloud) or OpenAI
- **Vector store**: FAISS (in-memory, built once per session)
- **RAG framework**: LangChain (`RetrievalQA` + `ConversationBufferMemory`)

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/insightforge-bi-assistant.git
cd insightforge-bi-assistant
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your PDF research papers

Place your PDF files in the `pdf-files/` directory. The app will automatically embed all `.pdf` files it finds there.

### 4. Get API keys

**Option A — Groq (free):**
- LLM key: [console.groq.com](https://console.groq.com) — free tier, no credit card
- Embeddings key: [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) — free

**Option B — OpenAI:**
- One key covers both chat and embeddings: [platform.openai.com](https://platform.openai.com)

### 5. Run the app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`. Enter your API keys in the sidebar, then start asking questions.

---

## Usage

Select your LLM provider in the sidebar, enter your API keys, and ask business questions in the chat input. Example questions:

- *"Which region has the highest sales, and what customer demographics drive that performance?"*
- *"Based on the sales trends, what BI strategies would you recommend to improve underperforming regions?"*
- *"What does the research say about key challenges in implementing BI systems?"*

Conversation memory is maintained within a session, so follow-up questions work naturally.

---

## Project Structure

```
insightforge-bi-assistant/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── sales_data.csv      # Sales transaction dataset (2,500 rows)
├── pdf-files/          # BI research papers (PDFs) for RAG
└── insight-forge.ipynb # Original Jupyter notebook prototype
```

---

## Environment Variables (optional)

You can pre-set API keys as environment variables to skip the sidebar inputs:

```bash
export GROQ_API_KEY="gsk_..."
export HF_API_KEY="hf_..."
export OPENAI_API_KEY="sk-..."   # only if using OpenAI
```

---

## Requirements

```
streamlit
langchain
langchain-community
langchain-openai
langchain-groq
langchain-huggingface
openai
faiss-cpu
pypdf
pandas
wikipedia
```
