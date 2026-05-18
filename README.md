# 🧠 RAG_CHAT_MODEL — Hybrid RAG Chatbot

A modular, production-style **Retrieval-Augmented Generation (RAG) chatbot** built with **LangChain**.
It supports pluggable LLM providers, multiple vector stores, advanced retrievers, hybrid memory, and both **Streamlit** and **Gradio** front-ends — all driven by a single `config.json`.

---

## ✨ Features

- 🔌 **Multi-provider LLMs** — switch between **OpenAI** (`gpt-*`) and **Google Gemini** (`gemini-2.5-flash`) via config.
- 📄 **Multi-format ingestion** — `.txt`, `.md`, `.pdf`, `.docx`, and live **web URLs** (BeautifulSoup scraping).
- ✂️ **Configurable chunking** — `RecursiveCharacterTextSplitter` with tunable `chunk_size` / `chunk_overlap`.
- 🗄️ **Pluggable vector stores** — **FAISS** & **Chroma** (local) or **Pinecone** (serverless cloud).
- 🔍 **Advanced retrievers** — `similarity`, `mmr`, and **MultiQueryRetriever** for richer recall.
- 🧠 **Hybrid memory** — long-term **summary memory** + short-term **rolling Q&A window**, both injected into the prompt.
- 💬 **Multi-session chat UI** — Streamlit sidebar with per-session provider toggles, memory on/off, and chat history.
- 🛠️ **Debugging notebook** — step through loader → splitter → embedder → retriever stages independently.

---

## 🏗️ Architecture

```
                  ┌────────────────────────┐
   User Query ──▶ │ Streamlit / Gradio UI  │
                  └───────────┬────────────┘
                              ▼
                  ┌─────────────────────────┐
                  │     RAG Chain (LCEL)    │
                  │  + Summary Memory       │
                  │  + Recent Turn Buffer   │
                  └───────────┬─────────────┘
                              ▼
                  ┌─────────────────────────┐
                  │ Retriever               │
                  │ (MultiQuery / MMR / Sim)│
                  └───────────┬─────────────┘
                              ▼
                  ┌──────────────────────────┐
                  │ Vector Store             │
                  │ FAISS · Chroma · Pinecone│
                  └───────────┬──────────────┘
                              ▼
                  ┌─────────────────────────┐
                  │ Embeddings              │
                  │ OpenAI · Gemini         │
                  └───────────┬─────────────┘
                              ▼
                  ┌─────────────────────────┐
                  │ LLM (GPT / Gemini)      │ ──▶ Answer
                  └─────────────────────────┘
```

---

## 📁 Project Structure

```
RAG_CHAT_MODEL/
├── app/
│   ├── streamlit_app.py        # Streamlit multi-session chat UI
│   └── gradio_app.py           # Gradio alternative front-end
├── modules/
│   ├── loader.py               # Document loaders (txt/md/pdf/docx/url)
│   ├── splitter.py             # Recursive character splitter
│   ├── embedder.py             # FAISS / Chroma / Pinecone vector store builder
│   ├── retriever.py            # MultiQuery / MMR / Similarity retrievers
│   ├── rag_chain.py            # Hybrid RAG + memory chain (LCEL)
│   ├── memory.py               # Summary + recent-context memory
│   ├── utils.py                # Embedding model factory
│   └── __init__.py
├── config/
│   ├── config.json             # All runtime settings (no code changes needed)
│   └── .env.example            # Template for API keys (real .env is gitignored)
├── data/
│   └── sample_docs/            # Sample documents for testing
├── notebooks/
│   └── RAG_Debugging_Notebook.ipynb
├── vectorstores/               # Generated FAISS/Chroma indexes (gitignored)
├── requirements.txt
├── run_app.bat
├── template.py
└── .gitignore
```

---

## 🚀 Quickstart

### 1. Clone & install

```bash
git clone https://github.com/tamilselvan2189/RAG_CHAT_MODEL.git
cd RAG_CHAT_MODEL

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp config/.env.example config/.env
```

Edit `config/.env` and add your real keys:

```env
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=...
PINECONE_API_KEY=...
PINECONE_ENVIRONMENT=gcp-starter
```

> ⚠️ **Never commit `config/.env`** — it's already in `.gitignore`.

### 3. Launch the app

**Streamlit (recommended):**
```bash
streamlit run app/streamlit_app.py
```

**Gradio:**
```bash
python app/gradio_app.py
```

**Windows shortcut:**
```bash
run_app.bat
```

---

## ⚙️ Configuration (`config/config.json`)

Every behavior is driven by config — no code changes needed to swap providers.

```jsonc
{
  "llm_provider": "openai",            // "openai" | "gemini"
  "embedding_provider": "openai",      // "openai" | "gemini"

  "vector_store": {
    "type": "faiss",                   // "faiss" | "chroma" | "pinecone"
    "local": { "faiss_path": "vectorstores/faiss_index" },
    "cloud": {
      "provider": "pinecone",
      "index_name": "rag-assistant-index",
      "namespace": "default",
      "environment": "gcp-starter",
      "dimension": 1536
    }
  },

  "retriever": {
    "type": "multiquery",              // "base" | "multiquery"
    "top_k": 3
  },

  "prompt": {
    "system_prompt": "You are a helpful assistant...",
    "temperature": 0.4,
    "max_tokens": 500
  },

  "memory": {
    "enabled_default": true,
    "max_memory_window": 5
  },

  "chunking": {
    "chunk_size": 500,
    "chunk_overlap": 100
  }
}
```

---

## 🧩 Module Reference

| Module | Responsibility |
|--------|----------------|
| `loader.py`    | Loads `.txt`, `.md`, `.pdf`, `.docx`, and URLs into LangChain `Document`s. |
| `splitter.py`  | Splits documents into overlapping chunks (`RecursiveCharacterTextSplitter`). |
| `embedder.py`  | Builds or updates FAISS / Chroma / Pinecone vector stores. |
| `retriever.py` | Returns a similarity / MMR / **MultiQueryRetriever** instance. |
| `rag_chain.py` | LCEL chain combining retrieved context + summary + recent turns. |
| `memory.py`    | Per-session `ConversationSummaryMemory` + rolling Q&A window. |
| `utils.py`     | Embedding-model factory (OpenAI / Gemini). |

---

## 🧪 Debugging Workflow

Use [`notebooks/RAG_Debugging_Notebook.ipynb`](notebooks/RAG_Debugging_Notebook.ipynb) to validate each stage:

1. Load a document
2. Split into chunks
3. Build the vector store
4. Run a similarity search
5. Run the full retriever
6. (Optional) call the RAG chain end-to-end

---

## 🛡️ Security Notes

- `config/.env` is **gitignored** — never commit API keys.
- The provided `.env.example` shows the required variable names.
- Vector indexes (`vectorstores/`) and uploaded user files (`data/uploaded_docs/`) are also gitignored.

---

## 🧱 Tech Stack

`Python 3.10+` · `LangChain` · `langchain-openai` · `langchain-google-genai` · `langchain-pinecone` · `FAISS` · `Chroma` · `Pinecone` · `Streamlit` · `Gradio` · `pypdf` · `python-docx` · `BeautifulSoup`

---

## 🗺️ Roadmap

- [ ] Streaming responses in the UI
- [ ] Reranker (Cohere / Voyage) on top of MultiQuery
- [ ] Per-session vector namespaces
- [ ] Citation rendering in chat
- [ ] Dockerfile + deploy guide (HF Spaces / Render)

---

## 📜 License

MIT — feel free to use, modify, and share.

---

## 🙋 Author

**Tamil Selvan** — [@tamilselvan2189](https://github.com/tamilselvan2189)

If you find this useful, please ⭐ the repo!

