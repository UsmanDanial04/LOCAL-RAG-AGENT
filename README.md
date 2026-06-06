# 🧠 Local RAG Agent

> **Chat with your documents — 100% privately, 100% offline.**

A fully local Retrieval-Augmented Generation (RAG) agent that lets you upload documents and ask questions about them using a locally running LLM. No API keys. No cloud. No data leaves your machine.

---

## ✨ Features

- **Fully Offline** — runs entirely on your local machine via Ollama
- **Multi-format Document Support** — ingest PDF, TXT, DOCX, CSV, and Markdown files
- **Persistent Vector Store** — ChromaDB stores embeddings locally so re-indexing is optional
- **Conversational Memory** — multi-turn chat engine that maintains context across the conversation
- **Source Attribution** — every response shows the exact source chunks and similarity scores used to generate the answer
- **Cyberpunk UI** — glassmorphism-styled Streamlit interface with live database status, streaming responses, and one-click controls
- **CLI Mode** — lightweight terminal interface for quick queries without a browser

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    Streamlit Frontend                    │
│         (app.py — Glassmorphism UI + Chat Interface)     │
└────────────────────┬─────────────────────────────────────┘
                     │
┌────────────────────▼─────────────────────────────────────┐
│                    RAG Engine (rag_engine.py)             │
│  ┌─────────────────────────────────────────────────────┐ │
│  │  LlamaIndex                                         │ │
│  │  ├── SimpleDirectoryReader  (document ingestion)    │ │
│  │  ├── VectorStoreIndex       (indexing & retrieval)  │ │
│  │  ├── ChatEngine (context mode, top-k=3)             │ │
│  │  └── QueryEngine            (single-turn Q&A)       │ │
│  └─────────────────────────────────────────────────────┘ │
│                         │                                 │
│       ┌─────────────────┴──────────────────┐             │
│       │                                    │             │
│  ┌────▼────────────┐           ┌───────────▼──────────┐  │
│  │   Ollama LLM    │           │   Ollama Embeddings  │  │
│  │  Llama 3.2 (3B) │           │  nomic-embed-text    │  │
│  └─────────────────┘           └──────────────────────┘  │
│                                                           │
│  ┌────────────────────────────────────────────────────┐  │
│  │            ChromaDB (Persistent Vector Store)      │  │
│  │            ./chroma_db   chunk_size=512            │  │
│  └────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| LLM | Llama 3.2 (3B) via Ollama |
| Embeddings | `nomic-embed-text` via Ollama |
| RAG Framework | LlamaIndex |
| Vector Store | ChromaDB (persistent) |
| Frontend | Streamlit |
| PDF Parsing | LlamaIndex `PDFReader` |

---

## ⚙️ Prerequisites

- **Python 3.9+**
- **[Ollama](https://ollama.ai)** installed and running
- At least **8 GB RAM** recommended (Llama 3.2 3B)

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/UsmanDanial04/LOCAL-RAG-AGENT.git
cd LOCAL-RAG-AGENT
```

### 2. Install dependencies

```bash
pip install llama-index llama-index-vector-stores-chroma llama-index-llms-ollama \
            llama-index-embeddings-ollama llama-index-readers-file \
            chromadb streamlit
```

### 3. Pull the required Ollama models

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

You can also run the bundled setup script to verify everything:

```bash
python setup_models.py
```

### 4. Launch the app

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## 📖 Usage

### Web UI (Streamlit)

1. Open the app in your browser.
2. In the **RAG Control** sidebar, upload your documents (PDF, TXT, DOCX, CSV, or MD).
3. Click **Process and Index Files** — the engine will chunk and embed your documents into ChromaDB.
4. Start chatting in the main panel. Each response includes source citations with similarity scores.

### CLI Mode

For terminal-based queries without the UI:

```bash
python cli.py
```

### Sidebar Tools

| Button | Action |
|---|---|
| Process and Index Files | Ingests uploaded files into ChromaDB |
| Sync & Refresh Index | Reloads the chat engine from the existing vector store |
| Wipe Database Cache & Re-index | Clears ChromaDB and rebuilds from files in `./data` |

---

## 📁 Project Structure

```
LOCAL-RAG-AGENT/
├── app.py              # Streamlit UI — main entry point
├── rag_engine.py       # Core RAG logic (ingestion, indexing, query/chat engines)
├── cli.py              # Terminal-mode chat interface
├── setup_models.py     # Ollama model verification script
├── debug_chunks.py     # Utility to inspect ChromaDB chunk contents
├── data/               # Drop your documents here
├── chroma_db/          # Persistent vector store (auto-created)
└── LICENSE
```

---

## 🔧 Configuration

All RAG settings are centralized in `rag_engine.py`:

```python
Settings.llm = Ollama(model="llama3.2", context_window=4096)
Settings.embed_model = OllamaEmbedding(model_name="nomic-embed-text")
Settings.chunk_size = 512
Settings.chunk_overlap = 50
```

Adjust `chunk_size`, `chunk_overlap`, and `similarity_top_k` (default: 3) to tune retrieval quality.

---

## 🔒 Privacy

All processing happens locally:

- Documents are stored in `./data` on your machine
- Embeddings are stored in `./chroma_db` on your machine
- The LLM runs via Ollama on `localhost:11434`
- No network requests are made during indexing or inference

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first to discuss what you'd like to change.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 👤 Author

**Usman Danial**
- GitHub: [@UsmanDanial04](https://github.com/UsmanDanial04)
- LinkedIn: [usman-danial-b4568b289](https://linkedin.com/in/usman-danial-b4568b289)
