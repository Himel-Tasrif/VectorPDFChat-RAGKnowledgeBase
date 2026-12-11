# PDF Chat (RAG)

Claude-style chat UI to talk to your PDFs.

- **Chunking:** LangChain `RecursiveCharacterTextSplitter` (1000 / 150 overlap)
- **Vector DB:** `faiss-cpu` (persisted in `data/`)
- **Embeddings:** local `BAAI/bge-small-en-v1.5` via FastEmbed (Groq has no embeddings API)
- **LLM:** Groq `openai/gpt-oss-120b` (override with `GROQ_MODEL` in `.env`), streamed
- `GROQ_API_KEY` is read from the nearest `.env` (this folder or any parent)

## Run
```powershell
.\run.bat            # or: .\.venv\Scripts\python.exe app.py
```
Open http://127.0.0.1:8000

Uses Python 3.12 in `.venv` (faiss-cpu has no wheels for Python 3.15 yet).
Jupyter kernel: **Python 3.12 (pdfchat .venv)**.

## Storage & deletion
Every upload is saved to `data/<id>/` (`source.pdf`, `index.faiss`, `index.pkl`, `meta.json`).
Deleting a document in the UI removes that whole folder (PDF + chunks + vectors) and its chat history.
The ⓘ pill in the header shows chunk/vector counts and an integrity check.

## Test
With the server running: `.\.venv\Scripts\python.exe test_flow.py`
(uploads both sample PDFs, checks vectors, queries, deletes one, verifies disk cleanup — it wipes existing docs first).
