# PDF Chat (RAG)

**Author:** Tasrif Nur Himel

Claude-style chat UI to talk to your PDFs. Upload a PDF, index it locally, then ask questions with streamed answers and page citations.

## What this project uses

| Piece | Technology | Role |
|---|---|---|
| Web API / UI server | **FastAPI** + **Uvicorn** | Serves the chat UI and REST endpoints on `http://127.0.0.1:8000` |
| Frontend | `static/index.html` | Upload, progress, chat, and PDF viewer |
| PDF text extraction | **pypdf** (`PdfReader`) | Reads selectable text from each page |
| Chunking | **LangChain** `RecursiveCharacterTextSplitter` | Splits text into chunks of **1000** chars with **150** overlap |
| Embeddings | **FastEmbed** → `BAAI/bge-small-en-v1.5` | Creates vector embeddings **locally** (ONNX). No cloud embeddings API |
| Vector database | **FAISS** (`faiss-cpu`) | Stores and searches chunk vectors on disk under `data/` |
| Chat LLM | **Groq** API (`openai/gpt-oss-120b` by default) | Answers questions from retrieved context (streaming) |
| Config | **python-dotenv** + `.env` | Loads `GROQ_API_KEY` (and optional `GROQ_MODEL`) |
| File upload | **python-multipart** | Handles PDF uploads |
| RAG glue | **langchain-core** / **langchain-community** / **langchain-text-splitters** | Documents, FAISS wrapper, FastEmbed wrapper |

### Important: embeddings are local (not Groq)

Groq does **not** provide an embeddings API. This app therefore:

- Runs **embeddings locally** with FastEmbed (`BAAI/bge-small-en-v1.5`)
- Uses the **Groq API only for chat completions** (the LLM answer)

No separate embeddings API key is required. The first run may download the embedding model automatically.

---

## Requirements

- **Python 3.12** (recommended). `faiss-cpu` may not have wheels for newer versions (e.g. 3.13+ / 3.15).
- Windows, macOS, or Linux
- A free **Groq API key** from [https://console.groq.com/keys](https://console.groq.com/keys)

---

## 1. Create a virtual environment

From this folder (`project/`):

### Windows (PowerShell)

```powershell
cd project
py -3.12 -m venv .venv
```

If `py -3.12` is not found:

```powershell
python -m venv .venv
```

(Use a Python 3.12 install if possible.)

### macOS / Linux

```bash
cd project
python3.12 -m venv .venv
```

---

## 2. Activate the virtual environment

### Windows (PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
```

### Windows (Command Prompt)

```cmd
.\.venv\Scripts\activate.bat
```

### macOS / Linux

```bash
source .venv/bin/activate
```

After activation, your prompt usually shows `(.venv)`.

To leave the venv later:

```powershell
deactivate
```

---

## 3. Install dependencies

With the venv activated:

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

### What gets installed (`requirements.txt`)

| Package | Why |
|---|---|
| `fastapi` | HTTP API framework |
| `uvicorn[standard]` | ASGI server that runs FastAPI |
| `python-multipart` | PDF file uploads |
| `python-dotenv` | Load variables from `.env` |
| `pypdf` | Extract text from PDFs |
| `numpy` | Numeric support used by FAISS / embeddings |
| `faiss-cpu` | Local vector database (CPU) |
| `groq` | Official Groq client for chat LLM |
| `langchain-core` | Core LangChain types |
| `langchain-community` | FAISS + FastEmbed integrations |
| `langchain-text-splitters` | `RecursiveCharacterTextSplitter` |
| `fastembed` | Local embedding model runner |
| `ipykernel` | Optional: Jupyter kernel for this venv |

---

## 4. Create the `.env` file

### Where to put it

The app loads the **nearest** `.env` it finds, starting from this `project/` folder and walking up parent folders.

Valid locations (pick one):

1. **Preferred for this app:** `project/.env`
2. **Also works** (already used in this repo layout): repo root  
   `VectorPDFChat-RAGKnowledgeBase/.env`

Example path on Windows:

```text
e:\Project\Simple_RAG\VectorPDFChat-RAGKnowledgeBase\.env
```

or:

```text
e:\Project\Simple_RAG\VectorPDFChat-RAGKnowledgeBase\project\.env
```

Do **not** commit `.env` — it is gitignored.

### What to put inside `.env`

```env
GROQ_API_KEY=your_groq_api_key_here

# Optional — defaults to openai/gpt-oss-120b if omitted
GROQ_MODEL=openai/gpt-oss-120b
```

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | **Yes** | API key from [Groq Console](https://console.groq.com/keys). Used only for chat completions. |
| `GROQ_MODEL` | No | Groq chat model id. Default: `openai/gpt-oss-120b`. |

There is **no** embeddings API key. Embeddings run locally via FastEmbed.

If `GROQ_API_KEY` is missing, the app exits with:

```text
GROQ_API_KEY not found in .env
```

---

## 5. Run the app

With the venv activated (from `project/`):

```powershell
python app.py
```

Or use the Windows helper (uses `.venv` Python directly):

```powershell
.\run.bat
```

Then open:

**http://127.0.0.1:8000**

---

## How the pipeline works

1. **Upload PDF** → saved under `data/<doc_id>/source.pdf`
2. **Extract** → `pypdf` reads page text
3. **Chunk** → LangChain splitter (1000 / 150)
4. **Embed** → FastEmbed (`BAAI/bge-small-en-v1.5`) creates vectors locally
5. **Index** → FAISS index written to disk (`index.faiss`, `index.pkl`) + `meta.json`
6. **Chat** → similarity search (top 6 chunks) → Groq LLM streams the answer with page citations

### API endpoints (created by FastAPI in `app.py`)

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/upload` | Upload + index a PDF (streams progress) |
| `GET` | `/api/docs` | List indexed documents |
| `GET` | `/api/docs/{id}/stats` | Chunk/vector integrity stats |
| `DELETE` | `/api/docs/{id}` | Delete PDF + vectors + metadata |
| `GET` | `/api/docs/{id}/pdf` | Serve the original PDF |
| `POST` | `/api/chat` | Ask a question (streams tokens + sources) |
| `GET` | `/` | Chat UI |

Embeddings are **not** a separate HTTP API — they are created inside `/api/upload` when a PDF is indexed.

---

## Storage & deletion

Every upload is stored in `data/<id>/`:

| File | Meaning |
|---|---|
| `source.pdf` | Original uploaded PDF |
| `index.faiss` | FAISS vector index |
| `index.pkl` | FAISS docstore / metadata pickle |
| `meta.json` | Doc id, name, pages, chunk count, etc. |

Deleting a document in the UI removes that whole folder (PDF + chunks + vectors) and its chat history.  
The ⓘ pill in the header shows chunk/vector counts and an integrity check.

`data/` and `.venv/` are ignored by git (see `.gitignore`).

---

## Test

With the server running:

```powershell
.\.venv\Scripts\python.exe test_flow.py
```

This uploads sample PDFs, checks vectors, queries, deletes one, and verifies disk cleanup (it wipes existing docs first).

---

## Quick checklist

1. Install **Python 3.12**
2. `python -m venv .venv` inside `project/`
3. Activate `.venv`
4. `pip install -r requirements.txt`
5. Create `.env` with `GROQ_API_KEY=...` (in `project/` or a parent folder)
6. `python app.py` → open http://127.0.0.1:8000
