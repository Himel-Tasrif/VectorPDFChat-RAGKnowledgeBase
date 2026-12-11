"""PDF Chat – RAG backend.

Stack: FastAPI + LangChain (RecursiveCharacterTextSplitter) + FAISS-CPU
       + FastEmbed (BAAI/bge-small-en-v1.5, local ONNX embeddings)
       + Groq chat completions (streaming).
Groq has no embeddings endpoint, so embeddings run locally; chat runs on Groq.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
# Load .env from this folder or any parent folder (yours lives in Simple_RAG/).
for _p in [HERE, *HERE.parents]:
    if (_p / ".env").exists():
        load_dotenv(_p / ".env")
        break

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from groq import Groq
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel
from pypdf import PdfReader

DATA = HERE / "data"
DATA.mkdir(exist_ok=True)
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
TOP_K = 6
MAX_MB = 50

if not os.getenv("GROQ_API_KEY"):
    raise SystemExit("GROQ_API_KEY not found in .env")

client = Groq()
embeddings = FastEmbedEmbeddings(model_name=EMBED_MODEL)
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=150, separators=["\n\n", "\n", ". ", " ", ""]
)

# doc_id -> {"meta": {...}, "store": FAISS}
DOCS: dict[str, dict] = {}
LOCK = threading.Lock()


def _load_existing() -> None:
    for d in DATA.iterdir():
        mp = d / "meta.json"
        if d.is_dir() and mp.exists() and (d / "index.faiss").exists():
            try:
                store = FAISS.load_local(
                    str(d), embeddings, allow_dangerous_deserialization=True
                )
                DOCS[d.name] = {"meta": json.loads(mp.read_text("utf-8")), "store": store}
            except Exception as e:  # corrupt index – skip
                print("skip", d.name, e)


_load_existing()

app = FastAPI(title="PDF Chat")


def _clean(t: str) -> str:
    t = t.replace("\x00", "")
    t = re.sub(r"-\n(?=\w)", "", t)  # de-hyphenate line breaks
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()


def _ev(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False) + "\n"


def _dir_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


@app.post("/api/upload")
def upload(file: UploadFile = File(...)):
    """Stores the PDF in data/<id>/, then streams NDJSON progress while indexing."""
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF file.")
    doc_id = uuid.uuid4().hex[:10]
    folder = DATA / doc_id
    folder.mkdir()
    pdf_path = folder / "source.pdf"
    with open(pdf_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    if pdf_path.stat().st_size > MAX_MB * 1024 * 1024:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(413, f"PDF too large (max {MAX_MB} MB).")
    filename = file.filename

    def gen():
        try:
            yield _ev({"type": "stage", "stage": "extract", "pct": 0, "msg": "Reading pages…"})
            reader = PdfReader(str(pdf_path))
            total = len(reader.pages)
            pages = []
            for i, page in enumerate(reader.pages, start=1):
                text = _clean(page.extract_text() or "")
                if text:
                    pages.append(Document(page_content=text, metadata={"page": i}))
                if i % 5 == 0 or i == total:
                    yield _ev({"type": "stage", "stage": "extract", "pct": i / total,
                               "msg": f"Extracting text · page {i}/{total}"})
            if not pages:
                raise ValueError("No selectable text found – this looks like a scanned PDF (OCR needed).")

            yield _ev({"type": "stage", "stage": "chunk", "pct": 0.5,
                       "msg": "Splitting with RecursiveCharacterTextSplitter…"})
            chunks = splitter.split_documents(pages)
            for n, c in enumerate(chunks):
                c.metadata["chunk"] = n
            texts = [c.page_content for c in chunks]
            yield _ev({"type": "stage", "stage": "chunk", "pct": 1, "msg": f"Created {len(chunks)} chunks"})

            vecs = []
            B = 16
            for s in range(0, len(texts), B):
                vecs.extend(embeddings.embed_documents(texts[s:s + B]))
                done = min(s + B, len(texts))
                yield _ev({"type": "stage", "stage": "embed", "pct": done / len(texts),
                           "msg": f"Embedding chunks · {done}/{len(texts)}"})

            yield _ev({"type": "stage", "stage": "index", "pct": 0.5, "msg": "Building FAISS index…"})
            store = FAISS.from_embeddings(
                list(zip(texts, vecs)), embeddings, metadatas=[c.metadata for c in chunks]
            )
            store.save_local(str(folder))
            meta = {
                "id": doc_id, "name": filename, "pages": total, "chunks": len(chunks),
                "vectors": store.index.ntotal, "dim": store.index.d,
                "size": pdf_path.stat().st_size, "created": int(time.time()),
            }
            (folder / "meta.json").write_text(json.dumps(meta), "utf-8")
            with LOCK:
                DOCS[doc_id] = {"meta": meta, "store": store}
            yield _ev({"type": "stage", "stage": "index", "pct": 1, "msg": "Saved to disk"})
            yield _ev({"type": "done", "doc": meta})
        except Exception as e:
            shutil.rmtree(folder, ignore_errors=True)
            yield _ev({"type": "error", "message": f"Could not process PDF: {e}"})

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.get("/api/docs")
def list_docs():
    metas = [d["meta"] for d in DOCS.values()]
    return sorted(metas, key=lambda m: m["created"], reverse=True)


@app.get("/api/docs/{doc_id}/stats")
def doc_stats(doc_id: str):
    """Integrity report: chunk count vs FAISS vector count vs files on disk."""
    d = DOCS.get(doc_id)
    if not d:
        raise HTTPException(404, "Not found")
    folder = DATA / doc_id
    store: FAISS = d["store"]
    return {
        **d["meta"],
        "vectors": store.index.ntotal,
        "dim": store.index.d,
        "docstore_chunks": len(store.docstore._dict),
        "consistent": store.index.ntotal == len(store.docstore._dict) == d["meta"]["chunks"],
        "files": sorted(p.name for p in folder.iterdir()),
        "path": str(folder),
        "disk_bytes": _dir_size(folder),
    }


@app.delete("/api/docs/{doc_id}")
def delete_doc(doc_id: str):
    """Removes the PDF, its chunks/vectors (FAISS index + docstore) and metadata."""
    with LOCK:
        d = DOCS.pop(doc_id, None)
    if d is None:
        raise HTTPException(404, "Not found")
    removed = {"name": d["meta"]["name"], "chunks": d["store"].index.ntotal}
    del d
    shutil.rmtree(DATA / doc_id, ignore_errors=True)
    removed["files_deleted"] = not (DATA / doc_id).exists()
    return {"ok": True, **removed}


@app.get("/api/docs/{doc_id}/pdf")
def get_pdf(doc_id: str):
    if doc_id not in DOCS:
        raise HTTPException(404, "Not found")
    return FileResponse(DATA / doc_id / "source.pdf", media_type="application/pdf")


class Msg(BaseModel):
    role: str
    content: str


class ChatReq(BaseModel):
    doc_id: str
    question: str
    history: list[Msg] = []


SYSTEM = (
    "You are a helpful assistant that answers questions about a PDF document. "
    "Use ONLY the provided context excerpts. Each excerpt is tagged [Page N]. "
    "Cite pages inline like (p. 4) when you use them. If the answer is not in the "
    "context, say you couldn't find it in the document instead of guessing. "
    "Format answers in clear Markdown (short paragraphs, bullet lists, tables or "
    "bold where useful)."
)


@app.post("/api/chat")
def chat(req: ChatReq):
    doc = DOCS.get(req.doc_id)
    if not doc:
        raise HTTPException(404, "Document not found – please upload it again.")
    store: FAISS = doc["store"]

    # Fold the previous user turn into the query so follow-ups ("and its cost?") retrieve well.
    prev_users = [m.content for m in req.history if m.role == "user"][-1:]
    query = " ".join(prev_users + [req.question])
    hits = store.similarity_search_with_score(query, k=TOP_K)
    ctx = "\n\n".join(f"[Page {d.metadata['page']}] {d.page_content}" for d, _ in hits)
    sources = [
        {"page": d.metadata["page"], "text": d.page_content[:320]} for d, _ in hits
    ]

    messages = [{"role": "system", "content": SYSTEM + "\n\nContext:\n" + ctx}]
    messages += [
        {"role": m.role, "content": m.content}
        for m in req.history[-10:]
        if m.role in ("user", "assistant")
    ]
    messages.append({"role": "user", "content": req.question})

    def gen():
        yield _ev({"type": "sources", "sources": sources})
        try:
            stream = client.chat.completions.create(
                model=MODEL, messages=messages, temperature=0.2, stream=True,
                reasoning_effort="medium", reasoning_format="parsed"
            )
            for part in stream:
                delta = part.choices[0].delta
                think = getattr(delta, "reasoning", None)
                if think:
                    yield _ev({"type": "thinking", "text": think})
                tok = delta.content
                if tok:
                    yield _ev({"type": "token", "text": tok})
        except Exception as e:
            yield _ev({"type": "error", "message": str(e)})
        yield _ev({"type": "done"})

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000)
