"""End-to-end check: upload -> vectors -> query -> second upload -> delete -> cleanup."""
import json, sys, time
from pathlib import Path
import httpx

BASE = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PDF1 = ROOT.parent / "Haor_Master_Plan_Volume_1.pdf"
PDF2 = ROOT.parent / "Haor-Master-Plan-Volume-2.pdf"
c = httpx.Client(base_url=BASE, timeout=900)
ok = True
def check(label, cond, extra=""):
    global ok; ok &= bool(cond)
    print(("PASS " if cond else "FAIL "), label, extra)

def upload(path):
    t = time.time(); stages = []; doc = None
    with c.stream("POST", "/api/upload", files={"file": (path.name, path.read_bytes(), "application/pdf")}) as r:
        for line in r.iter_lines():
            if not line: continue
            ev = json.loads(line)
            if ev["type"] == "stage" and (not stages or stages[-1] != ev["stage"]): stages.append(ev["stage"])
            if ev["type"] == "done": doc = ev["doc"]
            if ev["type"] == "error": print("ERR", ev["message"])
    print(f"   uploaded {path.name} in {time.time()-t:.0f}s, stages={stages}")
    return doc

def ask(doc_id, q):
    ev = {"thinking": 0, "token": 0, "sources": 0}; text = ""
    with c.stream("POST", "/api/chat", json={"doc_id": doc_id, "question": q, "history": []}) as r:
        for line in r.iter_lines():
            if not line: continue
            e = json.loads(line)
            if e["type"] in ev: ev[e["type"]] += 1
            if e["type"] == "token": text += e["text"]
            if e["type"] == "error": print("ERR", e["message"])
    return ev, text

# 0. clean slate
for d in c.get("/api/docs").json(): c.delete(f"/api/docs/{d['id']}")
check("clean slate: no docs", c.get("/api/docs").json() == [])
check("clean slate: data/ has no doc folders", not [p for p in DATA.iterdir() if p.is_dir()])

# 1. upload vol 1
d1 = upload(PDF1)
check("upload returned doc with chunks", d1 and d1["chunks"] > 0, f"pages={d1['pages']} chunks={d1['chunks']} vectors={d1['vectors']}")
f1 = DATA / d1["id"]
check("files saved in data/<id>/", {p.name for p in f1.iterdir()} == {"source.pdf", "index.faiss", "index.pkl", "meta.json"}, str(sorted(p.name for p in f1.iterdir())))
s = c.get(f"/api/docs/{d1['id']}/stats").json()
check("FAISS vectors == chunks == docstore", s["consistent"] and s["vectors"] == s["chunks"] == s["docstore_chunks"], f"{s['vectors']}x{s['dim']}")

# 2. independent reload of the index from disk
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import FastEmbedEmbeddings
emb = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
st = FAISS.load_local(str(f1), emb, allow_dangerous_deserialization=True)
check("index reloads from disk with same count", st.index.ntotal == d1["chunks"], str(st.index.ntotal))
hits = st.similarity_search("stakeholder consultation", k=3)
check("similarity search on reloaded index works", len(hits) == 3, f"top page={hits[0].metadata['page']}")

# 3. query through API
ev, text = ask(d1["id"], "What is this document about? Answer in 2 sentences.")
check("chat streams sources + thinking + tokens", ev["sources"] == 1 and ev["thinking"] > 0 and ev["token"] > 5, str(ev))
print("   answer:", text[:200].replace("\n", " "))

# 4. second PDF, then delete it
d2 = upload(PDF2)
check("second upload ok", d2 and d2["chunks"] > 0, f"chunks={d2['chunks']}")
check("two docs listed", len(c.get("/api/docs").json()) == 2)
f2 = DATA / d2["id"]
r = c.delete(f"/api/docs/{d2['id']}").json()
check("delete reports chunks removed", r["ok"] and r["chunks"] == d2["chunks"] and r["files_deleted"], str(r))
check("doc 2 folder gone from disk", not f2.exists())
check("doc 2 gone from list + queries 404", [d["id"] for d in c.get("/api/docs").json()] == [d1["id"]] and c.post("/api/chat", json={"doc_id": d2["id"], "question": "hi"}).status_code == 404)
check("doc 1 untouched and still answers", f1.exists() and ask(d1["id"], "Name one chapter.")[0]["token"] > 0)
print("\nALL PASSED" if ok else "\nSOME FAILED"); sys.exit(0 if ok else 1)
