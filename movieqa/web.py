"""Loopback-only web app with durable, isolated conversations."""
import json
import os
import sqlite3
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .data import load_dataset, read_json
from .interactive import InteractivePipeline, dialogue_config
from .providers import ModelError, ProviderClient
from .retrieval import Retriever
from .pipeline import context_query, PROTOCOL


def create_app(config_path=None):
    path = Path(config_path or os.environ.get("MOVIEQA_CONFIG", "config.json"))
    config = read_json(path)
    movies, _, _ = load_dataset(config["data_dir"])
    catalog = {m["imdb_key"]: m for m in movies}
    if config.get('official_backend'):
        from .official import OfficialRetriever
        retriever = OfficialRetriever(config)
    else:
        retriever = Retriever(config)
    corpus_manifest=read_json(Path(config['index_dir'])/'corpus_manifest.json')
    # Optional local encoder service; precomputed benchmark vectors remain supported.
    if config.get("encoder_url"):
        from .remote_encoder import EncoderClient
        retriever.query_encoder = EncoderClient(config["encoder_url"]).encode_one
    client = ProviderClient(dialogue_config(config))
    pipeline = InteractivePipeline(config, retriever, client)
    state_dir = Path(config["state_dir"])
    chat_db = state_dir / "chats.sqlite3"
    active_sessions = set()
    active_lock = threading.Lock()

    def connect():
        db = sqlite3.connect(chat_db, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA journal_mode=WAL")
        return db

    with connect() as db:
        db.execute("CREATE TABLE IF NOT EXISTS chats(id TEXT PRIMARY KEY,title TEXT,movie_id TEXT,created TEXT DEFAULT CURRENT_TIMESTAMP,updated TEXT DEFAULT CURRENT_TIMESTAMP)")
        db.execute("CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY AUTOINCREMENT,chat_id TEXT,role TEXT,content TEXT,result TEXT,created TEXT DEFAULT CURRENT_TIMESTAMP)")
    app = FastAPI(title="MovieQA Studio", docs_url="/api/docs")
    static = Path(__file__).resolve().parent.parent / "web"
    app.mount("/static", StaticFiles(directory=static), name="static")

    @app.middleware("http")
    async def local_requests(request: Request, call_next):
        # No cross-origin state changes, even when a browser visits an untrusted page.
        origin = request.headers.get("origin")
        host = request.headers.get("host", "")
        if request.method not in ("GET", "HEAD") and origin and origin not in ("http://" + host, "https://" + host):
            from fastapi.responses import JSONResponse
            return JSONResponse({"detail": "cross_origin_request_rejected"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'"
        return response

    @app.get("/")
    def index():
        return FileResponse(static / "index.html")

    @app.get("/api/status")
    def status():
        auth = config.get("authorization", {})
        ready=bool(retriever.chunks)
        if config.get('official_backend'):ready=ready and retriever.vectors is not None and (Path(config['index_dir'])/'graph_manifest.json').exists()
        return {"ready": ready, "corpus_movies": len(retriever.by_movie), "chunks": len(retriever.chunks), "graph_edges": retriever.graph.number_of_edges(), "generation_authorized": bool(auth.get("enabled")), "providers": {k: {"label": v["label"], "enabled": v.get("enabled", False), "model": v.get("model"), "authorized": k in auth.get("allowed_providers", [])} for k, v in config["providers"].items()}, "roles": config["roles"], "protocol": PROTOCOL, "official_backend":bool(config.get("official_backend")), "max_revisions":config.get("max_revisions",3),'source_count':len(corpus_manifest.get('sources',{})),'source_coverage':corpus_manifest.get('sources',{}),'long_plot_movies':corpus_manifest.get('long_plot_movies')}

    @app.get("/api/movies")
    def list_movies():
        return [{"id": m["imdb_key"], "name": m["name"], "year": m["year"], "available": bool(retriever.by_movie.get(m["imdb_key"]))} for m in sorted(movies, key=lambda m: m["name"].casefold())]

    @app.get("/api/chats")
    def list_chats():
        with connect() as db:
            return [dict(r) for r in db.execute("SELECT * FROM chats ORDER BY updated DESC,id")]

    class NewChat(BaseModel):
        movie_id: str
        title: str = Field(default="新的电影对话", max_length=100)

    @app.post("/api/chats")
    def new_chat(payload: NewChat):
        if payload.movie_id not in catalog:
            raise HTTPException(400, "unknown_movie")
        cid = uuid.uuid4().hex
        with connect() as db:
            db.execute("INSERT INTO chats(id,title,movie_id) VALUES(?,?,?)", (cid, payload.title, payload.movie_id))
        return {"id": cid}

    @app.get("/api/chats/{cid}")
    def get_chat(cid: str):
        with connect() as db:
            chat = db.execute("SELECT * FROM chats WHERE id=?", (cid,)).fetchone()
            if not chat:
                raise HTTPException(404, "chat_not_found")
            messages = [dict(r) for r in db.execute("SELECT * FROM messages WHERE chat_id=? ORDER BY id", (cid,))]
        for m in messages:
            m["result"] = json.loads(m["result"]) if m["result"] else None
        return {**dict(chat), "messages": messages}

    @app.delete("/api/chats/{cid}")
    def delete_chat(cid: str):
        with active_lock:
            if cid in active_sessions:
                raise HTTPException(409, "chat_is_generating")
        with connect() as db:
            db.execute("DELETE FROM messages WHERE chat_id=?", (cid,))
            db.execute("DELETE FROM chats WHERE id=?", (cid,))
        return {"deleted": True}

    class Rename(BaseModel):
        title: str = Field(min_length=1, max_length=100)

    @app.patch("/api/chats/{cid}")
    def rename_chat(cid: str, payload: Rename):
        with connect() as db:
            db.execute("UPDATE chats SET title=?,updated=CURRENT_TIMESTAMP WHERE id=?", (payload.title, cid))
        return {"updated": True}

    class Question(BaseModel):
        question: str = Field(min_length=1, max_length=4000)
        method: str = "agent"
        planner: str = "local"
        answerer: str = "local"
        verifier: str = "local"

    @app.post("/api/chats/{cid}/ask")
    def ask(cid: str, payload: Question):
        if not status()['ready']:raise HTTPException(409,'knowledge_index_not_ready')
        if payload.method not in ("agent", "agent_no_rewrite", "kg2rag", "hybrid_rag", "full_context", "closed_book", "retrieve_only"):
            raise HTTPException(400, "unknown_method")
        if any(p not in config["providers"] for p in (payload.planner, payload.answerer, payload.verifier)):
            raise HTTPException(400, "unknown_provider")
        if config.get('official_backend') and payload.answerer != 'local':
            raise HTTPException(400, 'official_experiment_requires_llama3_answerer')
        with active_lock:
            if cid in active_sessions:
                raise HTTPException(409, "chat_is_generating")
            active_sessions.add(cid)
        try:
            chat = get_chat(cid)
            history = [{"role": m["role"], "content": m["content"]} for m in chat["messages"][-6:]]
            if payload.method == "retrieve_only":
                evidence, trace = retriever.retrieve(context_query(payload.question, history), chat["movie_id"], "kg2rag")
                result = {"status": "retrieval_only", "method": "retrieve_only", "evidence": evidence, "retrieval": trace, "calls": [], "stages": [], "usage": {}, "elapsed_s": trace["elapsed_s"], "model_call_count": 0, "answer": {"answer": "已检索到以下剧情材料。当前为仅检索模式，没有调用语言模型生成答案。", "citations": [c["id"] for c in evidence], "answer_index": None}}
            else:
                roles = {"planner": payload.planner, "answerer": payload.answerer, "verifier": payload.verifier}
                result = pipeline.run(payload.question, chat["movie_id"], catalog[chat["movie_id"]]["name"], method=payload.method, roles=roles, history=history)
            response_text = result.get("answer", {}).get("answer") or "本次回答未完成：" + result.get("error", "unknown_error")
            with connect() as db:
                db.execute("INSERT INTO messages(chat_id,role,content) VALUES(?,?,?)", (cid, "user", payload.question))
                db.execute("INSERT INTO messages(chat_id,role,content,result) VALUES(?,?,?,?)", (cid, "assistant", response_text, json.dumps(result, ensure_ascii=False)))
                title = payload.question[:28] if not chat["messages"] else chat["title"]
                db.execute("UPDATE chats SET title=?,updated=CURRENT_TIMESTAMP WHERE id=?", (title, cid))
            return result
        except ModelError as exc:
            raise HTTPException(409, str(exc)) from exc
        finally:
            with active_lock:
                active_sessions.discard(cid)

    return app
