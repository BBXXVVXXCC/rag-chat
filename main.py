import os
import traceback
import logging
from datetime import datetime
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from openai import OpenAI
from collections import defaultdict
from typing import List, Dict, Optional

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import KNOWLEDGE_BASE_DIR
from src.main import RAGPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("app.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

DEEPSEEK_API_KEY = "sk-4c421740ea774d2ab39141df1877a762"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

MAX_HISTORY_TURNS = 5

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)

pipeline: Optional[RAGPipeline] = None

session_history = defaultdict(list)
session_info = defaultdict(dict)

class ChatRequest(BaseModel):
    session_id: str
    query: str

class NewSessionResponse(BaseModel):
    session_id: str
    message: str

class HistoryResponse(BaseModel):
    session_id: str
    history: List[Dict[str, str]]

class DBStatsResponse(BaseModel):
    total_chunks: int
    source_docs: List[str]

class DocItem(BaseModel):
    id: str
    content: str
    metadata: Dict

class SearchRequest(BaseModel):
    query: str
    k: int = 3

def log_error(error: Exception, context: str = ""):
    timestamp = datetime.now().isoformat()
    error_msg = f"[{timestamp}] ERROR in {context}: {str(error)}"
    logger.error(error_msg)
    logger.error(traceback.format_exc())
    return error_msg

def init_pipeline():
    global pipeline
    if pipeline is None:
        logger.info("初始化RAG管道...")
        pipeline = RAGPipeline()
        pipeline.build_knowledge_base(kb_dir=KNOWLEDGE_BASE_DIR, force_rebuild=False)
        logger.info("RAG管道初始化完成")

@app.post("/chat")
async def chat(req: ChatRequest):
    try:
        if pipeline is None:
            init_pipeline()

        result = pipeline.search(req.query, top_k=5)
        context = result.get("merged_context", "")

        history = session_history[req.session_id][-MAX_HISTORY_TURNS*2:]

        messages = [
            {"role": "system", "content": "你是一位专业、友善的管理知识顾问。请根据提供的参考资料，用自然、清晰的方式回答用户问题。回答要全面有条理，同时保持简洁易懂。使用Markdown格式让内容更易读：用小标题组织结构，用列表展示要点。如果参考资料中没有相关信息，请诚实地说明，不要编造内容。语气要专业但不失亲和力，让用户感到你真正在帮助他们。"}
        ]
        for turn in history:
            messages.append({"role": "user", "content": turn["user"]})
            messages.append({"role": "assistant", "content": turn["assistant"]})

        user_message = f"参考资料：\n{context}\n\n用户问题：{req.query}"
        messages.append({"role": "user", "content": user_message})

        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=messages,
            temperature=0.7
        )
        answer = response.choices[0].message.content

        session_history[req.session_id].append({"user": req.query, "assistant": answer})

        if not session_info[req.session_id]:
            session_info[req.session_id] = {"created_at": datetime.now().isoformat()}

        return {"answer": answer}

    except Exception as e:
        log_error(e, "chat endpoint")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/new_session", response_model=NewSessionResponse)
async def new_session():
    try:
        session_id = f"session-{datetime.now().timestamp()}"
        session_info[session_id] = {"created_at": datetime.now().isoformat()}
        logger.info(f"New session created: {session_id}")
        return {"session_id": session_id, "message": "新会话已创建"}
    except Exception as e:
        log_error(e, "new_session endpoint")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/history/{session_id}", response_model=HistoryResponse)
async def get_history(session_id: str):
    try:
        history = session_history.get(session_id, [])
        return {"session_id": session_id, "history": history}
    except Exception as e:
        log_error(e, "get_history endpoint")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/sessions")
async def list_sessions():
    try:
        sessions = []
        for session_id, info in session_info.items():
            sessions.append({
                "session_id": session_id,
                "created_at": info.get("created_at", ""),
                "message_count": len(session_history.get(session_id, []))
            })
        return {"sessions": sessions}
    except Exception as e:
        log_error(e, "list_sessions endpoint")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    try:
        if session_id in session_history:
            del session_history[session_id]
        if session_id in session_info:
            del session_info[session_id]
        logger.info(f"Session deleted: {session_id}")
        return {"message": "会话已删除"}
    except Exception as e:
        log_error(e, "delete_session endpoint")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/db/stats", response_model=DBStatsResponse)
async def get_db_stats():
    try:
        if pipeline is None:
            init_pipeline()

        all_chunks = pipeline.all_chunks if pipeline else []
        source_docs = list(set(c.get("source_doc", "") for c in all_chunks))

        return {"total_chunks": len(all_chunks), "source_docs": source_docs}
    except Exception as e:
        log_error(e, "get_db_stats endpoint")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/db/search")
async def search_db(req: SearchRequest):
    try:
        if pipeline is None:
            init_pipeline()

        result = pipeline.search(req.query, top_k=req.k)
        chunks = result.get("retrieved_chunks", [])

        results = []
        for i, chunk in enumerate(chunks):
            results.append({
                "id": str(i),
                "content": chunk.get("content", "")[:500] + "..." if len(chunk.get("content", "")) > 500 else chunk.get("content", ""),
                "metadata": {
                    "source_doc": chunk.get("source_doc", ""),
                    "chapter": chunk.get("chapter", ""),
                    "rrf_score": chunk.get("rrf_score", 0)
                }
            })
        return {"results": results}
    except Exception as e:
        log_error(e, "search_db endpoint")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/db/chunks")
async def get_all_chunks(limit: int = 20, offset: int = 0):
    try:
        if pipeline is None:
            init_pipeline()

        all_chunks = pipeline.all_chunks if pipeline else []
        chunks = []
        for i, chunk in enumerate(all_chunks):
            if i >= offset and len(chunks) < limit:
                chunks.append({
                    "id": chunk.get("chunk_id", str(i)),
                    "content": chunk.get("content", "")[:300] + "..." if len(chunk.get("content", "")) > 300 else chunk.get("content", "")
                })
        return {"chunks": chunks, "total": len(all_chunks)}
    except Exception as e:
        log_error(e, "get_all_chunks endpoint")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/logs")
async def get_logs(lines: int = 50):
    try:
        if os.path.exists("app.log"):
            with open("app.log", "r", encoding="utf-8") as f:
                all_lines = f.readlines()
                recent_lines = all_lines[-lines:]
                return {"logs": "".join(recent_lines)}
        return {"logs": "日志文件不存在"}
    except Exception as e:
        log_error(e, "get_logs endpoint")
        raise HTTPException(status_code=500, detail=str(e))

@app.on_event("startup")
async def startup_event():
    init_pipeline()

app.mount("/", StaticFiles(directory="static", html=True), name="static")
