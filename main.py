import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import time
import uuid
import contextlib
import requests
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from docx import Document
import fitz
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ollama import Client as OllamaClient
from langdetect import detect
from langdetect.lang_detect_exception import LangDetectException
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

# ================= Voice Libraries =================
import speech_recognition as sr
from gtts import gTTS
from pydub import AudioSegment

ANSWER_CACHE = {}

# =====================================
# Load Environment Variables
# =====================================
load_dotenv()

# =====================================
# Ollama Configuration
# =====================================
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "localhost")
OLLAMA_PORT = int(os.getenv("OLLAMA_PORT", "11434"))
OLLAMA_BASE_URL = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}"

# =====================================
# Logging
# =====================================
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("general_rag_api")

# =====================================
# Settings (env-driven; no extra deps)
# =====================================
@dataclass(frozen=True)
class Settings:
    ollama_host: str
    ollama_port: int
    ollama_base_url: str
    ollama_model: str
    allowed_origins: List[str]
    data_dir: Path
    max_upload_files: int
    max_upload_bytes: int
    session_ttl_seconds: int
    cleanup_interval_seconds: int
    chunk_size: int
    chunk_overlap: int
    retrieval_k: int
    retrieval_k_vector: int
    retrieval_k_bm25: int
    rrf_k: int
    include_audio_default: bool

def _parse_bool(value: Optional[str], default: bool) -> bool:
    if value is None:
        return default
    v = value.strip().lower()
    return v in {"1", "true", "yes", "y", "on"}

def load_settings() -> Settings:
    load_dotenv()  # Reload to ensure latest values
    allowed_origins_raw = (os.getenv("ALLOWED_ORIGINS") or "").strip()
    allowed_origins = [o.strip() for o in allowed_origins_raw.split(",") if o.strip()]
    data_dir = Path(os.getenv("DATA_DIR", "vector_db")).resolve()
    max_upload_files = int(os.getenv("MAX_UPLOAD_FILES", "5"))
    max_upload_bytes = int(os.getenv("MAX_UPLOAD_BYTES", str(25 * 1024 * 1024)))
    session_ttl_seconds = int(os.getenv("SESSION_TTL_SECONDS", str(60 * 60)))
    cleanup_interval_seconds = int(os.getenv("CLEANUP_INTERVAL_SECONDS", "300"))
    chunk_size = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "100"))
    retrieval_k = int(os.getenv("RETRIEVAL_K", "8"))
    retrieval_k_vector = int(os.getenv("RETRIEVAL_K_VECTOR", "10"))
    retrieval_k_bm25 = int(os.getenv("RETRIEVAL_K_BM25", "10"))
    rrf_k = int(os.getenv("RRF_K", "60"))
    ollama_host = os.getenv("OLLAMA_HOST", "localhost")
    ollama_port = int(os.getenv("OLLAMA_PORT", "11434"))
    ollama_base_url = f"http://{ollama_host}:{ollama_port}"
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:14b-instruct-q4_K_M")
    include_audio_default = _parse_bool(os.getenv("INCLUDE_AUDIO_DEFAULT"), False)
    return Settings(
        ollama_host=ollama_host,
        ollama_port=ollama_port,
        ollama_base_url=ollama_base_url,
        ollama_model=ollama_model,
        allowed_origins=allowed_origins,
        data_dir=data_dir,
        max_upload_files=max_upload_files,
        max_upload_bytes=max_upload_bytes,
        session_ttl_seconds=session_ttl_seconds,
        cleanup_interval_seconds=cleanup_interval_seconds,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        retrieval_k=retrieval_k,
        retrieval_k_vector=retrieval_k_vector,
        retrieval_k_bm25=retrieval_k_bm25,
        rrf_k=rrf_k,
        include_audio_default=include_audio_default,
    )

# =====================================
# Languages
# =====================================
LANGUAGE_MAP = {
    "en": "English",
    "hi": "Hindi",
    "mr": "Marathi",
    "ar": "Arabic",
    "gu": "Gujarati",
    "english": "English",
    "hindi": "Hindi",
    "marathi": "Marathi",
    "arabic": "Arabic",
    "gujarati": "Gujarati",
    "हिंदी": "Hindi",
    "मराठी": "Marathi",
    "ગુજરાતી": "Gujarati",
    "العربية": "Arabic",
}
SUPPORTED_LANG_CODES = {"en", "hi", "mr", "ar", "gu"}

GTTS_LANG_FALLBACK = {
    "en": "en",
    "hi": "hi",
    "mr": "en",
    "ar": "ar",
    "gu": "en",
}

def normalize_language(lang_input: Optional[str]) -> Optional[str]:
    if not lang_input:
        return None
    key = lang_input.strip().lower()
    for code_or_name, canonical_name in LANGUAGE_MAP.items():
        if key == code_or_name.lower() or key == canonical_name.lower():
            for k, v in LANGUAGE_MAP.items():
                if v == canonical_name and len(k) == 2:
                    return k
    return None

def detect_language(text: str) -> str:
    try:
        lang = detect(text)
        return lang if lang in SUPPORTED_LANG_CODES else "en"
    except LangDetectException:
        return "en"
    except Exception:
        logger.exception("Language detection failed")
        return "en"

# =====================================
# File + text utilities
# =====================================
def utc_now() -> datetime:
    return datetime.now(timezone.utc)

def safe_original_filename(filename: str) -> str:
    name = (filename or "file").strip()
    name = Path(name).name
    name = re.sub(r"[^a-zA-Z0-9.\-_()]+", "_", name)
    return name[:200] or "file"

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def read_pdf(file_path: Path, source_name: str) -> str:
    doc = fitz.open(str(file_path))
    parts: List[str] = []
    for i, page in enumerate(doc, start=1):
        page_text = page.get_text()
        if page_text and page_text.strip():
            parts.append(f"\n[Source: {source_name} | Page: {i}]\n{page_text}")
    return "\n".join(parts)

def read_excel(file_path: Path, source_name: str) -> str:
    df = pd.read_excel(str(file_path))
    return f"[Source: {source_name}]\n{df.to_string(index=False)}"

def read_docx(file_path: Path, source_name: str) -> str:
    doc = Document(file_path)
    text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
    return f"[Source: {source_name}]\n{text}"

def read_txt(file_path: Path, source_name: str) -> str:
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    return f"[Source: {source_name}]\n{text}"

def read_csv(file_path: Path, source_name: str) -> str:
    df = pd.read_csv(file_path)
    return f"[Source: {source_name}]\n{df.to_string(index=False)}"

def chunk_text(text: str, *, chunk_size: int, chunk_overlap: int) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", "?", "!"],
    )
    return splitter.split_text(text)

def extract_relevant_sentences(chunks, question, max_sentences=6):
    import re
    question_words = set(question.lower().split())
    scored_sentences = []
    for chunk in chunks:
        sentences = re.split(r'(?<=[.!?]) +', chunk)
        for sent in sentences:
            score = sum(word in sent.lower() for word in question_words)
            if score > 0:
                scored_sentences.append((score, sent))
    scored_sentences.sort(reverse=True)
    return " ".join([s[1] for s in scored_sentences[:max_sentences]])

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+", re.UNICODE)
def bm25_tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]

# =====================================
# Agent routing
# =====================================
def classify_question_type(question: str) -> str:
    return "general"

# =====================================
# LLM (Ollama-based)
# =====================================
def _call_ollama(ollama_client, model, system_msg, user_msg):
    prompt = f"{system_msg}\n\n{user_msg}"

    # Use the base URL from settings
    base_url = os.getenv("OLLAMA_BASE_URL", f"http://{os.getenv('OLLAMA_HOST', 'localhost')}:{os.getenv('OLLAMA_PORT', '11434')}")
    
    response = requests.post(
        f"{base_url}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_predict": 500
            }
        },
        timeout=999
    )

    if response.status_code != 200:
        raise Exception(f"Ollama error: {response.text}")

    return response.json().get("response", "")

def ask_llm(
    request: Request,
    model: str,
    context: str,
    question: str,
    language: str,
    agent_type: str,
) -> str:
    lang_name = LANGUAGE_MAP.get(language, "English")
    system_common = (
        "You are an intelligent document analysis assistant. "
        "Rules: "
        "- Use ONLY the given context. "
        "- Do NOT guess or add external knowledge. "
        "- If information is missing: reply exactly: "
        "Not mentioned in the document. "
        "- ALWAYS include source reference markers like: [Source: X | Page: Y]. "
        "- NEVER use asterisk (*). "
        f"- Answer ONLY in {lang_name}. "
    )
    system_msg = system_common + (
        "Provide clear and structured answers. "
        "- Use bullet points if helpful (no asterisks). "
        "- Be concise and accurate."
    )
    user_msg = f"Context:\n{context}\nQuestion:\n{question}"
    ollama_client = request.app.state.ollama_client
    return _call_ollama(ollama_client, model, system_msg, user_msg)

def reformat_answer(
    request: Request,
    model: str,
    previous_answer: str,
    user_request: str,
    language: str,
) -> str:
    lang_name = LANGUAGE_MAP.get(language, "English")
    system_msg = (
        "Reformat the answer based on the user request. "
        "Rules: "
        "- Do NOT add new information. "
        f"- Only reformat or translate to {lang_name}. "
        "- Preserve all source references. "
        "- Maintain a professional format. "
        "- NEVER use asterisk (*). "
    )
    user_msg = f"Previous Answer:\n{previous_answer}\nUser Request:\n{user_request}"
    ollama_client = request.app.state.ollama_client
    return _call_ollama(ollama_client, model, system_msg, user_msg)

# =====================================
# Voice
# =====================================
def clean_text_for_tts(text: str) -> str:
    text = re.sub(r"[•●▪■◆►▶➤*]", " ", text)
    text = re.sub(r"[|=_#`~<>]", "  ", text)
    text = re.sub(r"\s+", "  ", text)
    text = text.replace(": ", "  ").replace("; ", "  ").replace("/ ", "  ")
    return text.strip()

def text_to_speech_base64(text: str, lang_code: str) -> str:
    clean_text = clean_text_for_tts(text)
    tts_lang = GTTS_LANG_FALLBACK.get(lang_code, "en")
    temp_dir = tempfile.mkdtemp()
    try:
        audio_path = os.path.join(temp_dir, "answer.mp3")
        tts = gTTS(text=clean_text, lang=tts_lang)
        tts.save(audio_path)
        with open(audio_path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

def speech_base64_to_text(audio_base64: str) -> str:
    temp_dir = tempfile.mkdtemp()
    try:
        audio_bytes = base64.b64decode(audio_base64)
        audio_path = os.path.join(temp_dir, "input_audio")
        with open(audio_path, "wb") as f:
            f.write(audio_bytes)
        sound = AudioSegment.from_file(audio_path)
        wav_path = os.path.join(temp_dir, "audio.wav")
        sound.export(wav_path, format="wav")
        recognizer = sr.Recognizer()
        with sr.AudioFile(wav_path) as source:
            audio_data = recognizer.record(source)
            return recognizer.recognize_google(audio_data)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

# =====================================
# Session store (TTL + disk cleanup)
# =====================================
class SessionState:
    def __init__(
        self,
        *,
        session_id: str,
        created_at: datetime,
        expires_at: datetime,
        db_dir: Path,
        files: List[str],
    ):
        self.session_id = session_id
        self.created_at = created_at
        self.expires_at = expires_at
        self.db_dir = db_dir
        self.files = files
        self.last_answer: Optional[str] = None
        self._vector_db: Optional[FAISS] = None
        self._chunks: Optional[List[str]] = None
        self._tokenized_chunks: Optional[List[List[str]]] = None
        self._date_index: Optional[List[Dict[str, Any]]] = None
        self._lock = asyncio.Lock()

    def is_expired(self, now: datetime) -> bool:
        return now >= self.expires_at

    async def load_chunks(self) -> List[str]:
        async with self._lock:
            if self._chunks is not None:
                return self._chunks
            chunks_path = self.db_dir / "chunks.json"
            with chunks_path.open("r", encoding="utf-8") as f:
                self._chunks = json.load(f)
            return self._chunks

    async def load_tokenized_chunks(self) -> List[List[str]]:
        async with self._lock:
            if self._tokenized_chunks is not None:
                return self._tokenized_chunks
            tok_path = self.db_dir / "tokenized_chunks.json"
            with tok_path.open("r", encoding="utf-8") as f:
                self._tokenized_chunks = json.load(f)
            return self._tokenized_chunks

    async def load_date_index(self) -> List[Dict[str, Any]]:
        async with self._lock:
            if self._date_index is not None:
                return self._date_index
            p = self.db_dir / "date_index.json"
            if not p.exists():
                self._date_index = []
                return self._date_index
            with p.open("r", encoding="utf-8") as f:
                self._date_index = json.load(f)
            return self._date_index

    async def load_vector_db(self, embeddings: HuggingFaceEmbeddings) -> FAISS:
        async with self._lock:
            if self._vector_db is not None:
                return self._vector_db
            self._vector_db = FAISS.load_local(
                str(self.db_dir),
                embeddings,
                allow_dangerous_deserialization=True,
            )
            return self._vector_db

class SessionStore:
    def __init__(self, *, base_dir: Path, ttl_seconds: int):
        self._base_dir = base_dir
        self._ttl_seconds = ttl_seconds
        self._sessions: Dict[str, SessionState] = {}
        self._lock = asyncio.Lock()

    def _session_dir(self, session_id: str) -> Path:
        return self._base_dir / f"session_{session_id}"

    async def create_session(self, *, session_id: str, files: List[str]) -> SessionState:
        now = utc_now()
        expires_at = now.timestamp() + self._ttl_seconds
        db_dir = self._session_dir(session_id)
        db_dir.mkdir(parents=True, exist_ok=False)
        state = SessionState(
            session_id=session_id,
            created_at=now,
            expires_at=datetime.fromtimestamp(expires_at, tz=timezone.utc),
            db_dir=db_dir,
            files=files,
        )
        async with self._lock:
            self._sessions[session_id] = state
        return state

    async def get(self, session_id: str) -> SessionState:
        now = utc_now()
        async with self._lock:
            s = self._sessions.get(session_id)
            if not s:
                raise KeyError(session_id)
            if s.is_expired(now):
                await self.delete(session_id)
                raise KeyError(session_id)
            return s

    async def delete(self, session_id: str) -> None:
        async with self._lock:
            s = self._sessions.pop(session_id, None)
            if s:
                shutil.rmtree(s.db_dir, ignore_errors=True)

    async def cleanup_expired(self) -> int:
        now = utc_now()
        async with self._lock:
            expired = [sid for sid, s in self._sessions.items() if s.is_expired(now)]
            for sid in expired:
                await self.delete(sid)
            return len(expired)

# =====================================
# Retrieval (Hybrid: Vector + BM25 + RRF)
# =====================================
def rrf_fuse(
    *,
    vector_texts: List[str],
    bm25_texts: List[str],
    rrf_k: int,
    out_k: int,
) -> List[str]:
    scores: Dict[str, float] = {}
    for rank, text in enumerate(vector_texts, start=1):
        scores[text] = scores.get(text, 0.0) + 1.0 / (rrf_k + rank)
    for rank, text in enumerate(bm25_texts, start=1):
        scores[text] = scores.get(text, 0.0) + 1.0 / (rrf_k + rank)
    return [t for t, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:out_k]]

async def hybrid_retrieval(
    *,
    session: SessionState,
    embeddings: HuggingFaceEmbeddings,
    question: str,
    k: int,
    k_vector: int,
    k_bm25: int,
    rrf_k: int,
) -> List[str]:
    vector_db = await session.load_vector_db(embeddings)
    vector_docs = vector_db.similarity_search(question, k=k_vector)
    vector_texts = [d.page_content for d in vector_docs]
    chunks = await session.load_chunks()
    tokenized_chunks = await session.load_tokenized_chunks()
    bm25 = BM25Okapi(tokenized_chunks)
    query_tokens = bm25_tokenize(question)
    bm25_scores = bm25.get_scores(query_tokens)
    top_idx = np.argsort(bm25_scores)[::-1][:k_bm25]
    bm25_texts = [chunks[int(i)] for i in top_idx]
    fused = rrf_fuse(vector_texts=vector_texts, bm25_texts=bm25_texts, rrf_k=rrf_k, out_k=k)
    return fused

# =====================================
# FastAPI app (with lifespan + cleanup)
# =====================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = load_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    # Initialize Ollama client (kept for compatibility even if unused directly)
    ollama_client = OllamaClient(host=settings.ollama_base_url)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    sessions = SessionStore(base_dir=settings.data_dir, ttl_seconds=settings.session_ttl_seconds)
    app.state.settings = settings
    app.state.ollama_client = ollama_client
    app.state.embeddings = embeddings
    app.state.sessions = sessions
    stop_event = asyncio.Event()

    async def _cleanup_loop() -> None:
        while not stop_event.is_set():
            try:
                expired = await sessions.cleanup_expired()
                if expired:
                    logger.info("Cleaned up %s expired sessions", expired)
            except Exception:
                logger.exception("Session cleanup loop failed")
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=settings.cleanup_interval_seconds)
            except asyncio.TimeoutError:
                pass

    cleanup_task = asyncio.create_task(_cleanup_loop())
    try:
        yield
    finally:
        stop_event.set()
        cleanup_task.cancel()
        with contextlib.suppress(Exception):
            await cleanup_task

app = FastAPI(
    title="General RAG API",
    description="Production-ready RAG Backend with Hybrid Search (BM25 + Vector)",
    version="3.0",
    lifespan=lifespan,
)

def _get_allowed_origins(app: FastAPI) -> List[str]:
    s: Settings = app.state.settings
    return s.allowed_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def request_id_and_cors(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    request.state.request_id = request_id
    t0 = time.time()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Unhandled error request_id=%s path=%s", request_id, request.url.path)
        raise
    dt_ms = int((time.time() - t0) * 1000)
    response.headers["X-Request-ID"] = request_id
    try:
        allowed = _get_allowed_origins(app)
        origin = request.headers.get("origin")
        if allowed and origin in allowed:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Vary"] = "Origin"
    except Exception:
        pass
    logger.info(
        "request_id=%s method=%s path=%s status=%s latency_ms=%s",
        request_id,
        request.method,
        request.url.path,
        getattr(response, "status_code", "?"),
        dt_ms,
    )
    return response

# =====================================
# Models
# =====================================
class UploadResponse(BaseModel):
    message: str
    session_id: str
    uploaded_files: List[str]
    total_chunks: int

class TextQuestion(BaseModel):
    session_id: str = Field(..., examples=["a1b2c3d4-5678-90ef-ghij-klmnopqrstuv"])
    question: str = Field(..., min_length=1)
    language: Optional[str] = Field(
        default=None,
        description="Output language (codes: en/hi/mr/ar/gu or names)",
    )
    include_audio: Optional[bool] = Field(
        default=None,
        description="If true, include audio_base64 in response. Defaults to INCLUDE_AUDIO_DEFAULT.",
    )

class VoiceBase64(BaseModel):
    session_id: str
    audio_base64: str
    language: Optional[str] = None
    include_audio: Optional[bool] = None

# =====================================
# Endpoints
# =====================================
@app.get("/")
def home():
    return {"status": "General RAG API Running"}

@app.get("/healthz")
def healthz():
    return {"ok": True}

@app.get("/readyz")
def readyz(request: Request):
    ok = hasattr(request.app.state, "settings") and hasattr(request.app.state, "ollama_client")
    return {"ok": bool(ok)}

def _parse_uuid(session_id: str) -> str:
    try:
        return str(uuid.UUID(session_id))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid session_id format. Must be a UUID.")

async def _write_upload_to_disk_with_limit(
    *,
    upload: UploadFile,
    dest: Path,
    max_bytes: int,
) -> None:
    size = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as out:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                raise HTTPException(status_code=413, detail="Upload too large")
            out.write(chunk)

@app.post("/upload", response_model=UploadResponse)
async def upload_files(request: Request, files: List[UploadFile] = File(...)):
    settings: Settings = request.app.state.settings
    sessions: SessionStore = request.app.state.sessions
    embeddings: HuggingFaceEmbeddings = request.app.state.embeddings
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")
    if len(files) > settings.max_upload_files:
        raise HTTPException(status_code=400, detail=f"Maximum {settings.max_upload_files} files allowed per upload")
    try:
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail="Request too large")
    except ValueError:
        pass
    session_id = str(uuid.uuid4())
    session = await sessions.create_session(session_id=session_id, files=[safe_original_filename(f.filename) for f in files])
    temp_dir = Path(tempfile.mkdtemp())
    combined_text_parts: List[str] = []
    uploaded_files: List[str] = []
    try:
        for upload in files:
            original = safe_original_filename(upload.filename)
            ext = Path(original).suffix.lower()
            if ext not in {".pdf", ".xlsx", ".xls", ".docx", ".txt", ".csv"}:
                raise HTTPException(status_code=400, detail=f"Unsupported file format: {original}. Supported formats: PDF, Excel, DOCX, TXT, CSV.")
            staged_path = temp_dir / f"{uuid.uuid4().hex}{ext}"
            await _write_upload_to_disk_with_limit(upload=upload, dest=staged_path, max_bytes=settings.max_upload_bytes)
            uploaded_files.append(original)
            if ext == ".pdf":
                combined_text_parts.append(read_pdf(staged_path, original))
            elif ext in {".xlsx", ".xls"}:
                combined_text_parts.append(read_excel(staged_path, original))
            elif ext == ".docx":
                combined_text_parts.append(read_docx(staged_path, original))
            elif ext == ".txt":
                combined_text_parts.append(read_txt(staged_path, original))
            elif ext == ".csv":
                combined_text_parts.append(read_csv(staged_path, original))
        combined_text = "\n".join(combined_text_parts).strip()
        if not combined_text:
            raise HTTPException(status_code=400, detail="No extractable text found in uploaded documents")
        chunks = chunk_text(combined_text, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
        if not chunks:
            raise HTTPException(status_code=400, detail="Failed to chunk document text")
        db = FAISS.from_texts(chunks, embeddings)
        db.save_local(str(session.db_dir))
        (session.db_dir / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
        tokenized = [bm25_tokenize(c) for c in chunks]
        (session.db_dir / "tokenized_chunks.json").write_text(json.dumps(tokenized, ensure_ascii=False), encoding="utf-8")
        date_index = []
        (session.db_dir / "date_index.json").write_text(json.dumps(date_index, ensure_ascii=False), encoding="utf-8")
        return UploadResponse(
            message=f"Successfully processed {len(uploaded_files)} document(s)",
            session_id=session_id,
            uploaded_files=uploaded_files,
            total_chunks=len(chunks),
        )
    except Exception:
        await sessions.delete(session_id)
        raise
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

async def _answer_question(
    *,
    request: Request,
    session: SessionState,
    question: str,
    output_language: str,
    include_audio: bool,
) -> Dict[str, Any]:
    settings: Settings = request.app.state.settings
    embeddings: HuggingFaceEmbeddings = request.app.state.embeddings
    show_as_table = any(w in question.lower() for w in ("table", "tabular", "rows and columns", "table format"))
    reform_keywords = ("convert", "simple", "simplify", "summarize", "format", "reformat", "explain again", "translate")
    cache_key = f"{session.session_id}:{question.lower().strip()}"
    if cache_key in ANSWER_CACHE:
        cached_answer = ANSWER_CACHE[cache_key]
        return {
            "language": output_language,
            "question": question,
            "answer": cached_answer,
            "audio_base64": None,
            "show_as_table": False,
            "session_id": session.session_id,
            "referenced_files": session.files,
            "agent_used": "cache",
            "retrieval_method": "cache_hit",
        }
    agent_type = "general"
    if not (any(k in question.lower() for k in reform_keywords) and session.last_answer):
        agent_type = classify_question_type(question)

    if any(k in question.lower() for k in reform_keywords) and session.last_answer:
        answer = reformat_answer(
            request=request,
            model=settings.ollama_model,
            previous_answer=session.last_answer,
            user_request=question,
            language=output_language,
        )
        session.last_answer = answer
        ANSWER_CACHE[cache_key] = answer
        audio = text_to_speech_base64(answer, output_language) if include_audio else None
        return {
            "language": output_language,
            "question": question,
            "answer": answer,
            "audio_base64": audio,
            "show_as_table": show_as_table,
            "session_id": session.session_id,
            "referenced_files": session.files,
            "agent_used": "general",
            "retrieval_method": "reformat_only",
        }
    top_chunks = await hybrid_retrieval(
        session=session,
        embeddings=embeddings,
        question=question,
        k=settings.retrieval_k,
        k_vector=settings.retrieval_k_vector,
        k_bm25=settings.retrieval_k_bm25,
        rrf_k=settings.rrf_k,
    )
    context = "\n\n".join(top_chunks)
    answer = ask_llm(
        request=request,
        model=settings.ollama_model,
        context=context,
        question=question,
        language=output_language,
        agent_type=agent_type,
    )
    session.last_answer = answer
    ANSWER_CACHE[cache_key] = answer
    audio = text_to_speech_base64(answer, output_language) if include_audio else None
    return {
        "language": output_language,
        "question": question,
        "answer": answer,
        "audio_base64": audio,
        "show_as_table": show_as_table,
        "session_id": session.session_id,
        "referenced_files": session.files,
        "agent_used": agent_type,
        "retrieval_method": "hybrid_rag",
    }

@app.post("/ask")
async def ask_question(request: Request, data: TextQuestion):
    sessions: SessionStore = request.app.state.sessions
    settings: Settings = request.app.state.settings
    session_id = _parse_uuid(data.session_id)
    try:
        session = await sessions.get(session_id)
    except KeyError:
        raise HTTPException(status_code=400, detail=f"Invalid or expired session '{session_id}'. Upload documents again.")
    question = (data.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    output_language = normalize_language(data.language) if data.language else None
    if data.language and not output_language:
        raise HTTPException(
            status_code=400,
            detail="Unsupported language. Supported: english, hindi, marathi, arabic, gujarati (or codes: en, hi, mr, ar, gu)",
        )
    if not output_language:
        output_language = detect_language(question)
    include_audio = data.include_audio if data.include_audio is not None else settings.include_audio_default
    return await _answer_question(
        request=request,
        session=session,
        question=question,
        output_language=output_language,
        include_audio=include_audio,
    )

@app.post("/ask-voice-base64")
async def ask_voice_base64(request: Request, data: VoiceBase64):
    sessions: SessionStore = request.app.state.sessions
    settings: Settings = request.app.state.settings
    session_id = _parse_uuid(data.session_id)
    try:
        session = await sessions.get(session_id)
    except KeyError:
        raise HTTPException(status_code=400, detail=f"Invalid or expired session '{session_id}'. Upload documents again.")
    try:
        question = speech_base64_to_text(data.audio_base64).strip()
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Speech recognition failed: {str(e)}")
    output_language = normalize_language(data.language) if data.language else None
    if data.language and not output_language:
        raise HTTPException(
            status_code=400,
            detail="Unsupported language. Supported: english, hindi, marathi, arabic, gujarati (or codes: en, hi, mr, ar, gu)",
        )
    if not output_language:
        output_language = detect_language(question)
    include_audio = data.include_audio if data.include_audio is not None else settings.include_audio_default
    result = await _answer_question(
        request=request,
        session=session,
        question=question,
        output_language=output_language,
        include_audio=include_audio,
    )
    return {
        "language": result["language"],
        "recognized_text": question,
        "answer": result["answer"],
        "audio_base64": result["audio_base64"],
        "show_as_table": result["show_as_table"],
        "session_id": result["session_id"],
        "referenced_files": result.get("referenced_files", []),
        "agent_used": result.get("agent_used", "general"),
        "retrieval_method": result.get("retrieval_method", "hybrid_rag"),
    }

# =====================================
# Main
# =====================================
if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)