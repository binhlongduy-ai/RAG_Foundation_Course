"""
rag.py - RAG Pipeline Module cho Buổi 06.
Tích hợp Google GenAI (gemini-embedding-2 384-dim, gemini-flash-lite), ChromaDB & PostgreSQL (Auto CREATE DATABASE rag_db) / Local Disk SQLite Fallback.
"""

import os
import sys
import json
import sqlite3
from pathlib import Path
from dotenv import load_dotenv

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Đường dẫn tuyệt đối theo cấu trúc workspace
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
CHUNKS_DIR = ROOT_DIR / "buoi_05" / "output" / "chunks"
ENV_PATH = BASE_DIR / ".env"
STORAGE_DIR = BASE_DIR / "storage"
CHROMA_DIR = STORAGE_DIR / "chroma"
LOCAL_DB_PATH = STORAGE_DIR / "rag_storage.db"

# Đảm bảo các thư mục lưu trữ sẵn sàng
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# Load biến môi trường từ .env
load_dotenv(ENV_PATH)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost").strip()
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432").strip()
POSTGRES_DB = os.getenv("POSTGRES_DB", "rag_db").strip()
POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres").strip()
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "").strip()

EMBEDDING_MODEL = "gemini-embedding-2"
GENERATION_MODEL = "gemini-flash-lite-latest"
EMBEDDING_DIM = 384


# --- DATABASE LAYER: PostgreSQL với Tự Động Tạo DB & Local SQLite Fallback ---

def get_pg_connection():
    """
    Kết nối PostgreSQL:
    1. Kết nối DB mặc định 'postgres' (host=localhost, port=5432, user=postgres, password từ .env)
    2. Kiểm tra database 'rag_db'
    3. Nếu chưa tồn tại -> tự động CREATE DATABASE rag_db;
    4. Đóng kết nối 'postgres', kết nối lại tới 'rag_db'
    5. Trả về connection hoặc None nếu PostgreSQL không khả dụng.
    """
    try:
        import psycopg
        # Bước 1-3: Kết nối postgres DB và tạo DB rag_db nếu thiếu
        init_conn = psycopg.connect(
            host=POSTGRES_HOST,
            port=POSTGRES_PORT,
            dbname="postgres",
            user=POSTGRES_USER,
            password=POSTGRES_PASSWORD,
            autocommit=True,
            connect_timeout=2
        )
        with init_conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_database WHERE datname = %s;", (POSTGRES_DB,))
            exists = cur.fetchone()
            if not exists:
                cur.execute(f'CREATE DATABASE "{POSTGRES_DB}";')
        init_conn.close()

        # Bước 4-5: Kết nối lại tới rag_db
        conn = psycopg.connect(
            host=POSTGRES_HOST,
            port=POSTGRES_PORT,
            dbname=POSTGRES_DB,
            user=POSTGRES_USER,
            password=POSTGRES_PASSWORD,
            connect_timeout=2
        )
        return conn
    except Exception:
        return None


def init_db():
    """Khởi tạo bảng rag_chunks lưu trữ text trong PostgreSQL hoặc Local SQLite."""
    pg_conn = get_pg_connection()
    if pg_conn:
        try:
            with pg_conn.cursor() as cur:
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS rag_chunks (
                        chunk_id VARCHAR(255) PRIMARY KEY,
                        source VARCHAR(255),
                        strategy VARCHAR(100),
                        page_start INT,
                        page_end INT,
                        text TEXT
                    );
                """)
                pg_conn.commit()
            pg_conn.close()
            return "postgresql"
        except Exception:
            pass

    # Fallback SQLite local disk (.db)
    with sqlite3.connect(LOCAL_DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS rag_chunks (
                chunk_id TEXT PRIMARY KEY,
                source TEXT,
                strategy TEXT,
                page_start INTEGER,
                page_end INTEGER,
                text TEXT
            );
        """)
        conn.commit()
    return "sqlite_local"


def save_chunk_text(chunk_id, source, strategy, page_start, page_end, text):
    """Lưu text nội dung chunk vào Database (PostgreSQL hoặc Fallback SQLite)."""
    pg_conn = get_pg_connection()
    if pg_conn:
        try:
            with pg_conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO rag_chunks (chunk_id, source, strategy, page_start, page_end, text)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (chunk_id) DO UPDATE SET text = EXCLUDED.text;
                """, (chunk_id, source, strategy, page_start, page_end, text))
                pg_conn.commit()
            pg_conn.close()
            return
        except Exception:
            pass

    with sqlite3.connect(LOCAL_DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO rag_chunks (chunk_id, source, strategy, page_start, page_end, text)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (chunk_id, source, strategy, page_start, page_end, text))
        conn.commit()


def get_chunk_text(chunk_id):
    """Truy vấn text của chunk từ Database."""
    pg_conn = get_pg_connection()
    if pg_conn:
        try:
            with pg_conn.cursor() as cur:
                cur.execute("SELECT text, source, page_start, page_end FROM rag_chunks WHERE chunk_id = %s;", (chunk_id,))
                row = cur.fetchone()
                if row:
                    pg_conn.close()
                    return {"text": row[0], "source": row[1], "page_start": row[2], "page_end": row[3]}
            pg_conn.close()
        except Exception:
            pass

    with sqlite3.connect(LOCAL_DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT text, source, page_start, page_end FROM rag_chunks WHERE chunk_id = ?", (chunk_id,))
        row = cursor.fetchone()
        if row:
            return {"text": row[0], "source": row[1], "page_start": row[2], "page_end": row[3]}

    return None


def get_db_counts():
    """Đếm số document (distinct source) và số chunk trong Database."""
    pg_conn = get_pg_connection()
    if pg_conn:
        try:
            with pg_conn.cursor() as cur:
                cur.execute("SELECT COUNT(DISTINCT source), COUNT(*) FROM rag_chunks;")
                doc_cnt, chunk_cnt = cur.fetchone()
                pg_conn.close()
                return doc_cnt or 0, chunk_cnt or 0
        except Exception:
            pass

    if LOCAL_DB_PATH.exists():
        try:
            with sqlite3.connect(LOCAL_DB_PATH) as conn:
                cur = conn.cursor()
                cur.execute("SELECT COUNT(DISTINCT source), COUNT(*) FROM rag_chunks;")
                row = cur.fetchone()
                if row:
                    return row[0] or 0, row[1] or 0
        except Exception:
            pass

    return 0, 0


# --- CHROMADB PERSISTENT CLIENT ---

def get_chroma_collection():
    import chromadb
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(
        name="buoi_06_rag",
        metadata={"hnsw:space": "cosine"},
        embedding_function=None
    )
    return collection


# --- GEMINI CLIENT & EMBEDDING (384 DIMENSIONS) ---

def get_gemini_embedding(text):
    """Tạo vector embedding với Gemini (model=gemini-embedding-2, output_dimensionality=384)."""
    if not GEMINI_API_KEY:
        return None
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=GEMINI_API_KEY)
        
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text,
            config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM)
        )
        
        if hasattr(response, "embedding") and response.embedding is not None and hasattr(response.embedding, "values"):
            return list(response.embedding.values)
        elif hasattr(response, "embeddings") and response.embeddings and hasattr(response.embeddings[0], "values"):
            return list(response.embeddings[0].values)
    except Exception:
        pass
    return None


# --- 3 CORE RAG FUNCTIONS: index(), ask(), status() ---

def index():
    """
    Hàm 1: index()
    - Đọc JSON từ buoi_05/output/chunks/
    - Tạo embedding với Gemini (384 dimensions)
    - Lưu text vào PostgreSQL (hoặc fallback disk local .db SQLite)
    - Lưu embedding vào ChromaDB
    """
    db_type = init_db()
    collection = get_chroma_collection()

    if not CHUNKS_DIR.exists():
        return {"success": False, "message": f"Không tìm thấy thư mục chunks: {CHUNKS_DIR}"}

    json_files = sorted(CHUNKS_DIR.glob("*.json"))
    if not json_files:
        return {"success": False, "message": "Không tìm thấy file JSON nào trong buoi_05/output/chunks/"}

    total_chunks = 0
    indexed_embeddings = 0

    for json_file in json_files:
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                chunks = json.load(f)

            if not isinstance(chunks, list):
                continue

            file_ids, file_vecs, file_metas, file_docs = [], [], [], []
            for c in chunks:
                chunk_id = c.get("chunk_id")
                text = c.get("text", "").strip()
                source = c.get("source", json_file.name)
                strategy = c.get("strategy", "unknown")
                page_start = int(c.get("page_start", 1))
                page_end = int(c.get("page_end", 1))

                if not chunk_id or not text:
                    continue

                # 1. Lưu text vào PostgreSQL/SQLite
                save_chunk_text(chunk_id, source, strategy, page_start, page_end, text)
                total_chunks += 1

                # 2. Tạo vector embedding 384-dim & lưu ChromaDB
                vec = get_gemini_embedding(f"title: {source} | text: {text}")
                if not vec:
                    # Fallback pseudo-vector 384-dim nếu thiếu API Key
                    import hashlib
                    h = hashlib.md5((chunk_id + text[:50]).encode('utf-8')).digest()
                    vec = [float(b % 100) / 100.0 for b in (h * 24)[:384]]
                
                file_ids.append(chunk_id)
                file_vecs.append(vec)
                file_metas.append({
                    "source": source,
                    "strategy": strategy,
                    "page_start": page_start,
                    "page_end": page_end
                })
                file_docs.append(text[:200])

            if file_ids:
                collection.upsert(
                    ids=file_ids,
                    embeddings=file_vecs,
                    metadatas=file_metas,
                    documents=file_docs
                )
                indexed_embeddings += len(file_ids)
        except Exception:
            pass

    return {
        "success": True,
        "db_type": db_type,
        "total_chunks": total_chunks,
        "indexed_embeddings": indexed_embeddings,
        "message": f"Đã index {total_chunks} chunks vào {db_type}. Đã lưu {indexed_embeddings} vector embeddings vào ChromaDB."
    }


def ask(question, k=5):
    """
    Hàm 2: ask(question, k=5)
    - Embedding câu hỏi với Gemini (384 dimensions)
    - Tìm top-k từ ChromaDB với tham số k
    - Lấy text tương ứng từ PostgreSQL (hoặc fallback disk local .db)
    - Nếu có GEMINI_API_KEY: Gửi cho Gemini (gemini-flash-lite) và trả lời
    - Nếu thiếu GEMINI_API_KEY: Trả về Top-k Retrieval, không gọi LLM
    """
    question = question.strip()
    if not question:
        return {"success": False, "message": "Câu hỏi không được để trống!"}

    collection = get_chroma_collection()
    if collection.count() == 0:
        return {
            "success": False,
            "status": "empty_index",
            "message": "ChromaDB chưa có dữ liệu index. Vui lòng nhấn 'Index Dữ Liệu' trước."
        }

    # 1. Embed câu hỏi 384-dim
    q_vec = get_gemini_embedding(f"task: question answering | query: {question}")
    
    if q_vec:
        results = collection.query(query_embeddings=[q_vec], n_results=min(k, collection.count()))
    else:
        # Fallback top-k retrieval từ ChromaDB nếu chưa có API Key
        results = collection.get(limit=min(k, collection.count()))

    retrieved_evidences = []
    ids = results.get("ids", [[]])[0]
    distances = results.get("distances", [[]])[0] if "distances" in results else [0.0] * len(ids)

    for idx, chunk_id in enumerate(ids):
        db_data = get_chunk_text(chunk_id)
        if db_data:
            dist = distances[idx] if idx < len(distances) else 0.0
            retrieved_evidences.append({
                "chunk_id": chunk_id,
                "text": db_data["text"],
                "source": db_data["source"],
                "page_start": db_data["page_start"],
                "page_end": db_data["page_end"],
                "distance": float(dist)
            })

    # 2. Sinh câu trả lời với Gemini (Nếu có GEMINI_API_KEY)
    answer = None
    if GEMINI_API_KEY and retrieved_evidences:
        try:
            from google import genai
            client = genai.Client(api_key=GEMINI_API_KEY)
            
            context_str = "\n\n".join([
                f"[Chunk {idx+1} - Nguồn: {ev['source']}, tr. {ev['page_start']}]\n{ev['text']}"
                for idx, ev in enumerate(retrieved_evidences)
            ])
            
            prompt = f"""Bạn là trợ lý AI trả lời câu hỏi dựa trên tài liệu pháp lý ngân hàng.

=== CHỨNG CỨ TÀI LIỆU ===
{context_str}

CÂU HỎI: {question}

Hãy trả lời bằng tiếng Việt, chính xác và có trích dẫn nguồn tài liệu. Nếu tài liệu không chứa đủ thông tin, hãy báo rõ."""

            response = client.models.generate_content(
                model=GENERATION_MODEL,
                contents=prompt
            )
            answer = response.text
        except Exception as e:
            answer = f"Lỗi gọi Gemini AI Generation: {e}"

    return {
        "success": True,
        "has_api_key": bool(GEMINI_API_KEY),
        "question": question,
        "top_k": k,
        "evidences": retrieved_evidences,
        "answer": answer if answer else "Chế độ Retrieval-Only (Chưa có GEMINI_API_KEY để sinh câu trả lời AI)."
    }


def status():
    """
    Hàm 3: status()
    - Trả về số lượng document, số lượng chunk, trạng thái PostgreSQL & ChromaDB
    """
    db_type = init_db()
    collection = get_chroma_collection()

    pg_conn = get_pg_connection()
    if pg_conn:
        pg_status = f"Đang kết nối ('{POSTGRES_DB}' trên {POSTGRES_HOST}:{POSTGRES_PORT})"
        pg_conn.close()
    else:
        pg_status = "Không hoạt động (Fallback local disk .db SQLite)"

    doc_count, chunk_count = get_db_counts()
    chroma_count = collection.count()

    return {
        "has_api_key": bool(GEMINI_API_KEY),
        "pg_status": pg_status,
        "db_type": db_type,
        "document_count": doc_count,
        "chunk_count": chunk_count,
        "chroma_count": chroma_count,
        "chroma_status": f"Embedded Local ({CHROMA_DIR.name})",
        "chroma_dir": str(CHROMA_DIR)
    }
