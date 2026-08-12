
import os
from pathlib import Path
import uuid
import httpx
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models

QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
COLLECTION = os.getenv("COLLECTION_NAME", "churn_docs")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
qdrant = QdrantClient(url=QDRANT_URL)

def ensure_collection():
    if not qdrant.collection_exists(COLLECTION):
        qdrant.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE)
        )

def chunk_text(text, size=900, overlap=150):
    text = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks

def ingest_directory(directory="/app/data/docs"):
    ensure_collection()
    points = []
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)

    for file in path.iterdir():
        if file.suffix.lower() == ".pdf":
            reader = PdfReader(str(file))
            pages = [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]
        elif file.suffix.lower() in {".txt", ".md"}:
            pages = [(1, file.read_text(encoding="utf-8", errors="ignore"))]
        else:
            continue

        for page, text in pages:
            for chunk in chunk_text(text):
                vector = embedder.encode(chunk, normalize_embeddings=True).tolist()
                points.append(models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={"text": chunk, "source": file.name, "page": page}
                ))

    if points:
        qdrant.upsert(collection_name=COLLECTION, points=points)
    return len(points)

def retrieve(query, limit=5):
    ensure_collection()
    vector = embedder.encode(query, normalize_embeddings=True).tolist()
    result = qdrant.query_points(
        collection_name=COLLECTION,
        query=vector,
        limit=limit,
        with_payload=True
    )
    return [
        {
            "score": float(p.score),
            "text": p.payload.get("text", ""),
            "source": p.payload.get("source", ""),
            "page": p.payload.get("page", 1)
        }
        for p in result.points
    ]

async def generate_answer(query, contexts):
    context = "\n\n".join(
        f"[Source: {c['source']} p.{c['page']}]\n{c['text']}"
        for c in contexts
    )
    prompt = f"""You are a grounded assistant.
Answer ONLY from the supplied context.
If the answer is not supported by the context, say you do not have enough information.
Cite sources using [source, page].

Context:
{context}

Question:
{query}
"""
    async with httpx.AsyncClient(timeout=120) as client:
        response = await client.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "stream": False,
                "messages": [{"role": "user", "content": prompt}]
            }
        )
        response.raise_for_status()
        data = response.json()
        return data["message"]["content"]
