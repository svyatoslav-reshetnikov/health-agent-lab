import json
import math
from pathlib import Path
from google import genai
from qdrant_client import QdrantClient, models

client = genai.Client()

qdrant = QdrantClient(
    host="qdrant",
    port=6333,
)

KNOWLEDGE_PATH = Path("/app/data/knowledge.json")
COLLECTION_NAME = "medical_knowledge"


def load_documents():
    with KNOWLEDGE_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def embed_document(text: str) -> list[float]:
    result = client.models.embed_content(
        model="gemini-embedding-2",
        contents=f"Represent this document for retrieval: {text}",
    )
    return result.embeddings[0].values


def embed_query(text: str) -> list[float]:
    result = client.models.embed_content(
        model="gemini-embedding-2",
        contents=f"Represent this query for retrieving relevant documents: {text}",
    )
    return result.embeddings[0].values


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot_product = sum(x * y for x, y in zip(a, b))

    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    return dot_product / (norm_a * norm_b)


def search(
    query: str,
    threshold: float = 0.75,
    top_k: int = 3,
    document_type: str | None = None,
    user_id: str | None = None,
):
    query_embedding = embed_query(query)

    conditions = []

    if document_type:
        conditions.append(
            models.FieldCondition(
                key="document_type",
                match=models.MatchValue(
                    value=document_type
                ),
            )
        )

    if user_id:
        conditions.append(
            models.FieldCondition(
                key="user_id",
                match=models.MatchValue(
                    value=user_id
                ),
            )
        )

    query_filter = (
        models.Filter(must=conditions)
        if conditions
        else None
    )

    response = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        query_filter=query_filter,
        limit=top_k,
        score_threshold=threshold,
        with_payload=True,
    )

    return [
        {
            "document_id": point.payload["document_id"],
            "chunk_id": point.payload["chunk_id"],
            "title": point.payload["title"],
            "text": point.payload["text"],
            "score": point.score,
        }
        for point in response.points
    ]

def chunk_text(
    text: str,
    chunk_size: int = 50,
    overlap: int = 10,
) -> list[str]:
    words = text.split()

    if len(words) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))

        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end == len(words):
            break

        start = end - overlap

    return chunks

def build_chunks(documents: list[dict]) -> list[dict]:
    chunks = []

    for document in documents:
        document_chunks = chunk_text(document["text"])

        for index, text in enumerate(document_chunks):
            chunks.append({
                "document_id": document["id"],
                "title": document["title"],
                "chunk_id": f"{document['id']}_{index}",
                "text": text,
                "document_type": document.get(
                    "document_type",
                    "clinical_guideline",
                ),
                "user_id": document.get("user_id"),
            })

    return chunks