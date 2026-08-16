import sys
import uuid

from qdrant_client import QdrantClient, models

from app.rag.retriever import (
    load_documents,
    build_chunks,
    embed_document,
)

COLLECTION_NAME = "medical_knowledge"

qdrant = QdrantClient(
    host="qdrant",
    port=6333,
)


def make_point_id(document_id: str, chunk_id: str) -> str:
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"{document_id}:{chunk_id}",
        )
    )


def ensure_collection(vector_size: int):
    if qdrant.collection_exists(COLLECTION_NAME):
        return

    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE,
        ),
    )


def index_document(document: dict):
    chunks = build_chunks([document])

    if not chunks:
        return

    vectors = [
        embed_document(chunk["text"])
        for chunk in chunks
    ]

    ensure_collection(len(vectors[0]))

    # Удаляем предыдущую версию только этого документа.
    qdrant.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(
                            value=document["id"]
                        ),
                    )
                ]
            )
        ),
        wait=True,
    )

    points = []

    for chunk, vector in zip(chunks, vectors):
        points.append(
            models.PointStruct(
                id=make_point_id(
                    document["id"],
                    chunk["chunk_id"],
                ),
                vector=vector,
                payload={
                    "document_id": chunk["document_id"],
                    "chunk_id": chunk["chunk_id"],
                    "title": chunk["title"],
                    "text": chunk["text"],
                    "document_type": chunk["document_type"],
                    "user_id": chunk["user_id"],
                },
            )
        )

    qdrant.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True,
    )

    print(
        f"Indexed document '{document['id']}': "
        f"{len(points)} chunks"
    )


def index_document_by_id(document_id: str):
    documents = load_documents()

    document = next(
        (
            document
            for document in documents
            if document["id"] == document_id
        ),
        None,
    )

    if document is None:
        raise ValueError(
            f"Document '{document_id}' not found"
        )

    index_document(document)


if __name__ == "__main__":
    document_id = sys.argv[1]
    index_document_by_id(document_id)