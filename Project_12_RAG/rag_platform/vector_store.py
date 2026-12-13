
from pathlib import Path
from typing import Any

import chromadb


class ChromaVectorStore:
    """
    Chroma vector database adapter.

    Chroma's default embedding function uses
    all-MiniLM-L6-v2 embeddings.
    """

    def __init__(
        self,
        persist_directory: str,
        collection_name: str,
    ) -> None:
        Path(persist_directory).mkdir(
            parents=True,
            exist_ok=True
        )

        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        if not ids or not documents:
            raise ValueError("IDs and documents cannot be empty.")

        if len(ids) != len(documents):
            raise ValueError(
                "The number of IDs must match the number of documents."
            )

        if len(set(ids)) != len(ids):
            raise ValueError("Document IDs must be unique in a batch.")

        if any(not doc.strip() for doc in documents):
            raise ValueError("Documents cannot contain empty text.")

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )

    
    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        document_count = self.count()

        if document_count == 0:
            return []

        result = self.collection.query(
            query_texts=[query],
            n_results=min(top_k, document_count),
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        matches = []

        ids = result.get("ids", [[]])[0]
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        for index, document_id in enumerate(ids):
            matches.append({
                "id": document_id,
                "document": documents[index],
                "metadata": metadatas[index],
                "distance": distances[index],
            })

        return matches


    def delete_document(self, document_id: str) -> None:
        self.collection.delete(ids=[document_id])

    def count(self) -> int:
        return self.collection.count()

    def health_check(self) -> bool:
        self.collection.count()
        return True
