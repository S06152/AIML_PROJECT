
from functools import lru_cache
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import chroma

from config.settings import load_config


@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    config = load_config()

    return HuggingFaceEmbeddings(
        model_name=config.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "normalize_embeddings": True
        },
    )


class ChromaVectorStore:

    def __init__(self):
        config = load_config()

        self.vector_store = chroma(
            collection_name=config.chroma_collection_name,
            persist_directory=config.chroma_persist_directory,
            embedding_function=get_embedding_model(),
            collection_metadata={
                "hnsw:space": "cosine"
            },
        )

    def add_documents(
        self,
        documents: list[Document],
        ids: list[str],
    ) -> None:
        if not documents:
            raise ValueError("No documents supplied.")

        if len(documents) != len(ids):
            raise ValueError(
                "Document count and ID count must match."
            )

        self.vector_store.add_documents(
            documents=documents,
            ids=ids,
        )

    def delete_by_source(self, source_name: str) -> None:
        self.vector_store.delete(
            where={"source_name": source_name}
        )
        
    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[tuple[Document, float]]:
        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be positive.")

        return self.vector_store.similarity_search_with_score(
            query,
            k=top_k,
        )

    def count(self) -> int:
        return self.vector_store._collection.count()

    def health_check(self) -> bool:
        self.vector_store._collection.count()
        return True
