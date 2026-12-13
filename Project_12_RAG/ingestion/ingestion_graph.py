
import hashlib
from typing import TypedDict

from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END

from ingestion.document_loader import DocumentLoaderService
from ingestion.text_splitter import TextSplittingService
from vectorstore.chroma_store import ChromaVectorStore


class IngestionState(TypedDict, total=False):
    filename: str
    file_bytes: bytes
    chunk_size: int
    chunk_overlap: int

    document_hash: str
    documents: list[Document]
    chunks: list[Document]

    result: dict


class DocumentIngestionGraph:

    def __init__(self):
        self.loader = DocumentLoaderService()
        self.splitter = TextSplittingService()
        self.vector_store = ChromaVectorStore()

        workflow = StateGraph(IngestionState)

        workflow.add_node(
            "load_document",
            self.load_document,
        )

        workflow.add_node(
            "split_document",
            self.split_document,
        )

        workflow.add_node(
            "store_document",
            self.store_document,
        )

        workflow.add_edge(START, "load_document")
        workflow.add_edge("load_document", "split_document")
        workflow.add_edge("split_document", "store_document")
        workflow.add_edge("store_document", END)

        self.graph = workflow.compile()

    def load_document(
        self,
        state: IngestionState,
    ) -> dict:
        filename = state["filename"]
        file_bytes = state["file_bytes"]

        if len(file_bytes) > 20 * 1024 * 1024:
            raise ValueError(
                "File exceeds the 20 MB application limit."
            )

        documents = self.loader.load(
            filename,
            file_bytes,
        )

        document_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        return {
            "documents": documents,
            "document_hash": document_hash,
        }

    def split_document(
        self,
        state: IngestionState,
    ) -> dict:
        chunks = self.splitter.split(
            documents=state["documents"],
            chunk_size=state.get("chunk_size", 1000),
            chunk_overlap=state.get("chunk_overlap", 150),
        )

        if not chunks:
            raise ValueError(
                "No document chunks were generated."
            )

        return {"chunks": chunks}

    def store_document(
        self,
        state: IngestionState,
    ) -> dict:
        filename = state["filename"]
        document_hash = state["document_hash"]
        chunks = state["chunks"]

        ids = []

        for index, chunk in enumerate(chunks):
            chunk_id = hashlib.sha256(
                (
                    f"{filename}:"
                    f"{document_hash}:"
                    f"{index}"
                ).encode("utf-8")
            ).hexdigest()

            chunk.metadata.update({
                "source_name": filename,
                "document_hash": document_hash,
                "chunk_index": index,
                "total_chunks": len(chunks),
            })

            ids.append(chunk_id)

        # Replace the existing version of this filename.
        self.vector_store.delete_by_source(filename)

        self.vector_store.add_documents(
            documents=chunks,
            ids=ids,
        )

        return {
            "result": {
                "filename": filename,
                "document_hash": document_hash,
                "extracted_sections": len(state["documents"]),
                "chunks_created": len(chunks),
                "status": "SUCCESS",
            }
        }

    def invoke(
        self,
        filename: str,
        file_bytes: bytes,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
    ) -> dict:
        final_state = self.graph.invoke({
            "filename": filename,
            "file_bytes": file_bytes,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        })

        return final_state["result"]
