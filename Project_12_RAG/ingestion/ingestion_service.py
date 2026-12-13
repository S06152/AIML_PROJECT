
from pathlib import Path

from ingestion.ingestion_graph import DocumentIngestionGraph


class DocumentIngestionService:

    def __init__(self):
        self.ingestion_graph = DocumentIngestionGraph()

    def ingest(
        self,
        filename: str,
        file_bytes: bytes,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
    ) -> dict:

        safe_filename = Path(filename).name

        if not safe_filename:
            raise ValueError("A valid filename is required.")

        return self.ingestion_graph.invoke(
            filename=safe_filename,
            file_bytes=file_bytes,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
