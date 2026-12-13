
from langchain_core.documents import Document

from ingestion.text_splitter import TextSplittingService


def test_text_splitter_creates_chunks():
    service = TextSplittingService()

    document = Document(
        page_content="Enterprise RAG " * 200,
        metadata={"source_name": "test.txt"},
    )

    chunks = service.split(
        documents=[document],
        chunk_size=200,
        chunk_overlap=30,
    )

    assert len(chunks) > 1
    assert all(chunk.page_content for chunk in chunks)
    assert all(
        chunk.metadata["source_name"] == "test.txt"
        for chunk in chunks
    )


def test_text_splitter_rejects_invalid_overlap():
    service = TextSplittingService()

    document = Document(page_content="Test document")

    try:
        service.split(
            documents=[document],
            chunk_size=100,
            chunk_overlap=100,
        )
        assert False, "Expected ValueError"
    except ValueError:
        assert True
