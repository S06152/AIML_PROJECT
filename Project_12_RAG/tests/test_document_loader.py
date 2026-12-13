
from ingestion.document_loader import DocumentLoaderService


def test_txt_document_loading():
    service = DocumentLoaderService()

    documents = service.load(
        filename="sample.txt",
        file_bytes=b"Enterprise RAG document ingestion test.",
    )

    assert len(documents) == 1
    assert "Enterprise RAG" in documents[0].page_content
    assert documents[0].metadata["source_name"] == "sample.txt"


def test_unsupported_file_type():
    service = DocumentLoaderService()

    try:
        service.load(
            filename="sample.exe",
            file_bytes=b"invalid",
        )
        assert False, "Expected ValueError"
    except ValueError:
        assert True
