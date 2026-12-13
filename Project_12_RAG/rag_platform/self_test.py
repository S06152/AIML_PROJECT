
import chromadb


def run_self_tests() -> list[dict[str, str]]:
    results = []

    # Test 1: Chroma client initialization
    try:
        client = chromadb.EphemeralClient()

        collection = client.create_collection(
            name="self_test_collection",
            metadata={"hnsw:space": "cosine"},
        )

        results.append({
            "test": "Chroma initialization",
            "status": "PASSED",
            "message": "Chroma client and collection created.",
        })

    except Exception as exc:
        results.append({
            "test": "Chroma initialization",
            "status": "FAILED",
            "message": str(exc),
        })
        return results

    # Test 2: Insert and retrieve a document
    try:
        collection.add(
            ids=["test-document-1"],
            documents=[
                "Enterprise RAG uses retrieval and generation."
            ],
            metadatas=[{"source": "self-test"}],
        )

        result = collection.query(
            query_texts=["What is retrieval augmented generation?"],
            n_results=1,
        )

        if not result["ids"][0]:
            raise RuntimeError("No matching document returned.")

        results.append({
            "test": "Chroma insert and search",
            "status": "PASSED",
            "message": "Document inserted and retrieved.",
        })

    except Exception as exc:
        results.append({
            "test": "Chroma insert and search",
            "status": "FAILED",
            "message": str(exc),
        })

    # Test 3: Delete
    try:
        collection.delete(ids=["test-document-1"])

        if collection.count() != 0:
            raise RuntimeError("Document was not deleted.")

        results.append({
            "test": "Chroma deletion",
            "status": "PASSED",
            "message": "Test document deleted.",
        })

    except Exception as exc:
        results.append({
            "test": "Chroma deletion",
            "status": "FAILED",
            "message": str(exc),
        })

    return results
