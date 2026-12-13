
import streamlit as st

from vectorstore.chroma_store import ChromaVectorStore


@st.cache_resource
def get_vector_store():
    return ChromaVectorStore()


def render_vector_database():
    st.header("ChromaDB Vector Database")

    try:
        store = get_vector_store()

        st.metric(
            "Stored document chunks",
            store.count(),
        )

        st.divider()
        st.subheader("Semantic search")

        query = st.text_input(
            "Enter your search query"
        )

        top_k = st.slider(
            "Number of results",
            min_value=1,
            max_value=10,
            value=5,
        )

        if st.button("Search"):
            if not query.strip():
                st.warning("Please enter a search query.")
            else:
                results = store.search(
                    query=query,
                    top_k=top_k,
                )

                if not results:
                    st.info("No matching documents found.")

                for document, score in results:
                    metadata = document.metadata or {}

                    with st.expander(
                        f"{metadata.get('source_name', 'Unknown')} "
                        f"| Chunk {metadata.get('chunk_index', '-')}"
                    ):
                        st.write(document.page_content)
                        st.write("Metadata:", metadata)
                        st.write(
                            "Cosine distance:",
                            round(float(score), 4),
                        )

        st.divider()
        st.subheader("Delete source document")

        source_name = st.text_input(
            "Enter exact uploaded filename"
        )

        if st.button("Delete document"):
            if not source_name.strip():
                st.warning("Enter a filename.")
            else:
                store.delete_by_source(source_name.strip())
                st.success(
                    f"Deleted indexed chunks for {source_name}."
                )
                st.rerun()

    except Exception as exc:
        st.error(f"ChromaDB operation failed: {exc}")
