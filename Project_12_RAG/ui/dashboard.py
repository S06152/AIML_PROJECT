
import streamlit as st

from vectorstore.chroma_store import ChromaVectorStore


@st.cache_resource
def get_vector_store():
    return ChromaVectorStore()


def render_dashboard():
    st.header("Enterprise RAG Platform")

    try:
        store = get_vector_store()
        chunk_count = store.count()
    except Exception as exc:
        chunk_count = 0
        st.error(f"ChromaDB is unavailable: {exc}")

    col1, col2, col3 = st.columns(3)

    col1.metric("Vector Database", "ChromaDB")
    col2.metric("Indexed Chunks", chunk_count)
    col3.metric("Workflow Engine", "LangGraph")

    st.divider()

    st.subheader("Current capabilities")

    st.markdown(
        """
        - Document upload
        - PDF, Word, TXT, CSV, Excel and PowerPoint extraction
        - LangChain document processing
        - Recursive character text splitting
        - LangGraph ingestion workflow
        - Hugging Face embeddings
        - ChromaDB vector storage
        - Semantic similarity search
        """
    )

    st.warning(
        "Streamlit Community Cloud storage is not guaranteed "
        "to persist through restarts or redeployments. "
        "This is a prototype environment."
    )
