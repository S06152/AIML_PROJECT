
import streamlit as st
import httpx

from config.settings import load_config
from ui.dashboard import render_dashboard
from ui.document_ingestion import render_document_ingestion
from ui.vector_database import render_vector_database
from vectorstore.chroma_store import ChromaVectorStore


config = load_config()

st.set_page_config(
    page_title=config.app_name,
    page_icon="📚",
    layout="wide",
)

st.title("📚 Enterprise RAG Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Document Ingestion",
        "Vector Database",
        "Connectivity",
        "Configuration",
    ],
)


if page == "Dashboard":
    render_dashboard()


elif page == "Document Ingestion":
    render_document_ingestion()


elif page == "Vector Database":
    render_vector_database()


elif page == "Connectivity":
    st.header("Service Connectivity")

    if st.button("Check ChromaDB"):
        try:
            store = ChromaVectorStore()
            store.health_check()
            st.success(
                f"ChromaDB connected. "
                f"Stored chunks: {store.count()}"
            )
        except Exception as exc:
            st.error(f"ChromaDB check failed: {exc}")

    if st.button("Check Groq"):
        if not config.groq_api_key:
            st.warning("Groq API key is not configured.")
        else:
            try:
                response = httpx.get(
                    "https://api.groq.com/openai/v1/models",
                    headers={
                        "Authorization":
                            f"Bearer {config.groq_api_key}"
                    },
                    timeout=15,
                )
                response.raise_for_status()
                st.success("Groq API is reachable.")
            except Exception as exc:
                st.error(f"Groq check failed: {exc}")


elif page == "Configuration":
    st.header("Application Configuration")

    st.write("Application:", config.app_name)
    st.write("Environment:", config.environment)
    st.write("LLM model:", config.groq_model)
    st.write("Embedding model:", config.embedding_model)
    st.write(
        "Chroma collection:",
        config.chroma_collection_name,
    )
    st.write(
        "Chroma persistence directory:",
        config.chroma_persist_directory,
    )

    st.caption("Secret values are not displayed.")
