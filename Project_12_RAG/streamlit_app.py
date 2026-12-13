
import streamlit as st

from rag_platform.config import load_config
from rag_platform.health_checks import CloudHealthChecker
from rag_platform.self_test import run_self_tests


st.set_page_config(
    page_title="Enterprise RAG Platform",
    page_icon="📚",
    layout="wide",
)

config = load_config()

st.title("Enterprise RAG Platform")
st.caption(
    "Cloud-hosted foundation | Python 3.12 | Streamlit"
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Dashboard",
        "Cloud Connectivity",
        "Application Self-Tests",
        "Configuration",
    ],
)

if page == "Dashboard":
    st.header("Project Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("Environment", config.environment)
    col2.metric("LLM", config.groq_model)
    col3.metric("Embedding dimensions", "384")

    st.subheader("Project architecture")

    st.markdown(
        """
        - **Frontend and runtime:** Streamlit Community Cloud
        - **LLM:** Groq API
        - **Embedding model:** Hugging Face
        - **Vector retrieval:** Qdrant Cloud
        - **Keyword retrieval:** OpenSearch
        - **Metadata:** PostgreSQL (planned integration)
        - **Cache:** Redis (planned integration)
        - **Ingestion queue:** Hosted Kafka (planned integration)
        - **Object storage:** MinIO-compatible hosted storage
        """
    )

    st.info(
        "Phase 1 establishes the cloud deployment and "
        "configuration foundation. RAG functionality is "
        "implemented in subsequent phases."
    )

elif page == "Cloud Connectivity":
    st.header("Cloud Service Connectivity")

    st.write(
        "Run HTTPS connectivity checks from the deployed "
        "Streamlit Cloud application."
    )

    if st.button("Run connectivity checks", type="primary"):
        checker = CloudHealthChecker()

        with st.spinner("Checking configured services..."):
            results = checker.run_all(config)

        st.session_state["connectivity_results"] = [
            {
                "Service": result.service,
                "Status": result.status,
                "Message": result.message,
            }
            for result in results
        ]

    if "connectivity_results" in st.session_state:
        st.dataframe(
            st.session_state["connectivity_results"],
            use_container_width=True,
            hide_index=True,
        )

elif page == "Application Self-Tests":
    st.header("Application Self-Tests")

    if st.button("Run self-tests", type="primary"):
        results = run_self_tests()
        st.session_state["self_test_results"] = results

    if "self_test_results" in st.session_state:
        results = st.session_state["self_test_results"]

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True,
        )

        passed = sum(
            item["result"] == "PASS" for item in results
        )
        failed = len(results) - passed

        col1, col2 = st.columns(2)
        col1.metric("Passed", passed)
        col2.metric("Failed", failed)

elif page == "Configuration":
    st.header("Configuration Overview")

    st.write("Application name:", config.app_name)
    st.write("Environment:", config.environment)
    st.write("Groq model:", config.groq_model)
    st.write("Embedding model:", config.embedding_model)

    st.write(
        "Groq API key configured:",
        bool(config.groq_api_key),
    )
    st.write(
        "Hugging Face token configured:",
        bool(config.huggingface_token),
    )
    st.write(
        "Qdrant URL configured:",
        bool(config.qdrant_url),
    )
    st.write(
        "OpenSearch URL configured:",
        bool(config.opensearch_url),
    )

    st.warning(
        "Secret values are intentionally hidden."
    )

st.divider()

st.caption(
    "Enterprise RAG Platform | Phase 1 | "
    "Execution environment: Streamlit Community Cloud"
)
