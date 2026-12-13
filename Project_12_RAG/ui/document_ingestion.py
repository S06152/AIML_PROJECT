
import streamlit as st

from ingestion.ingestion_service import DocumentIngestionService


@st.cache_resource
def get_ingestion_service():
    return DocumentIngestionService()


def render_document_ingestion():
    st.header("Document Ingestion")

    st.write(
        "Upload PDF, DOCX, TXT, CSV, XLSX, or PPTX documents. "
        "LangGraph will orchestrate extraction, chunking, "
        "and ChromaDB storage."
    )

    uploaded_files = st.file_uploader(
        "Choose documents",
        type=["pdf", "docx", "txt", "csv", "xlsx", "pptx"],
        accept_multiple_files=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        chunk_size = st.number_input(
            "Chunk size (characters)",
            min_value=200,
            max_value=3000,
            value=1000,
            step=100,
        )

    with col2:
        chunk_overlap = st.number_input(
            "Chunk overlap (characters)",
            min_value=0,
            max_value=1000,
            value=150,
            step=50,
        )

    if chunk_overlap >= chunk_size:
        st.error("Chunk overlap must be smaller than chunk size.")
        return

    if uploaded_files:
        st.write("Selected documents")

        for uploaded_file in uploaded_files:
            st.write(
                f"📄 {uploaded_file.name} "
                f"({uploaded_file.size / 1024:.1f} KB)"
            )

    if st.button(
        "Start ingestion",
        type="primary",
        disabled=not uploaded_files,
    ):
        service = get_ingestion_service()

        successful = 0
        failed = 0

        for uploaded_file in uploaded_files:
            try:
                file_bytes = uploaded_file.getvalue()

                with st.spinner(
                    f"Processing {uploaded_file.name}..."
                ):
                    result = service.ingest(
                        filename=uploaded_file.name,
                        file_bytes=file_bytes,
                        chunk_size=int(chunk_size),
                        chunk_overlap=int(chunk_overlap),
                    )

                successful += 1

                st.success(
                    f"{result['filename']} ingested successfully. "
                    f"Extracted sections: "
                    f"{result['extracted_sections']}; "
                    f"chunks: {result['chunks_created']}."
                )

            except Exception as exc:
                failed += 1
                st.error(
                    f"Failed: {uploaded_file.name}. Error: {exc}"
                )

        st.divider()
        st.subheader("Ingestion summary")

        col1, col2 = st.columns(2)
        col1.metric("Successful files", successful)
        col2.metric("Failed files", failed)

        st.info(
            "Uploading a document with an existing filename "
            "replaces the previously indexed version."
        )
