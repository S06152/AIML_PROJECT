
# Enterprise RAG Platform

Cloud-hosted enterprise Retrieval-Augmented Generation platform.

## Runtime

Streamlit Community Cloud

## Technology stack

- Python 3.12
- Streamlit
- Groq: openai/gpt-oss-20b
- Hugging Face: sentence-transformers/all-MiniLM-L6-v2
- Qdrant Cloud
- OpenSearch
- PostgreSQL
- Redis
- Kafka
- MinIO-compatible object storage
- LangChain and LangGraph

## Phase 1

- Cloud application foundation
- Centralized configuration
- Secure Streamlit Secrets
- Cloud connectivity checks
- Application self-tests

## Deployment

1. Push this repository to GitHub.
2. Open Streamlit Community Cloud.
3. Select Create app.
4. Choose this GitHub repository.
5. Set the main file path to streamlit_app.py.
6. Deploy the application.
7. Configure secrets in the app settings.

No local Docker or local Python execution is required.
