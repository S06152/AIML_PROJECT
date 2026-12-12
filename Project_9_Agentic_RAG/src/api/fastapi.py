import base64
import io
import json
import os
import threading
from dotenv import load_dotenv
load_dotenv()
import uuid
from typing import Dict, List, Optional
from fastapi import FastAPI, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session
from sqlalchemy import select
from src.security.database import get_db
from src.security.models import User, Role, Workspace
from src.security.auth import CurrentUser, get_current_user, require_permission, current_user_profile
from src.security.rbac import initialize_database, assign_role
from src.security.workspaces import ensure_workspace_for_upload, require_workspace_query_access
from src.agents.agents import Agent
from src.embedding.embedding import EmbeddingManager
from src.graph.workflow_graph import GraphBuilder
from src.ingestion.pdf_loader import PDFLoader
from src.tools.retriever_tool import RetrieverTool
from src.utils.logger import logging
from src.vectorstore.chroma_store import ChromaVectorStore
from src.vectorstore.sparse_store import SparseVectorStore
from langchain_classic.retrievers import EnsembleRetriever
from src.vectorstore.reranker import DocumentReranker
from src.vectorstore.reranking_retriever import RerankingRetriever
from src.models.state import State
load_dotenv()

class QueryRequest(BaseModel):
    question: str = Field(min_length = 1, max_length = 10000)
    workspace_id: str = Field(min_length = 1, max_length = 128)
    user_controls: dict = Field(default_factory = dict)

class QueryResponse(BaseModel):
    answer: str
    tool_used: Optional[str] = None
    rewritten_queries: List[str] = Field(default_factory = list)

class UploadResponse(BaseModel):
    message: str
    pages_extracted: int
    files_processed: List[str]
    workspace_id: str

class HealthResponse(BaseModel):
    status: str

class BackendServices:
    """Backend-owned runtime resources. No Streamlit state is used here.
    The in-memory registry is suitable for a single FastAPI process/local setup.
    For multi-worker or multi-replica production, replace it with persistent
    vector storage and resolve the retriever by workspace_id on each request.
    """
    def __init__(self):
        self._retrievers: Dict[str, object] = {}
        self._lock = threading.RLock()
        self._graph_image_b64 = None

    def set_retriever(self, workspace_id: str, retriever) -> None:
        with self._lock:
            self._retrievers[workspace_id] = retriever

    def get_retriever(self, workspace_id: str):
        with self._lock:
            return self._retrievers.get(workspace_id)

app = FastAPI(title="Agentic RAG API", version="1.1.0")
services = BackendServices()


@app.on_event("startup")
def startup_security_database():
    """Create initial security tables and seed least-privilege RBAC roles."""
    try:
        initialize_database()
        logging.info("Security database initialized successfully.")
    except Exception:
        # Do not crash the whole backend (uvicorn SystemExit(3)) if the DB is unreachable.
        # The real error is written to the logs so DATABASE_URL can be fixed.
        logging.exception("Security database initialization failed. Check DATABASE_URL in Streamlit secrets.")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(status="healthy")


@app.get("/me")
def get_my_profile(
    current_user: CurrentUser = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return current_user_profile(current_user, db)


@app.post("/admin/users/{user_id}/roles/{role_name}")
def grant_user_role(
    user_id: str,
    role_name: str,
    _admin: CurrentUser = Depends(require_permission("users:manage")),
    db: Session = Depends(get_db),
):
    """Grant a role. Only an existing administrator can call this endpoint."""
    if role_name not in {"user", "admin"}:
        raise HTTPException(status_code=400, detail="Unsupported role")
    target_user = db.get(User, user_id)
    if target_user is None:
        raise HTTPException(status_code=404, detail="User not found")
    try:
        assign_role(db, target_user.id, role_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"message": "Role assigned", "user_id": user_id, "role": role_name}


@app.post("/upload", response_model=UploadResponse)
async def upload_documents(
    files: List[UploadFile] = File(...),
    workspace_id: str = Form(...),
    user_controls: str = Form("{}"),
    current_user: CurrentUser = Depends(require_permission("documents:upload")),
    db: Session = Depends(get_db),
):
    """Ingest PDFs only into a workspace owned by or shared with the caller."""
    try:
        ensure_workspace_for_upload(db, workspace_id, current_user)
        controls = json.loads(user_controls)
        if not isinstance(controls, dict):
            raise HTTPException(status_code=400, detail="user_controls must be a JSON object")

        all_documents = []
        processed_files = []

        for upload in files:
            filename = upload.filename or "uploaded.pdf"
            content_type = upload.content_type or ""
            if content_type != "application/pdf" and not filename.lower().endswith(".pdf"):
                logging.warning("Rejected non-PDF upload: %s", filename)
                continue

            raw = await upload.read()
            if not raw:
                continue

            file_obj = io.BytesIO(raw)
            file_obj.type = "application/pdf"
            file_obj.content_type = "application/pdf"
            file_obj.name = filename
            file_obj.filename = filename

            loader = PDFLoader(file_obj, controls)
            docs = loader.load_documents()
            for document in docs:
                document.metadata = document.metadata or {}
                document.metadata.update({
                    "workspace_id": workspace_id,
                    "owner_id": current_user.id,
                })
            all_documents.extend(docs)
            processed_files.append(filename)

        if not all_documents:
            raise HTTPException(status_code=400, detail="No valid PDF documents could be processed")

        embeddings = EmbeddingManager(controls["EMBEDDING_MODELS"]).create_embeddings()
        reranker_model = controls.get("RERANKER_MODEL")
        vector_db = ChromaVectorStore(all_documents, embeddings).create_vectorstore()
        dense_retriever = RetrieverTool(vector_db, top_k=int(controls["TOP_K"])).get_retriever()
        sparse_retriever = SparseVectorStore(all_documents, top_k=int(controls["TOP_K"])).create_sparse_retriever()
        ensemble_retriever = EnsembleRetriever(
            retrievers=[dense_retriever, sparse_retriever],
            weights=[0.7, 0.3],
        )
        reranker = DocumentReranker(model_name=reranker_model, top_k=int(controls["TOP_K"]))
        final_retriever = RerankingRetriever(
            base_retriever=ensemble_retriever,
            reranker=reranker,
            candidate_k=int(controls["TOP_K"]),
        )
        services.set_retriever(workspace_id, final_retriever)

        logging.info("Indexed %d chunks for workspace %s by user %s", len(all_documents), workspace_id, current_user.id)
        return UploadResponse(
            message="Documents indexed successfully.",
            pages_extracted=len(all_documents),
            files_processed=processed_files,
            workspace_id=workspace_id,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logging.exception("Document ingestion failed")
        raise HTTPException(status_code=500, detail="Document processing failed") from exc
    finally:
        for upload in files:
            await upload.close()


@app.post("/query", response_model=QueryResponse, include_in_schema=False)
async def query_documents(
    request: QueryRequest,
    current_user: CurrentUser = Depends(require_permission("documents:query")),
    db: Session = Depends(get_db),
):
    """Run the existing Agentic RAG workflow after workspace authorization."""
    try:
        question = request.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Question cannot be empty")

        # A workspace exists only after the first upload. Without documents the agent can
        # still answer with Wikipedia / arXiv / Tavily, so only check membership when the
        # workspace exists (another user's workspace is still rejected with 403).
        retriever = None
        if db.get(Workspace, request.workspace_id) is not None:
            require_workspace_query_access(db, request.workspace_id, current_user)
            retriever = services.get_retriever(request.workspace_id)

        if not os.getenv("GROQ_API_KEY"):
            raise HTTPException(status_code=503, detail="LLM provider is not configured on the server")

        graph_builder = GraphBuilder(retriever=retriever, user_controls=request.user_controls)
        graph = graph_builder.build_graph()
        answer, tool_name, rewritten_queries = graph_builder.execute(
            graph=graph,
            query=question,
            user_controls=request.user_controls,
        )
        return QueryResponse(
            answer=answer or "No response generated.",
            tool_used=tool_name or None,
            rewritten_queries=rewritten_queries or [],
        )
    except HTTPException:
        raise
    except Exception as exc:
        logging.exception("Query endpoint failed")
        raise HTTPException(status_code=500, detail="Query processing failed") from exc
