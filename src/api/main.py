"""
FastAPI application for the Inclusive Knowledge Hub.
"""
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import tempfile
import os
from pathlib import Path
from loguru import logger
import sys

sys.path.insert(0, "/app")
from src.agent.knowledge_agent import KnowledgeAgent
from config.settings import settings


# Initialize FastAPI app
app = FastAPI(
    title="Inclusive Knowledge Hub",
    description="AI-powered multimodal search, memory, and recommendations using Qdrant",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize agent (lazy loading)
_agent = None


def get_agent() -> KnowledgeAgent:
    """Get or create the knowledge agent."""
    global _agent
    if _agent is None:
        _agent = KnowledgeAgent()
    return _agent


# Request/Response models
class SearchRequest(BaseModel):
    query: str
    content_types: Optional[List[str]] = None
    limit: int = 10
    filters: Optional[Dict[str, Any]] = None
    use_memory: bool = True


class AskRequest(BaseModel):
    question: str
    use_llm: bool = True


class LearnRequest(BaseModel):
    content: str
    category: str = "fact"
    importance: float = 0.7


class RecommendationRequest(BaseModel):
    item_id: str
    content_type: str
    limit: int = 5


class MemoryRequest(BaseModel):
    content: str
    memory_type: str = "interaction"
    importance: float = 0.5
    metadata: Optional[Dict[str, Any]] = None


# API Endpoints
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "Inclusive Knowledge Hub",
        "version": "1.0.0",
        "description": "AI-powered multimodal search addressing accessibility and education",
        "endpoints": {
            "search": "/search",
            "ask": "/ask",
            "upload": "/upload",
            "recommendations": "/recommendations",
            "status": "/status",
        },
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    try:
        agent = get_agent()
        status = agent.get_status()
        return {
            "status": "healthy",
            "qdrant_connected": True,
            "collections": len(status.get("collections", {})),
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e),
        }


@app.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    content_type: Optional[str] = None,
    background_tasks: BackgroundTasks = None,
):
    """
    Upload and ingest a file into the knowledge base.

    Supports: documents, images, code, audio, video
    """
    # Validate file size
    max_size = settings.max_file_size_mb * 1024 * 1024
    content = await file.read()
    if len(content) > max_size:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max size: {settings.max_file_size_mb}MB",
        )

    # Save to temp file
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        agent = get_agent()
        result = agent.ingest(
            tmp_path,
            content_type=content_type,
            metadata={"original_filename": file.filename},
        )

        if not result["success"]:
            raise HTTPException(status_code=400, detail=result.get("error", "Ingestion failed"))

        return result

    finally:
        # Clean up temp file
        os.unlink(tmp_path)


@app.post("/search")
async def search(request: SearchRequest):
    """
    Search across the knowledge base.

    Searches documents, images, code, audio, and video content.
    """
    agent = get_agent()
    results = agent.search(
        query=request.query,
        content_types=request.content_types,
        limit=request.limit,
        filters=request.filters,
        use_memory=request.use_memory,
    )
    return results


@app.post("/ask")
async def ask_question(request: AskRequest):
    """
    Ask a question and get an AI-generated answer.

    Uses the knowledge base and memory for context.
    """
    agent = get_agent()
    result = agent.ask(
        question=request.question,
        use_llm=request.use_llm,
    )
    return result


@app.post("/learn")
async def learn(request: LearnRequest):
    """
    Teach the agent new information.
    """
    agent = get_agent()
    memory_id = agent.learn(
        content=request.content,
        category=request.category,
        importance=request.importance,
    )
    return {
        "success": True,
        "memory_id": memory_id,
    }


@app.post("/recommendations")
async def get_recommendations(request: RecommendationRequest):
    """
    Get recommendations based on an item.
    """
    agent = get_agent()
    recommendations = agent.get_recommendations(
        item_id=request.item_id,
        content_type=request.content_type,
        limit=request.limit,
    )
    return {
        "item_id": request.item_id,
        "recommendations": recommendations,
    }


@app.get("/recommendations/personalized")
async def get_personalized_recommendations(
    user_id: Optional[str] = None,
    limit: int = 10,
):
    """
    Get personalized recommendations based on user history.
    """
    agent = get_agent()
    recommendations = agent.get_personalized_recommendations(
        user_id=user_id,
        limit=limit,
    )
    return {
        "user_id": user_id,
        "recommendations": recommendations,
    }


@app.post("/memory")
async def add_memory(request: MemoryRequest):
    """
    Add information to agent memory.
    """
    agent = get_agent()
    memory_id = agent.memory.add_memory(
        content=request.content,
        memory_type=request.memory_type,
        metadata=request.metadata,
        importance=request.importance,
    )
    return {
        "success": True,
        "memory_id": memory_id,
    }


@app.get("/memory/recall")
async def recall_memory(
    query: str,
    limit: int = 5,
    memory_type: Optional[str] = None,
):
    """
    Recall relevant memories.
    """
    agent = get_agent()
    memories = agent.memory.recall(
        query=query,
        limit=limit,
        memory_type=memory_type,
    )
    return {
        "query": query,
        "memories": memories,
    }


@app.get("/status")
async def get_status():
    """
    Get agent and system status.
    """
    agent = get_agent()
    return agent.get_status()


@app.get("/collections")
async def list_collections():
    """
    List all Qdrant collections.
    """
    agent = get_agent()
    collections = agent.vector_store.list_collections()
    return {
        "collections": collections,
        "count": len(collections),
    }


@app.get("/collections/{collection_name}")
async def get_collection_info(collection_name: str):
    """
    Get information about a specific collection.
    """
    agent = get_agent()
    info = agent.vector_store.get_collection_info(collection_name)
    if not info:
        raise HTTPException(status_code=404, detail=f"Collection '{collection_name}' not found")
    return info


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize agent on startup."""
    logger.info("Starting Inclusive Knowledge Hub...")
    get_agent()
    logger.info("Knowledge Hub ready!")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
