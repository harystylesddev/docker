"""
Agent memory system using Qdrant for long-term storage.
"""
from typing import Dict, Any, List, Optional
from datetime import datetime
import uuid
from loguru import logger
import sys

sys.path.insert(0, "/app")
from src.core.vector_store import VectorStore
from src.core.embeddings import EmbeddingGenerator
from config.settings import settings


class AgentMemory:
    """
    Manages agent memory using Qdrant for semantic storage and retrieval.
    Supports both short-term conversation context and long-term knowledge.
    """

    def __init__(self):
        """Initialize memory system."""
        self.vector_store = VectorStore()
        self.embeddings = EmbeddingGenerator()
        self.collection_name = settings.memory_collection

        # Ensure collection exists
        self.vector_store.create_collection(
            self.collection_name,
            settings.embedding_dimension,
        )

        # Short-term memory (in-memory for current session)
        self.short_term: List[Dict[str, Any]] = []

    def add_memory(
        self,
        content: str,
        memory_type: str = "interaction",
        metadata: Dict[str, Any] = None,
        importance: float = 0.5,
    ) -> str:
        """
        Add a memory to long-term storage.

        Args:
            content: Memory content
            memory_type: Type of memory ('interaction', 'fact', 'preference', 'context')
            metadata: Additional metadata
            importance: Importance score 0-1

        Returns:
            Memory ID
        """
        memory_id = str(uuid.uuid4())

        # Generate embedding
        embedding = self.embeddings.embed_text(content)[0].tolist()

        # Build memory payload
        payload = {
            "content": content,
            "memory_type": memory_type,
            "importance": importance,
            "created_at": datetime.now().isoformat(),
            "access_count": 0,
            "last_accessed": None,
        }

        if metadata:
            payload.update(metadata)

        # Store in Qdrant
        success = self.vector_store.upsert_points(
            self.collection_name,
            [{"id": memory_id, "vector": embedding, "payload": payload}],
        )

        if success:
            logger.info(f"Added memory {memory_id}: {content[:50]}...")

        return memory_id

    def add_to_short_term(
        self,
        role: str,
        content: str,
        metadata: Dict[str, Any] = None,
    ) -> None:
        """
        Add to short-term conversation memory.

        Args:
            role: 'user' or 'assistant'
            content: Message content
            metadata: Additional metadata
        """
        memory = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        }

        if metadata:
            memory.update(metadata)

        self.short_term.append(memory)

        # Limit short-term memory size
        max_short_term = 20
        if len(self.short_term) > max_short_term:
            # Consolidate old memories to long-term
            old_memories = self.short_term[:-max_short_term]
            self._consolidate_to_long_term(old_memories)
            self.short_term = self.short_term[-max_short_term:]

    def recall(
        self,
        query: str,
        limit: int = 5,
        memory_type: Optional[str] = None,
        min_importance: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """
        Recall relevant memories based on query.

        Args:
            query: Search query
            limit: Maximum memories to return
            memory_type: Filter by memory type
            min_importance: Minimum importance threshold

        Returns:
            List of relevant memories
        """
        # Generate query embedding
        query_embedding = self.embeddings.embed_text(query)[0].tolist()

        # Build filters
        filters = {}
        if memory_type:
            filters["memory_type"] = memory_type
        if min_importance > 0:
            filters["importance"] = {"range": {"gte": min_importance}}

        # Search memories
        results = self.vector_store.search(
            self.collection_name,
            query_embedding,
            limit=limit,
            filters=filters if filters else None,
        )

        # Update access metadata
        for result in results:
            self._update_access_metadata(result["id"])

        return [
            {
                "id": r["id"],
                "content": r["payload"].get("content", ""),
                "memory_type": r["payload"].get("memory_type", ""),
                "importance": r["payload"].get("importance", 0),
                "relevance_score": r["score"],
                "created_at": r["payload"].get("created_at"),
            }
            for r in results
        ]

    def get_context_for_query(self, query: str) -> str:
        """
        Get relevant context for a query by combining short and long-term memory.

        Args:
            query: User query

        Returns:
            Combined context string
        """
        context_parts = []

        # Include recent short-term memory
        if self.short_term:
            recent = self.short_term[-5:]
            context_parts.append("Recent conversation:")
            for mem in recent:
                context_parts.append(f"  {mem['role']}: {mem['content'][:200]}")

        # Get relevant long-term memories
        memories = self.recall(query, limit=3)
        if memories:
            context_parts.append("\nRelevant memories:")
            for mem in memories:
                context_parts.append(
                    f"  [{mem['memory_type']}] {mem['content'][:200]}"
                )

        return "\n".join(context_parts)

    def _consolidate_to_long_term(self, memories: List[Dict[str, Any]]) -> None:
        """Consolidate short-term memories to long-term storage."""
        for mem in memories:
            self.add_memory(
                content=f"{mem['role']}: {mem['content']}",
                memory_type="conversation",
                metadata={"original_role": mem["role"]},
                importance=0.3,
            )

    def _update_access_metadata(self, memory_id: str) -> None:
        """Update access count and timestamp for a memory."""
        # This would require updating the point in Qdrant
        # For now, we'll skip this optimization
        pass

    def forget(self, memory_id: str) -> bool:
        """
        Delete a specific memory.

        Args:
            memory_id: Memory to delete

        Returns:
            True if successful
        """
        return self.vector_store.delete_points(self.collection_name, [memory_id])

    def clear_short_term(self) -> None:
        """Clear short-term memory."""
        self.short_term = []

    def get_memory_stats(self) -> Dict[str, Any]:
        """Get memory system statistics."""
        info = self.vector_store.get_collection_info(self.collection_name)
        return {
            "long_term_count": info.get("points_count", 0),
            "short_term_count": len(self.short_term),
            "collection_status": info.get("status", "unknown"),
        }
