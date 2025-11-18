"""
AI Knowledge Agent with multimodal search, memory, and recommendations.
"""
from typing import Dict, Any, List, Optional
from datetime import datetime
from loguru import logger
import sys

sys.path.insert(0, "/app")
from src.core.vector_store import VectorStore
from src.core.embeddings import EmbeddingGenerator
from src.agent.memory import AgentMemory
from src.processors import (
    DocumentProcessor,
    ImageProcessor,
    CodeProcessor,
    AudioProcessor,
    VideoProcessor,
)
from config.settings import settings


class KnowledgeAgent:
    """
    AI agent that provides intelligent search, memory, and recommendations
    across multimodal data stored in Qdrant.
    """

    def __init__(self):
        """Initialize the knowledge agent."""
        self.vector_store = VectorStore()
        self.embeddings = EmbeddingGenerator()
        self.memory = AgentMemory()

        # Initialize processors
        self.processors = {
            "document": DocumentProcessor(),
            "image": ImageProcessor(),
            "code": CodeProcessor(),
            "audio": AudioProcessor(),
            "video": VideoProcessor(),
        }

        # Initialize collections
        self.vector_store.initialize_collections()

        # User preferences for personalization
        self.user_preferences: Dict[str, Any] = {}

        logger.info("Knowledge Agent initialized")

    def ingest(
        self,
        file_path: str,
        content_type: Optional[str] = None,
        metadata: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        """
        Ingest a file into the knowledge base.

        Args:
            file_path: Path to file
            content_type: Type override ('document', 'image', 'code', 'audio', 'video')
            metadata: Additional metadata

        Returns:
            Ingestion result with ID and status
        """
        from pathlib import Path

        path = Path(file_path)
        ext = path.suffix.lower()

        # Determine content type if not specified
        if content_type is None:
            content_type = self._detect_content_type(ext)

        if content_type is None:
            return {
                "success": False,
                "error": f"Unsupported file type: {ext}",
            }

        # Process file
        processor = self.processors.get(content_type)
        if processor is None:
            return {
                "success": False,
                "error": f"No processor for type: {content_type}",
            }

        try:
            result = processor.process(file_path, metadata)

            # Generate embeddings and store
            collection = self._get_collection_for_type(content_type)

            if content_type == "image":
                # Use image embedding
                embedding = self.embeddings.embed_image(file_path).tolist()
                points = [{
                    "id": result["id"],
                    "vector": embedding,
                    "payload": result["metadata"],
                }]
            elif "chunks" in result and result["chunks"]:
                # Store multiple chunks
                points = []
                for i, chunk in enumerate(result["chunks"]):
                    chunk_id = f"{result['id']}_chunk_{i}"
                    embedding = self.embeddings.embed_text(chunk)[0].tolist()
                    chunk_payload = {
                        **result["metadata"],
                        "chunk_index": i,
                        "chunk_content": chunk,
                        "parent_id": result["id"],
                    }
                    points.append({
                        "id": chunk_id,
                        "vector": embedding,
                        "payload": chunk_payload,
                    })
            else:
                # Single embedding
                content = result.get("content", result.get("transcript", ""))
                embedding = self.embeddings.embed_text(content)[0].tolist()
                points = [{
                    "id": result["id"],
                    "vector": embedding,
                    "payload": result["metadata"],
                }]

            # Store in Qdrant
            success = self.vector_store.upsert_points(collection, points)

            return {
                "success": success,
                "id": result["id"],
                "content_type": content_type,
                "chunks_stored": len(points),
                "metadata": result["metadata"],
            }

        except Exception as e:
            logger.error(f"Error ingesting {file_path}: {e}")
            return {
                "success": False,
                "error": str(e),
            }

    def search(
        self,
        query: str,
        content_types: List[str] = None,
        limit: int = 10,
        filters: Dict[str, Any] = None,
        use_memory: bool = True,
    ) -> Dict[str, Any]:
        """
        Search across the knowledge base.

        Args:
            query: Search query
            content_types: Types to search ('document', 'image', 'code', 'audio', 'video')
            limit: Maximum results
            filters: Additional filters
            use_memory: Whether to use memory for context

        Returns:
            Search results with metadata
        """
        # Add to memory
        if use_memory:
            self.memory.add_to_short_term("user", f"Search: {query}")

        # Get context from memory
        context = ""
        if use_memory:
            context = self.memory.get_context_for_query(query)

        # Determine which collections to search
        if content_types is None:
            content_types = ["document", "image", "code", "audio", "video"]

        results = {}

        for content_type in content_types:
            collection = self._get_collection_for_type(content_type)

            # Choose appropriate embedding
            if content_type == "image":
                query_embedding = self.embeddings.embed_query(query, "image").tolist()
            elif content_type == "code":
                query_embedding = self.embeddings.embed_query(query, "code").tolist()
            else:
                query_embedding = self.embeddings.embed_query(query, "text").tolist()

            # Search
            search_results = self.vector_store.search(
                collection,
                query_embedding,
                limit=limit,
                filters=filters,
            )

            results[content_type] = search_results

        # Combine and rank results
        combined = self._combine_search_results(results, limit)

        # Log search for memory
        if use_memory and combined:
            summary = f"Found {len(combined)} results for '{query}'"
            self.memory.add_to_short_term("assistant", summary)

        return {
            "query": query,
            "results": combined,
            "results_by_type": results,
            "context_used": context if use_memory else None,
        }

    def get_recommendations(
        self,
        item_id: str,
        content_type: str,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Get recommendations based on an item.

        Args:
            item_id: ID of the reference item
            content_type: Type of the item
            limit: Number of recommendations

        Returns:
            List of recommended items
        """
        collection = self._get_collection_for_type(content_type)

        return self.vector_store.get_recommendations(
            collection,
            positive_ids=[item_id],
            limit=limit,
        )

    def get_personalized_recommendations(
        self,
        user_id: str = None,
        limit: int = 10,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Get personalized recommendations based on user history.

        Args:
            user_id: User identifier
            limit: Number of recommendations per type

        Returns:
            Dict of recommendations by content type
        """
        recommendations = {}

        # Get user's recent interactions from memory
        recent = self.memory.recall(
            "user preferences and interests",
            limit=5,
            memory_type="interaction",
        )

        if not recent:
            # Return general popular items if no history
            return self._get_popular_items(limit)

        # Build context from recent interactions
        context = " ".join([m["content"] for m in recent])
        context_embedding = self.embeddings.embed_text(context)[0].tolist()

        # Search each collection
        for content_type in ["document", "image", "code", "audio", "video"]:
            collection = self._get_collection_for_type(content_type)
            results = self.vector_store.search(
                collection,
                context_embedding,
                limit=limit,
            )
            recommendations[content_type] = results

        return recommendations

    def ask(
        self,
        question: str,
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        """
        Ask a question and get an AI-generated answer based on the knowledge base.

        Args:
            question: User question
            use_llm: Whether to use LLM for answer generation

        Returns:
            Answer with sources
        """
        # Search for relevant context
        search_results = self.search(question, limit=5)

        # Get memory context
        memory_context = self.memory.get_context_for_query(question)

        # Build context from search results
        sources = []
        context_parts = []

        for result in search_results["results"][:5]:
            source_info = {
                "id": result["id"],
                "score": result["score"],
                "type": result.get("payload", {}).get("content_type", "unknown"),
                "file": result.get("payload", {}).get("file_name", "unknown"),
            }
            sources.append(source_info)

            # Add content to context
            content = result.get("payload", {}).get("chunk_content", "")
            if not content:
                content = result.get("payload", {}).get("content", "")[:500]
            context_parts.append(content)

        context = "\n\n".join(context_parts)

        if use_llm and (settings.openai_api_key or settings.anthropic_api_key):
            answer = self._generate_answer(question, context, memory_context)
        else:
            # Simple extractive answer
            answer = f"Based on {len(sources)} sources:\n\n{context[:1000]}"

        # Store in memory
        self.memory.add_to_short_term("user", question)
        self.memory.add_to_short_term("assistant", answer[:500])

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "confidence": self._calculate_confidence(search_results["results"]),
        }

    def learn(
        self,
        content: str,
        category: str = "fact",
        importance: float = 0.7,
    ) -> str:
        """
        Teach the agent new information.

        Args:
            content: Information to learn
            category: Category of information
            importance: Importance score

        Returns:
            Memory ID
        """
        return self.memory.add_memory(
            content=content,
            memory_type=category,
            importance=importance,
        )

    def _detect_content_type(self, extension: str) -> Optional[str]:
        """Detect content type from file extension."""
        ext = extension.lower()

        if ext in settings.supported_document_formats:
            return "document"
        elif ext in settings.supported_image_formats:
            return "image"
        elif ext in settings.supported_code_formats:
            return "code"
        elif ext in settings.supported_audio_formats:
            return "audio"
        elif ext in settings.supported_video_formats:
            return "video"

        return None

    def _get_collection_for_type(self, content_type: str) -> str:
        """Get Qdrant collection name for content type."""
        mapping = {
            "document": settings.documents_collection,
            "image": settings.images_collection,
            "code": settings.code_collection,
            "audio": settings.audio_collection,
            "video": settings.video_collection,
        }
        return mapping.get(content_type, settings.documents_collection)

    def _combine_search_results(
        self,
        results_by_type: Dict[str, List[Dict[str, Any]]],
        limit: int,
    ) -> List[Dict[str, Any]]:
        """Combine and rank results from multiple collections."""
        combined = []

        for content_type, results in results_by_type.items():
            for result in results:
                result["content_type"] = content_type
                combined.append(result)

        # Sort by score
        combined.sort(key=lambda x: x.get("score", 0), reverse=True)

        return combined[:limit]

    def _generate_answer(
        self,
        question: str,
        context: str,
        memory_context: str,
    ) -> str:
        """Generate answer using LLM."""
        try:
            if settings.openai_api_key:
                return self._generate_with_openai(question, context, memory_context)
            elif settings.anthropic_api_key:
                return self._generate_with_anthropic(question, context, memory_context)
        except Exception as e:
            logger.error(f"Error generating answer: {e}")

        return f"Could not generate answer. Context found:\n\n{context[:500]}"

    def _generate_with_openai(
        self,
        question: str,
        context: str,
        memory_context: str,
    ) -> str:
        """Generate answer using OpenAI."""
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key)

        system_prompt = """You are a helpful knowledge assistant. Answer questions based on the provided context.
If the context doesn't contain relevant information, say so. Be concise but thorough."""

        user_prompt = f"""Context from knowledge base:
{context}

Memory context:
{memory_context}

Question: {question}

Please provide a helpful answer based on the context above."""

        response = client.chat.completions.create(
            model=settings.agent_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=1000,
        )

        return response.choices[0].message.content

    def _generate_with_anthropic(
        self,
        question: str,
        context: str,
        memory_context: str,
    ) -> str:
        """Generate answer using Anthropic."""
        import anthropic

        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

        prompt = f"""You are a helpful knowledge assistant. Answer the following question based on the provided context.

Context from knowledge base:
{context}

Memory context:
{memory_context}

Question: {question}

Please provide a helpful answer based on the context above. If the context doesn't contain relevant information, say so."""

        response = client.messages.create(
            model="claude-3-sonnet-20240229",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}],
        )

        return response.content[0].text

    def _calculate_confidence(self, results: List[Dict[str, Any]]) -> float:
        """Calculate confidence score based on search results."""
        if not results:
            return 0.0

        # Average of top scores, weighted
        scores = [r.get("score", 0) for r in results[:3]]
        if not scores:
            return 0.0

        return sum(scores) / len(scores)

    def _get_popular_items(self, limit: int) -> Dict[str, List[Dict[str, Any]]]:
        """Get popular items when no user history available."""
        # This would typically query based on access counts
        # For now, return empty
        return {}

    def get_status(self) -> Dict[str, Any]:
        """Get agent status and statistics."""
        collections = self.vector_store.list_collections()

        stats = {
            "collections": {},
            "memory": self.memory.get_memory_stats(),
        }

        for collection in collections:
            info = self.vector_store.get_collection_info(collection)
            stats["collections"][collection] = info

        return stats
