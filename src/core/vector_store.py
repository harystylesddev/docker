"""
Vector store interface for Qdrant operations.
"""
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    Range,
    SearchParams,
    UpdateStatus,
)
from loguru import logger
import sys

# Add config to path
sys.path.insert(0, "/app")
from config.settings import settings


class VectorStore:
    """
    Manages vector storage and retrieval using Qdrant.
    Supports multiple collections for different data modalities.
    """

    def __init__(self):
        """Initialize connection to Qdrant."""
        self.client = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            api_key=settings.qdrant_api_key,
        )
        logger.info(f"Connected to Qdrant at {settings.qdrant_host}:{settings.qdrant_port}")

    def create_collection(
        self,
        collection_name: str,
        vector_size: int = None,
        distance: Distance = Distance.COSINE,
    ) -> bool:
        """
        Create a new collection if it doesn't exist.

        Args:
            collection_name: Name of the collection
            vector_size: Dimension of vectors
            distance: Distance metric to use

        Returns:
            True if created or already exists
        """
        if vector_size is None:
            vector_size = settings.embedding_dimension

        try:
            # Check if collection exists
            collections = self.client.get_collections().collections
            if any(c.name == collection_name for c in collections):
                logger.info(f"Collection '{collection_name}' already exists")
                return True

            # Create collection
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=distance),
            )
            logger.info(f"Created collection '{collection_name}' with vector size {vector_size}")
            return True

        except Exception as e:
            logger.error(f"Error creating collection '{collection_name}': {e}")
            return False

    def initialize_collections(self) -> None:
        """Initialize all required collections for the knowledge hub."""
        collections = [
            (settings.documents_collection, settings.embedding_dimension),
            (settings.images_collection, 512),  # CLIP embedding size
            (settings.code_collection, 768),  # CodeBERT embedding size
            (settings.audio_collection, settings.embedding_dimension),
            (settings.video_collection, 512),  # CLIP for video frames
            (settings.memory_collection, settings.embedding_dimension),
        ]

        for name, size in collections:
            self.create_collection(name, size)

    def upsert_points(
        self,
        collection_name: str,
        points: List[Dict[str, Any]],
    ) -> bool:
        """
        Insert or update points in a collection.

        Args:
            collection_name: Target collection
            points: List of dicts with 'id', 'vector', and 'payload'

        Returns:
            True if successful
        """
        try:
            point_structs = [
                PointStruct(
                    id=p["id"],
                    vector=p["vector"],
                    payload=p.get("payload", {}),
                )
                for p in points
            ]

            result = self.client.upsert(
                collection_name=collection_name,
                wait=True,
                points=point_structs,
            )

            success = result.status == UpdateStatus.COMPLETED
            if success:
                logger.info(f"Upserted {len(points)} points to '{collection_name}'")
            return success

        except Exception as e:
            logger.error(f"Error upserting to '{collection_name}': {e}")
            return False

    def search(
        self,
        collection_name: str,
        query_vector: List[float],
        limit: int = 10,
        score_threshold: float = None,
        filters: Dict[str, Any] = None,
        with_payload: bool = True,
        with_vectors: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Search for similar vectors in a collection.

        Args:
            collection_name: Collection to search
            query_vector: Query embedding
            limit: Maximum results to return
            score_threshold: Minimum similarity score
            filters: Payload filters
            with_payload: Include payload in results
            with_vectors: Include vectors in results

        Returns:
            List of search results with scores
        """
        try:
            # Build filter if provided
            query_filter = None
            if filters:
                must_conditions = []
                for key, value in filters.items():
                    if isinstance(value, dict) and "range" in value:
                        must_conditions.append(
                            FieldCondition(
                                key=key,
                                range=Range(**value["range"]),
                            )
                        )
                    else:
                        must_conditions.append(
                            FieldCondition(
                                key=key,
                                match=MatchValue(value=value),
                            )
                        )
                query_filter = Filter(must=must_conditions)

            results = self.client.search(
                collection_name=collection_name,
                query_vector=query_vector,
                limit=limit,
                score_threshold=score_threshold,
                query_filter=query_filter,
                with_payload=with_payload,
                with_vectors=with_vectors,
            )

            return [
                {
                    "id": r.id,
                    "score": r.score,
                    "payload": r.payload if with_payload else None,
                    "vector": r.vector if with_vectors else None,
                }
                for r in results
            ]

        except Exception as e:
            logger.error(f"Error searching '{collection_name}': {e}")
            return []

    def search_across_collections(
        self,
        query_vector: List[float],
        collections: List[str] = None,
        limit_per_collection: int = 5,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Search across multiple collections for multimodal results.

        Args:
            query_vector: Query embedding
            collections: List of collections to search
            limit_per_collection: Results per collection

        Returns:
            Dict mapping collection names to results
        """
        if collections is None:
            collections = [
                settings.documents_collection,
                settings.images_collection,
                settings.code_collection,
                settings.audio_collection,
                settings.video_collection,
            ]

        results = {}
        for collection in collections:
            results[collection] = self.search(
                collection_name=collection,
                query_vector=query_vector,
                limit=limit_per_collection,
            )

        return results

    def get_recommendations(
        self,
        collection_name: str,
        positive_ids: List[str],
        negative_ids: List[str] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Get recommendations based on positive and negative examples.

        Args:
            collection_name: Collection to search
            positive_ids: IDs of positive examples
            negative_ids: IDs of negative examples
            limit: Maximum results

        Returns:
            List of recommended items
        """
        try:
            results = self.client.recommend(
                collection_name=collection_name,
                positive=positive_ids,
                negative=negative_ids or [],
                limit=limit,
                with_payload=True,
            )

            return [
                {
                    "id": r.id,
                    "score": r.score,
                    "payload": r.payload,
                }
                for r in results
            ]

        except Exception as e:
            logger.error(f"Error getting recommendations from '{collection_name}': {e}")
            return []

    def delete_points(
        self,
        collection_name: str,
        point_ids: List[str],
    ) -> bool:
        """Delete points from a collection."""
        try:
            self.client.delete(
                collection_name=collection_name,
                points_selector=point_ids,
            )
            logger.info(f"Deleted {len(point_ids)} points from '{collection_name}'")
            return True

        except Exception as e:
            logger.error(f"Error deleting from '{collection_name}': {e}")
            return False

    def get_collection_info(self, collection_name: str) -> Dict[str, Any]:
        """Get information about a collection."""
        try:
            info = self.client.get_collection(collection_name)
            return {
                "name": collection_name,
                "vectors_count": info.vectors_count,
                "points_count": info.points_count,
                "status": info.status.value,
            }
        except Exception as e:
            logger.error(f"Error getting info for '{collection_name}': {e}")
            return {}

    def list_collections(self) -> List[str]:
        """List all collections."""
        try:
            collections = self.client.get_collections().collections
            return [c.name for c in collections]
        except Exception as e:
            logger.error(f"Error listing collections: {e}")
            return []
