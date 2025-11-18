#!/usr/bin/env python3
"""
Multimodal ingestion demo for the Inclusive Knowledge Hub.

This script demonstrates how to ingest different types of content:
- Documents (PDF, DOCX, TXT)
- Images
- Code files
- Audio files
- Video files
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, "/app")

from src.agent.knowledge_agent import KnowledgeAgent


def create_sample_files(base_dir: str) -> dict:
    """Create sample files for demonstration."""
    samples = {}

    # Create sample directory
    sample_dir = Path(base_dir) / "samples"
    sample_dir.mkdir(exist_ok=True)

    # Sample text document
    doc_path = sample_dir / "accessibility_guide.txt"
    doc_path.write_text("""
    Accessibility in Software Development
    =====================================

    Accessibility ensures that software is usable by people with various abilities.

    Key Principles:
    1. Perceivable - Information must be presentable in ways users can perceive
    2. Operable - Interface components must be operable by all users
    3. Understandable - Information and operation must be understandable
    4. Robust - Content must be robust enough for various assistive technologies

    Best Practices:
    - Use semantic HTML
    - Provide alt text for images
    - Ensure sufficient color contrast
    - Support keyboard navigation
    - Test with screen readers
    """)
    samples["document"] = str(doc_path)

    # Sample Python code
    code_path = sample_dir / "vector_search.py"
    code_path.write_text('''
    """Example vector search implementation."""

    from typing import List
    import numpy as np

    def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        return dot_product / (norm1 * norm2)

    def search_vectors(
        query: np.ndarray,
        database: List[np.ndarray],
        top_k: int = 5
    ) -> List[tuple]:
        """Search for most similar vectors."""
        similarities = []
        for i, vec in enumerate(database):
            sim = cosine_similarity(query, vec)
            similarities.append((i, sim))

        # Sort by similarity descending
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    ''')
    samples["code"] = str(code_path)

    # Sample markdown
    md_path = sample_dir / "education_platform.md"
    md_path.write_text("""
    # Inclusive Education Platform

    ## Overview
    An AI-powered platform that makes educational content accessible to all learners.

    ## Features
    - **Multimodal Content**: Support for text, images, audio, and video
    - **Adaptive Learning**: Personalized learning paths
    - **Accessibility**: Screen reader support, captions, transcripts
    - **Semantic Search**: Find relevant content quickly

    ## Use Cases
    1. Students with visual impairments can use audio descriptions
    2. Deaf students can access video transcripts
    3. All students benefit from semantic search capabilities
    """)
    samples["markdown"] = str(md_path)

    return samples


def main():
    print("=" * 60)
    print("Multimodal Ingestion Demo")
    print("=" * 60)

    # Initialize agent
    print("\n1. Initializing Knowledge Agent...")
    agent = KnowledgeAgent()
    print("   ✓ Agent ready")

    # Create sample files
    print("\n2. Creating sample files...")
    samples = create_sample_files("/app/data")
    for content_type, path in samples.items():
        print(f"   ✓ Created {content_type}: {Path(path).name}")

    # Ingest files
    print("\n3. Ingesting files into knowledge base...")

    for content_type, file_path in samples.items():
        result = agent.ingest(file_path)

        if result["success"]:
            print(f"   ✓ Ingested {content_type}")
            print(f"     - ID: {result['id'][:8]}...")
            print(f"     - Chunks: {result.get('chunks_stored', 1)}")
        else:
            print(f"   ✗ Failed to ingest {content_type}: {result.get('error')}")

    # Search across all content
    print("\n4. Searching across all content types...")

    queries = [
        "accessibility best practices",
        "vector similarity search",
        "inclusive education",
    ]

    for query in queries:
        print(f"\n   Query: '{query}'")
        results = agent.search(query, limit=3)

        for i, result in enumerate(results["results"][:3]):
            content_type = result.get("content_type", "unknown")
            score = result.get("score", 0)
            filename = result.get("payload", {}).get("file_name", "unknown")
            print(f"   {i+1}. [{content_type}] {filename} (score: {score:.3f})")

    # Check final status
    print("\n5. Final system status...")
    status = agent.get_status()

    for collection, info in status["collections"].items():
        points = info.get("points_count", 0)
        if points > 0:
            print(f"   {collection}: {points} points")

    print("\n" + "=" * 60)
    print("Multimodal ingestion complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
