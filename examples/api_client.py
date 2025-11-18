#!/usr/bin/env python3
"""
Example API client for the Inclusive Knowledge Hub.

This script demonstrates how to interact with the Knowledge Hub
via its REST API endpoints.
"""
import httpx
import json
from pathlib import Path


BASE_URL = "http://localhost:8000"


def check_health():
    """Check API health status."""
    print("Checking API health...")
    response = httpx.get(f"{BASE_URL}/health")
    print(f"Status: {response.json()}")
    return response.json()


def upload_file(file_path: str, content_type: str = None):
    """Upload a file to the knowledge base."""
    print(f"\nUploading: {file_path}")

    with open(file_path, "rb") as f:
        files = {"file": (Path(file_path).name, f)}
        params = {}
        if content_type:
            params["content_type"] = content_type

        response = httpx.post(
            f"{BASE_URL}/upload",
            files=files,
            params=params,
        )

    result = response.json()
    if result.get("success"):
        print(f"  ✓ Uploaded successfully (ID: {result['id'][:8]}...)")
    else:
        print(f"  ✗ Upload failed: {result.get('error')}")

    return result


def search(query: str, content_types: list = None, limit: int = 5):
    """Search the knowledge base."""
    print(f"\nSearching: '{query}'")

    payload = {
        "query": query,
        "limit": limit,
    }
    if content_types:
        payload["content_types"] = content_types

    response = httpx.post(f"{BASE_URL}/search", json=payload)
    result = response.json()

    print(f"  Found {len(result.get('results', []))} results:")
    for i, item in enumerate(result.get("results", [])[:5]):
        content_type = item.get("content_type", "unknown")
        score = item.get("score", 0)
        print(f"    {i+1}. [{content_type}] score: {score:.3f}")

    return result


def ask_question(question: str, use_llm: bool = False):
    """Ask a question to the knowledge hub."""
    print(f"\nAsking: '{question}'")

    response = httpx.post(
        f"{BASE_URL}/ask",
        json={"question": question, "use_llm": use_llm},
    )
    result = response.json()

    answer = result.get("answer", "No answer")[:300]
    confidence = result.get("confidence", 0)
    sources = len(result.get("sources", []))

    print(f"  Answer: {answer}...")
    print(f"  Confidence: {confidence:.2f}")
    print(f"  Sources: {sources}")

    return result


def learn_fact(content: str, category: str = "fact", importance: float = 0.7):
    """Teach the agent new information."""
    print(f"\nTeaching: '{content[:50]}...'")

    response = httpx.post(
        f"{BASE_URL}/learn",
        json={
            "content": content,
            "category": category,
            "importance": importance,
        },
    )
    result = response.json()

    if result.get("success"):
        print(f"  ✓ Learned (ID: {result['memory_id'][:8]}...)")
    else:
        print(f"  ✗ Failed to learn")

    return result


def get_recommendations(item_id: str, content_type: str, limit: int = 3):
    """Get recommendations based on an item."""
    print(f"\nGetting recommendations for: {item_id[:8]}...")

    response = httpx.post(
        f"{BASE_URL}/recommendations",
        json={
            "item_id": item_id,
            "content_type": content_type,
            "limit": limit,
        },
    )
    result = response.json()

    print(f"  Found {len(result.get('recommendations', []))} recommendations")
    return result


def recall_memory(query: str, limit: int = 3):
    """Recall relevant memories."""
    print(f"\nRecalling memories for: '{query}'")

    response = httpx.get(
        f"{BASE_URL}/memory/recall",
        params={"query": query, "limit": limit},
    )
    result = response.json()

    for mem in result.get("memories", []):
        mem_type = mem.get("memory_type", "unknown")
        content = mem.get("content", "")[:50]
        print(f"  - [{mem_type}] {content}...")

    return result


def get_status():
    """Get system status."""
    print("\nGetting system status...")

    response = httpx.get(f"{BASE_URL}/status")
    result = response.json()

    print("  Collections:")
    for name, info in result.get("collections", {}).items():
        points = info.get("points_count", 0)
        if points > 0:
            print(f"    - {name}: {points} points")

    return result


def main():
    print("=" * 60)
    print("Knowledge Hub API Client Demo")
    print("=" * 60)

    # Check health
    health = check_health()
    if health.get("status") != "healthy":
        print("API is not healthy. Please start the server first.")
        return

    # Teach some facts
    facts = [
        "The Web Content Accessibility Guidelines (WCAG) define how to make web content more accessible.",
        "Semantic search uses meaning and context rather than just keywords.",
        "Multimodal AI can process text, images, audio, and video together.",
    ]

    for fact in facts:
        learn_fact(fact)

    # Search
    search("accessibility guidelines", limit=3)
    search("semantic search", limit=3)

    # Ask questions
    ask_question("What are accessibility guidelines?")
    ask_question("How does semantic search work?")

    # Recall memories
    recall_memory("accessibility", limit=3)

    # Get status
    get_status()

    print("\n" + "=" * 60)
    print("API demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
