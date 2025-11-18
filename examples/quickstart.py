#!/usr/bin/env python3
"""
Quickstart example for the Inclusive Knowledge Hub.

This script demonstrates basic usage of the knowledge hub
for ingesting, searching, and querying multimodal content.
"""
import sys
sys.path.insert(0, "/app")

from src.agent.knowledge_agent import KnowledgeAgent


def main():
    print("=" * 60)
    print("Inclusive Knowledge Hub - Quickstart Demo")
    print("=" * 60)

    # Initialize the agent
    print("\n1. Initializing Knowledge Agent...")
    agent = KnowledgeAgent()
    print("   ✓ Agent initialized")

    # Check status
    print("\n2. Checking system status...")
    status = agent.get_status()
    print(f"   Collections: {list(status['collections'].keys())}")
    print(f"   Memory stats: {status['memory']}")

    # Teach the agent some facts
    print("\n3. Teaching the agent some information...")

    facts = [
        ("Python is a high-level programming language created by Guido van Rossum.", "fact", 0.9),
        ("Vector databases store embeddings for semantic search.", "fact", 0.8),
        ("Accessibility means designing for all users including those with disabilities.", "fact", 0.9),
    ]

    for content, category, importance in facts:
        memory_id = agent.learn(content, category, importance)
        print(f"   ✓ Learned: {content[:50]}... (ID: {memory_id[:8]})")

    # Ask questions
    print("\n4. Asking questions...")

    questions = [
        "What is Python?",
        "What are vector databases used for?",
        "Why is accessibility important?",
    ]

    for question in questions:
        print(f"\n   Q: {question}")
        result = agent.ask(question, use_llm=False)
        answer = result['answer'][:200] + "..." if len(result['answer']) > 200 else result['answer']
        print(f"   A: {answer}")
        print(f"   Confidence: {result['confidence']:.2f}")

    # Search demonstration
    print("\n5. Searching the knowledge base...")

    search_result = agent.search(
        query="programming language",
        limit=3,
        use_memory=True,
    )

    print(f"   Found {len(search_result['results'])} results")
    for i, result in enumerate(search_result['results'][:3]):
        print(f"   {i+1}. Score: {result.get('score', 0):.3f}")

    # Memory recall
    print("\n6. Recalling memories...")

    memories = agent.memory.recall("programming", limit=3)
    print(f"   Found {len(memories)} relevant memories")
    for mem in memories:
        print(f"   - [{mem['memory_type']}] {mem['content'][:50]}...")

    print("\n" + "=" * 60)
    print("Demo complete! The Knowledge Hub is ready to use.")
    print("=" * 60)


if __name__ == "__main__":
    main()
