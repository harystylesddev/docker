# Inclusive Knowledge Hub

An AI-powered multimodal search, memory, and recommendation system built on **Qdrant** vector database. This project addresses the societal challenge of **accessibility and inclusive education** by enabling intelligent search and discovery across diverse content types.

## Societal Challenge Addressed

**Accessibility & Inclusive Education**: Making information accessible to everyone regardless of their learning style, abilities, or preferred content format. The system enables:

- **Cross-modal search**: Find information whether it's in documents, images, code, audio, or video
- **Semantic understanding**: Search by meaning, not just keywords
- **Memory & context**: Agent remembers conversations and learns user preferences
- **Content transcription**: Automatically transcribes audio/video for accessibility

## Features

- **Multimodal Data Processing**
  - Documents (PDF, DOCX, TXT, Markdown)
  - Images (with OCR text extraction)
  - Source code (Python, JavaScript, Java, etc.)
  - Audio (with transcription)
  - Video (frame extraction + transcription)

- **AI Agent Capabilities**
  - Semantic search across all content types
  - Long-term memory using Qdrant
  - Personalized recommendations
  - Question answering with sources

- **MCP Server Integration**
  - Compatible with [Qdrant MCP Server](https://github.com/qdrant/mcp-server-qdrant)
  - Easy integration with AI assistants

## Quick Start

### Prerequisites

- Docker and Docker Compose
- Python 3.11+ (for local development)
- Optional: OpenAI or Anthropic API key (for LLM features)

### 1. Start Qdrant

```bash
# Pull and run Qdrant
docker pull qdrant/qdrant

docker run -p 6333:6333 -p 6334:6334 \
    -v "$(pwd)/qdrant_storage:/qdrant/storage:z" \
    qdrant/qdrant
```

### 2. Run with Docker Compose

```bash
# Copy environment file
cp .env.example .env

# Edit .env with your API keys (optional but recommended)
# OPENAI_API_KEY=your-key-here

# Start all services
docker compose up -d

# View logs
docker compose logs -f knowledge-hub
```

### 3. Access the API

- **API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **Qdrant UI**: http://localhost:6333/dashboard

## Usage

### Python SDK

```python
from src.agent.knowledge_agent import KnowledgeAgent

# Initialize agent
agent = KnowledgeAgent()

# Ingest a document
result = agent.ingest("/path/to/document.pdf")
print(f"Ingested: {result['id']}")

# Search across all content
results = agent.search("accessibility best practices")
for item in results['results']:
    print(f"{item['content_type']}: {item['score']:.3f}")

# Ask a question
answer = agent.ask("What are the key principles of accessible design?")
print(answer['answer'])

# Teach the agent
agent.learn("WCAG guidelines help ensure web accessibility", category="fact")
```

### REST API

```bash
# Health check
curl http://localhost:8000/health

# Upload a file
curl -X POST http://localhost:8000/upload \
  -F "file=@document.pdf"

# Search
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "vector search", "limit": 5}'

# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How does semantic search work?"}'

# Get recommendations
curl -X POST http://localhost:8000/recommendations \
  -H "Content-Type: application/json" \
  -d '{"item_id": "abc123", "content_type": "document", "limit": 5}'
```

## MCP Server Integration

Configure the Qdrant MCP server for use with AI assistants:

```json
{
  "mcpServers": {
    "qdrant": {
      "command": "uvx",
      "args": ["mcp-server-qdrant"],
      "env": {
        "QDRANT_URL": "http://localhost:6333",
        "COLLECTION_NAME": "knowledge_hub"
      }
    }
  }
}
```

## Project Structure

```
├── config/
│   ├── settings.py          # Application configuration
│   └── mcp_config.json       # MCP server configuration
├── src/
│   ├── core/
│   │   ├── vector_store.py   # Qdrant operations
│   │   └── embeddings.py     # Embedding generation
│   ├── processors/
│   │   ├── document_processor.py
│   │   ├── image_processor.py
│   │   ├── code_processor.py
│   │   ├── audio_processor.py
│   │   └── video_processor.py
│   ├── agent/
│   │   ├── knowledge_agent.py  # Main AI agent
│   │   └── memory.py           # Memory system
│   └── api/
│       └── main.py           # FastAPI application
├── examples/
│   ├── quickstart.py         # Basic usage demo
│   ├── multimodal_demo.py    # Multimodal ingestion
│   └── api_client.py         # API client examples
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/upload` | POST | Upload and ingest file |
| `/search` | POST | Search knowledge base |
| `/ask` | POST | Ask a question |
| `/learn` | POST | Teach new information |
| `/recommendations` | POST | Get recommendations |
| `/memory/recall` | GET | Recall memories |
| `/status` | GET | System status |
| `/collections` | GET | List collections |

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `QDRANT_HOST` | Qdrant server host | `localhost` |
| `QDRANT_PORT` | Qdrant server port | `6333` |
| `OPENAI_API_KEY` | OpenAI API key | - |
| `ANTHROPIC_API_KEY` | Anthropic API key | - |
| `EMBEDDING_MODEL` | Text embedding model | `sentence-transformers/all-MiniLM-L6-v2` |

## Examples

Run the example scripts:

```bash
# Quick start demo
python examples/quickstart.py

# Multimodal ingestion demo
python examples/multimodal_demo.py

# API client demo (requires running server)
python examples/api_client.py
```

## Development

### Local Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the API server
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

### Testing

```bash
# Run tests
pytest tests/

# Run with coverage
pytest --cov=src tests/
```

## Architecture

```
┌─────────────────┐     ┌─────────────────┐
│   API Layer     │     │   MCP Server    │
│   (FastAPI)     │     │   (Qdrant)      │
└────────┬────────┘     └────────┬────────┘
         │                       │
         └───────────┬───────────┘
                     │
              ┌──────▼──────┐
              │   Knowledge │
              │    Agent    │
              └──────┬──────┘
                     │
    ┌────────┬───────┼───────┬────────┐
    │        │       │       │        │
┌───▼───┐┌───▼───┐┌──▼──┐┌───▼───┐┌───▼───┐
│ Docs  ││ Image ││Code ││ Audio ││ Video │
│Process││Process││Proc ││Process││Process│
└───┬───┘└───┬───┘└──┬──┘└───┬───┘└───┬───┘
    │        │       │       │        │
    └────────┴───────┼───────┴────────┘
                     │
              ┌──────▼──────┐
              │   Qdrant    │
              │   Vector DB │
              └─────────────┘
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Acknowledgments

- [Qdrant](https://qdrant.tech/) - Vector search engine
- [Sentence Transformers](https://www.sbert.net/) - Embedding models
- [FastAPI](https://fastapi.tiangolo.com/) - API framework

---

Built for the Qdrant AI Agent Challenge - Addressing accessibility and inclusive education through AI-powered multimodal search.
