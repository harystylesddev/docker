"""
Base processor class for multimodal data.
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, List
import uuid
from datetime import datetime


class BaseProcessor(ABC):
    """Abstract base class for all data processors."""

    @abstractmethod
    def process(self, file_path: str, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Process a file and extract content for embedding.

        Args:
            file_path: Path to the file
            metadata: Additional metadata

        Returns:
            Dict with 'content', 'metadata', and other extracted info
        """
        pass

    @abstractmethod
    def get_supported_extensions(self) -> List[str]:
        """Return list of supported file extensions."""
        pass

    def generate_id(self) -> str:
        """Generate a unique ID for a data point."""
        return str(uuid.uuid4())

    def get_base_metadata(self, file_path: str) -> Dict[str, Any]:
        """Get base metadata for any file."""
        import os
        from pathlib import Path

        path = Path(file_path)
        stat = os.stat(file_path)

        return {
            "file_name": path.name,
            "file_path": str(path.absolute()),
            "file_extension": path.suffix.lower(),
            "file_size_bytes": stat.st_size,
            "created_at": datetime.fromtimestamp(stat.st_ctime).isoformat(),
            "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            "processed_at": datetime.now().isoformat(),
        }

    def chunk_text(
        self,
        text: str,
        chunk_size: int = 1000,
        overlap: int = 200,
    ) -> List[str]:
        """
        Split text into overlapping chunks.

        Args:
            text: Text to chunk
            chunk_size: Maximum characters per chunk
            overlap: Overlap between chunks

        Returns:
            List of text chunks
        """
        if len(text) <= chunk_size:
            return [text]

        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size

            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence endings
                for sep in ['. ', '.\n', '! ', '? ', '\n\n']:
                    last_sep = text[start:end].rfind(sep)
                    if last_sep > chunk_size // 2:
                        end = start + last_sep + len(sep)
                        break

            chunks.append(text[start:end].strip())
            start = end - overlap

        return chunks
