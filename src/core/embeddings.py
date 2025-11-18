"""
Embedding generation for different data modalities.
"""
from typing import List, Union, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
from loguru import logger
import sys

sys.path.insert(0, "/app")
from config.settings import settings


class EmbeddingGenerator:
    """
    Generates embeddings for various data types using appropriate models.
    """

    def __init__(self):
        """Initialize embedding models."""
        self._text_model = None
        self._image_model = None
        self._code_model = None

    @property
    def text_model(self) -> SentenceTransformer:
        """Lazy load text embedding model."""
        if self._text_model is None:
            logger.info(f"Loading text embedding model: {settings.embedding_model}")
            self._text_model = SentenceTransformer(settings.embedding_model)
        return self._text_model

    @property
    def image_model(self) -> SentenceTransformer:
        """Lazy load image embedding model (CLIP)."""
        if self._image_model is None:
            logger.info(f"Loading image embedding model: {settings.image_embedding_model}")
            self._image_model = SentenceTransformer(settings.image_embedding_model)
        return self._image_model

    @property
    def code_model(self) -> SentenceTransformer:
        """Lazy load code embedding model."""
        if self._code_model is None:
            logger.info(f"Loading code embedding model: {settings.code_embedding_model}")
            # Use a code-specific model or fall back to text model
            try:
                from transformers import AutoModel, AutoTokenizer
                self._code_model = SentenceTransformer("microsoft/codebert-base")
            except Exception:
                logger.warning("CodeBERT not available, using text model for code")
                self._code_model = self.text_model
        return self._code_model

    def embed_text(self, text: Union[str, List[str]]) -> np.ndarray:
        """
        Generate embeddings for text.

        Args:
            text: Single string or list of strings

        Returns:
            Numpy array of embeddings
        """
        if isinstance(text, str):
            text = [text]

        embeddings = self.text_model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return embeddings

    def embed_image(self, image_path: str) -> np.ndarray:
        """
        Generate embedding for an image using CLIP.

        Args:
            image_path: Path to image file

        Returns:
            Numpy array embedding
        """
        from PIL import Image

        try:
            image = Image.open(image_path)
            embedding = self.image_model.encode(
                image,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return embedding

        except Exception as e:
            logger.error(f"Error embedding image {image_path}: {e}")
            raise

    def embed_images(self, image_paths: List[str]) -> np.ndarray:
        """
        Generate embeddings for multiple images.

        Args:
            image_paths: List of paths to images

        Returns:
            Numpy array of embeddings
        """
        from PIL import Image

        images = []
        for path in image_paths:
            try:
                images.append(Image.open(path))
            except Exception as e:
                logger.warning(f"Could not load image {path}: {e}")
                continue

        if not images:
            return np.array([])

        embeddings = self.image_model.encode(
            images,
            normalize_embeddings=True,
            show_progress_bar=len(images) > 10,
        )

        return embeddings

    def embed_code(self, code: Union[str, List[str]], language: str = None) -> np.ndarray:
        """
        Generate embeddings for code snippets.

        Args:
            code: Code string or list of code strings
            language: Programming language (optional, for context)

        Returns:
            Numpy array of embeddings
        """
        if isinstance(code, str):
            code = [code]

        # Add language context if provided
        if language:
            code = [f"# Language: {language}\n{c}" for c in code]

        embeddings = self.code_model.encode(
            code,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return embeddings

    def embed_audio_transcript(self, transcript: str) -> np.ndarray:
        """
        Generate embedding for audio transcript.

        Args:
            transcript: Transcribed audio text

        Returns:
            Numpy array embedding
        """
        return self.embed_text(transcript)

    def embed_video_description(self, description: str) -> np.ndarray:
        """
        Generate embedding for video description/transcript.

        Args:
            description: Video description or transcript

        Returns:
            Numpy array embedding
        """
        return self.embed_text(description)

    def embed_query(self, query: str, modality: str = "text") -> np.ndarray:
        """
        Generate embedding for a search query.

        Args:
            query: Search query string
            modality: Target modality ('text', 'image', 'code', 'audio', 'video')

        Returns:
            Numpy array embedding
        """
        if modality == "image":
            # For image search, use CLIP text encoder
            return self.image_model.encode(
                query,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        elif modality == "code":
            return self.embed_code(query)[0]
        else:
            return self.embed_text(query)[0]

    def compute_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray,
    ) -> float:
        """
        Compute cosine similarity between two embeddings.

        Args:
            embedding1: First embedding
            embedding2: Second embedding

        Returns:
            Similarity score between 0 and 1
        """
        # Normalize if not already
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        embedding1 = embedding1 / norm1
        embedding2 = embedding2 / norm2

        return float(np.dot(embedding1, embedding2))
