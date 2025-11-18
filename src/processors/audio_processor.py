"""
Audio processor for transcription and analysis.
"""
from typing import Dict, Any, List
from pathlib import Path
from loguru import logger
import sys

sys.path.insert(0, "/app")
from src.processors.base_processor import BaseProcessor
from config.settings import settings


class AudioProcessor(BaseProcessor):
    """Process audio files and extract transcriptions."""

    def get_supported_extensions(self) -> List[str]:
        return settings.supported_audio_formats

    def process(self, file_path: str, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Process an audio file.

        Args:
            file_path: Path to audio file
            metadata: Additional metadata

        Returns:
            Dict with transcription and metadata
        """
        from pydub import AudioSegment

        path = Path(file_path)
        extension = path.suffix.lower()

        # Load audio file
        if extension == ".mp3":
            audio = AudioSegment.from_mp3(file_path)
        elif extension == ".wav":
            audio = AudioSegment.from_wav(file_path)
        elif extension == ".flac":
            audio = AudioSegment.from_file(file_path, format="flac")
        elif extension == ".ogg":
            audio = AudioSegment.from_ogg(file_path)
        elif extension == ".m4a":
            audio = AudioSegment.from_file(file_path, format="m4a")
        else:
            audio = AudioSegment.from_file(file_path)

        # Extract audio metadata
        audio_metadata = self.get_base_metadata(file_path)
        audio_metadata.update({
            "content_type": "audio",
            "duration_seconds": len(audio) / 1000,
            "duration_formatted": self._format_duration(len(audio) / 1000),
            "channels": audio.channels,
            "sample_rate": audio.frame_rate,
            "bit_depth": audio.sample_width * 8,
        })

        # Transcribe audio using Whisper API or local model
        transcript = self._transcribe_audio(file_path)

        if transcript:
            audio_metadata["has_transcript"] = True
            audio_metadata["word_count"] = len(transcript.split())

        if metadata:
            audio_metadata.update(metadata)

        # Chunk transcript for embedding
        chunks = self.chunk_text(transcript) if transcript else []

        return {
            "id": self.generate_id(),
            "file_path": file_path,
            "transcript": transcript,
            "chunks": chunks,
            "metadata": audio_metadata,
        }

    def _transcribe_audio(self, file_path: str) -> str:
        """
        Transcribe audio using available services.

        Args:
            file_path: Path to audio file

        Returns:
            Transcribed text
        """
        # Try OpenAI Whisper API first
        if settings.openai_api_key:
            try:
                return self._transcribe_with_openai(file_path)
            except Exception as e:
                logger.warning(f"OpenAI transcription failed: {e}")

        # Fallback to local Whisper model
        try:
            return self._transcribe_with_local_whisper(file_path)
        except Exception as e:
            logger.warning(f"Local Whisper transcription failed: {e}")

        # Return empty if all methods fail
        logger.warning(f"Could not transcribe {file_path}")
        return ""

    def _transcribe_with_openai(self, file_path: str) -> str:
        """Transcribe using OpenAI Whisper API."""
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key)

        with open(file_path, "rb") as audio_file:
            transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                response_format="text",
            )

        return transcript

    def _transcribe_with_local_whisper(self, file_path: str) -> str:
        """Transcribe using local Whisper model."""
        try:
            import whisper

            model = whisper.load_model("base")
            result = model.transcribe(file_path)
            return result["text"]

        except ImportError:
            logger.warning("Local Whisper not available")
            return ""

    def _format_duration(self, seconds: float) -> str:
        """Format duration as HH:MM:SS."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)

        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    def extract_audio_features(self, file_path: str) -> Dict[str, Any]:
        """
        Extract audio features for analysis.

        Args:
            file_path: Path to audio file

        Returns:
            Dict with audio features
        """
        try:
            import numpy as np
            from pydub import AudioSegment

            audio = AudioSegment.from_file(file_path)
            samples = np.array(audio.get_array_of_samples())

            # Calculate basic features
            features = {
                "rms_energy": float(np.sqrt(np.mean(samples**2))),
                "zero_crossing_rate": float(
                    np.mean(np.abs(np.diff(np.sign(samples)))) / 2
                ),
                "max_amplitude": float(np.max(np.abs(samples))),
            }

            return features

        except Exception as e:
            logger.error(f"Error extracting audio features: {e}")
            return {}
