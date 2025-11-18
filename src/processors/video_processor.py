"""
Video processor for frame extraction, transcription, and analysis.
"""
from typing import Dict, Any, List
from pathlib import Path
from loguru import logger
import tempfile
import os
import sys

sys.path.insert(0, "/app")
from src.processors.base_processor import BaseProcessor
from src.processors.audio_processor import AudioProcessor
from config.settings import settings


class VideoProcessor(BaseProcessor):
    """Process video files and extract frames, audio, and metadata."""

    def get_supported_extensions(self) -> List[str]:
        return settings.supported_video_formats

    def process(self, file_path: str, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Process a video file.

        Args:
            file_path: Path to video file
            metadata: Additional metadata

        Returns:
            Dict with video data and metadata
        """
        from moviepy.editor import VideoFileClip

        path = Path(file_path)

        # Load video
        video = VideoFileClip(file_path)

        # Extract video metadata
        video_metadata = self.get_base_metadata(file_path)
        video_metadata.update({
            "content_type": "video",
            "duration_seconds": video.duration,
            "duration_formatted": self._format_duration(video.duration),
            "width": video.size[0],
            "height": video.size[1],
            "fps": video.fps,
            "frame_count": int(video.duration * video.fps),
            "has_audio": video.audio is not None,
        })

        # Extract key frames
        key_frames = self._extract_key_frames(video, file_path)
        video_metadata["key_frame_count"] = len(key_frames)

        # Extract and transcribe audio
        transcript = ""
        if video.audio is not None:
            transcript = self._extract_and_transcribe_audio(video, file_path)
            if transcript:
                video_metadata["has_transcript"] = True
                video_metadata["word_count"] = len(transcript.split())

        video.close()

        if metadata:
            video_metadata.update(metadata)

        # Chunk transcript for embedding
        chunks = self.chunk_text(transcript) if transcript else []

        return {
            "id": self.generate_id(),
            "file_path": file_path,
            "transcript": transcript,
            "key_frames": key_frames,
            "chunks": chunks,
            "metadata": video_metadata,
        }

    def _extract_key_frames(
        self,
        video,
        file_path: str,
        num_frames: int = 5,
    ) -> List[str]:
        """
        Extract key frames from video.

        Args:
            video: VideoFileClip object
            file_path: Original file path
            num_frames: Number of frames to extract

        Returns:
            List of paths to extracted frames
        """
        from PIL import Image
        import numpy as np

        try:
            frames_dir = Path(file_path).parent / f"{Path(file_path).stem}_frames"
            frames_dir.mkdir(exist_ok=True)

            frame_paths = []
            duration = video.duration

            # Calculate frame timestamps
            if duration <= 0:
                return []

            timestamps = [
                duration * i / (num_frames + 1)
                for i in range(1, num_frames + 1)
            ]

            for i, t in enumerate(timestamps):
                try:
                    frame = video.get_frame(t)
                    frame_img = Image.fromarray(np.uint8(frame))

                    frame_path = frames_dir / f"frame_{i:03d}.jpg"
                    frame_img.save(frame_path)
                    frame_paths.append(str(frame_path))

                except Exception as e:
                    logger.warning(f"Error extracting frame at {t}s: {e}")

            return frame_paths

        except Exception as e:
            logger.error(f"Error extracting key frames: {e}")
            return []

    def _extract_and_transcribe_audio(self, video, file_path: str) -> str:
        """
        Extract audio from video and transcribe.

        Args:
            video: VideoFileClip object
            file_path: Original file path

        Returns:
            Transcribed text
        """
        try:
            # Create temporary audio file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                audio_path = tmp.name

            # Extract audio
            video.audio.write_audiofile(
                audio_path,
                codec="pcm_s16le",
                verbose=False,
                logger=None,
            )

            # Transcribe using AudioProcessor
            audio_processor = AudioProcessor()
            transcript = audio_processor._transcribe_audio(audio_path)

            # Clean up
            os.unlink(audio_path)

            return transcript

        except Exception as e:
            logger.error(f"Error transcribing video audio: {e}")
            return ""

    def _format_duration(self, seconds: float) -> str:
        """Format duration as HH:MM:SS."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)

        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    def generate_video_summary(self, file_path: str) -> str:
        """
        Generate a text summary of the video for search.

        Args:
            file_path: Path to video

        Returns:
            Summary text
        """
        result = self.process(file_path)

        parts = [
            f"Video: {result['metadata'].get('file_name', 'Unknown')}",
            f"Duration: {result['metadata'].get('duration_formatted', 'Unknown')}",
            f"Resolution: {result['metadata'].get('width', 0)}x{result['metadata'].get('height', 0)}",
        ]

        if result.get("transcript"):
            # Include first part of transcript
            transcript_preview = result["transcript"][:500]
            parts.append(f"Content: {transcript_preview}")

        return " | ".join(parts)
