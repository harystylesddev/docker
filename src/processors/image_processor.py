"""
Image processor for extracting visual content and metadata.
"""
from typing import Dict, Any, List
from pathlib import Path
from loguru import logger
import sys

sys.path.insert(0, "/app")
from src.processors.base_processor import BaseProcessor
from config.settings import settings


class ImageProcessor(BaseProcessor):
    """Process image files and extract visual features."""

    def get_supported_extensions(self) -> List[str]:
        return settings.supported_image_formats

    def process(self, file_path: str, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Process an image file.

        Args:
            file_path: Path to image
            metadata: Additional metadata

        Returns:
            Dict with image data and metadata
        """
        from PIL import Image
        import pytesseract

        path = Path(file_path)

        # Open and analyze image
        img = Image.open(file_path)

        # Extract basic image info
        img_metadata = self.get_base_metadata(file_path)
        img_metadata.update({
            "content_type": "image",
            "width": img.width,
            "height": img.height,
            "format": img.format,
            "mode": img.mode,
            "aspect_ratio": round(img.width / img.height, 2) if img.height > 0 else 0,
        })

        # Try to extract text from image (OCR)
        ocr_text = ""
        try:
            ocr_text = pytesseract.image_to_string(img)
            if ocr_text.strip():
                img_metadata["has_text"] = True
                img_metadata["ocr_text"] = ocr_text.strip()
        except Exception as e:
            logger.debug(f"OCR failed for {file_path}: {e}")
            img_metadata["has_text"] = False

        # Extract EXIF data if available
        exif_data = self._extract_exif(img)
        if exif_data:
            img_metadata["exif"] = exif_data

        if metadata:
            img_metadata.update(metadata)

        # Generate description for accessibility
        description = self._generate_description(img_metadata)

        return {
            "id": self.generate_id(),
            "file_path": file_path,
            "description": description,
            "ocr_text": ocr_text,
            "metadata": img_metadata,
        }

    def _extract_exif(self, img) -> Dict[str, Any]:
        """Extract EXIF metadata from image."""
        try:
            from PIL.ExifTags import TAGS

            exif_dict = {}
            exif_data = img.getexif()

            if exif_data:
                for tag_id, value in exif_data.items():
                    tag = TAGS.get(tag_id, tag_id)
                    if isinstance(value, bytes):
                        continue  # Skip binary data
                    exif_dict[tag] = str(value)

            return exif_dict

        except Exception:
            return {}

    def _generate_description(self, metadata: Dict[str, Any]) -> str:
        """Generate a text description of the image for accessibility."""
        parts = []

        # Basic info
        parts.append(f"Image: {metadata.get('file_name', 'Unknown')}")
        parts.append(f"Size: {metadata.get('width', 0)}x{metadata.get('height', 0)}")
        parts.append(f"Format: {metadata.get('format', 'Unknown')}")

        # OCR text
        if metadata.get("has_text") and metadata.get("ocr_text"):
            text_preview = metadata["ocr_text"][:200]
            parts.append(f"Contains text: {text_preview}")

        return " | ".join(parts)

    def extract_dominant_colors(self, file_path: str, num_colors: int = 5) -> List[tuple]:
        """
        Extract dominant colors from an image.

        Args:
            file_path: Path to image
            num_colors: Number of colors to extract

        Returns:
            List of RGB tuples
        """
        from PIL import Image
        from collections import Counter

        try:
            img = Image.open(file_path)
            img = img.convert("RGB")
            img = img.resize((100, 100))  # Reduce size for speed

            pixels = list(img.getdata())
            # Quantize colors
            quantized = [(p[0] // 32 * 32, p[1] // 32 * 32, p[2] // 32 * 32) for p in pixels]

            color_counts = Counter(quantized)
            return [color for color, _ in color_counts.most_common(num_colors)]

        except Exception as e:
            logger.error(f"Error extracting colors from {file_path}: {e}")
            return []
