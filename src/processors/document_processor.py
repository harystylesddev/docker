"""
Document processor for PDFs, DOCX, TXT, and Markdown files.
"""
from typing import Dict, Any, List
from pathlib import Path
from loguru import logger
import sys

sys.path.insert(0, "/app")
from src.processors.base_processor import BaseProcessor
from config.settings import settings


class DocumentProcessor(BaseProcessor):
    """Process document files and extract text content."""

    def get_supported_extensions(self) -> List[str]:
        return settings.supported_document_formats

    def process(self, file_path: str, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Process a document file and extract text.

        Args:
            file_path: Path to document
            metadata: Additional metadata

        Returns:
            Dict with extracted content and metadata
        """
        path = Path(file_path)
        extension = path.suffix.lower()

        # Extract text based on file type
        if extension == ".pdf":
            content = self._extract_pdf(file_path)
        elif extension == ".docx":
            content = self._extract_docx(file_path)
        elif extension == ".xlsx":
            content = self._extract_xlsx(file_path)
        elif extension in [".txt", ".md"]:
            content = self._extract_text(file_path)
        else:
            raise ValueError(f"Unsupported document format: {extension}")

        # Build metadata
        doc_metadata = self.get_base_metadata(file_path)
        doc_metadata.update({
            "content_type": "document",
            "document_type": extension[1:],  # Remove dot
            "character_count": len(content),
            "word_count": len(content.split()),
        })

        if metadata:
            doc_metadata.update(metadata)

        # Chunk content for embedding
        chunks = self.chunk_text(content)

        return {
            "id": self.generate_id(),
            "content": content,
            "chunks": chunks,
            "metadata": doc_metadata,
        }

    def _extract_pdf(self, file_path: str) -> str:
        """Extract text from PDF file."""
        try:
            from PyPDF2 import PdfReader

            reader = PdfReader(file_path)
            text_parts = []

            for page in reader.pages:
                text = page.extract_text()
                if text:
                    text_parts.append(text)

            return "\n\n".join(text_parts)

        except Exception as e:
            logger.error(f"Error extracting PDF {file_path}: {e}")
            raise

    def _extract_docx(self, file_path: str) -> str:
        """Extract text from DOCX file."""
        try:
            from docx import Document

            doc = Document(file_path)
            text_parts = []

            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text_parts.append(paragraph.text)

            # Also extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = [cell.text for cell in row.cells if cell.text.strip()]
                    if row_text:
                        text_parts.append(" | ".join(row_text))

            return "\n\n".join(text_parts)

        except Exception as e:
            logger.error(f"Error extracting DOCX {file_path}: {e}")
            raise

    def _extract_xlsx(self, file_path: str) -> str:
        """Extract text from Excel file."""
        try:
            from openpyxl import load_workbook

            wb = load_workbook(file_path, data_only=True)
            text_parts = []

            for sheet_name in wb.sheetnames:
                sheet = wb[sheet_name]
                text_parts.append(f"Sheet: {sheet_name}")

                for row in sheet.iter_rows(values_only=True):
                    row_text = [str(cell) for cell in row if cell is not None]
                    if row_text:
                        text_parts.append(" | ".join(row_text))

            return "\n".join(text_parts)

        except Exception as e:
            logger.error(f"Error extracting XLSX {file_path}: {e}")
            raise

    def _extract_text(self, file_path: str) -> str:
        """Extract text from plain text or markdown file."""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()

        except Exception as e:
            logger.error(f"Error reading text file {file_path}: {e}")
            raise
