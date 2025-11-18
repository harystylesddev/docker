"""
Code processor for analyzing and embedding source code.
"""
from typing import Dict, Any, List
from pathlib import Path
from loguru import logger
import sys

sys.path.insert(0, "/app")
from src.processors.base_processor import BaseProcessor
from config.settings import settings


class CodeProcessor(BaseProcessor):
    """Process source code files and extract structure."""

    # Language detection by extension
    LANGUAGE_MAP = {
        ".py": "python",
        ".js": "javascript",
        ".ts": "typescript",
        ".java": "java",
        ".cpp": "cpp",
        ".c": "c",
        ".go": "go",
        ".rs": "rust",
        ".rb": "ruby",
        ".php": "php",
        ".swift": "swift",
        ".kt": "kotlin",
        ".scala": "scala",
        ".r": "r",
        ".sql": "sql",
        ".sh": "bash",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".json": "json",
        ".xml": "xml",
        ".html": "html",
        ".css": "css",
    }

    def get_supported_extensions(self) -> List[str]:
        return settings.supported_code_formats

    def process(self, file_path: str, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Process a source code file.

        Args:
            file_path: Path to code file
            metadata: Additional metadata

        Returns:
            Dict with code content and analysis
        """
        path = Path(file_path)
        extension = path.suffix.lower()
        language = self.LANGUAGE_MAP.get(extension, "unknown")

        # Read code content
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()

        # Analyze code
        analysis = self._analyze_code(content, language)

        # Build metadata
        code_metadata = self.get_base_metadata(file_path)
        code_metadata.update({
            "content_type": "code",
            "language": language,
            "line_count": len(content.splitlines()),
            "character_count": len(content),
            **analysis,
        })

        if metadata:
            code_metadata.update(metadata)

        # Extract meaningful chunks (functions, classes)
        chunks = self._extract_code_chunks(content, language)

        return {
            "id": self.generate_id(),
            "content": content,
            "chunks": chunks,
            "language": language,
            "metadata": code_metadata,
        }

    def _analyze_code(self, content: str, language: str) -> Dict[str, Any]:
        """Analyze code structure and complexity."""
        lines = content.splitlines()

        analysis = {
            "blank_lines": sum(1 for line in lines if not line.strip()),
            "comment_lines": 0,
            "code_lines": 0,
            "imports": [],
            "functions": [],
            "classes": [],
        }

        # Language-specific analysis
        if language == "python":
            analysis.update(self._analyze_python(content, lines))
        elif language in ["javascript", "typescript"]:
            analysis.update(self._analyze_javascript(content, lines))
        elif language == "java":
            analysis.update(self._analyze_java(content, lines))
        else:
            # Generic analysis
            for line in lines:
                stripped = line.strip()
                if stripped.startswith(("#", "//", "/*", "*")):
                    analysis["comment_lines"] += 1
                elif stripped:
                    analysis["code_lines"] += 1

        return analysis

    def _analyze_python(self, content: str, lines: List[str]) -> Dict[str, Any]:
        """Analyze Python code."""
        import re

        result = {
            "comment_lines": 0,
            "code_lines": 0,
            "imports": [],
            "functions": [],
            "classes": [],
        }

        in_multiline_string = False

        for line in lines:
            stripped = line.strip()

            # Track multiline strings
            if '"""' in stripped or "'''" in stripped:
                in_multiline_string = not in_multiline_string

            if in_multiline_string or stripped.startswith("#"):
                result["comment_lines"] += 1
            elif stripped:
                result["code_lines"] += 1

            # Extract imports
            if stripped.startswith("import ") or stripped.startswith("from "):
                result["imports"].append(stripped)

            # Extract function definitions
            func_match = re.match(r"def\s+(\w+)\s*\(", stripped)
            if func_match:
                result["functions"].append(func_match.group(1))

            # Extract class definitions
            class_match = re.match(r"class\s+(\w+)", stripped)
            if class_match:
                result["classes"].append(class_match.group(1))

        return result

    def _analyze_javascript(self, content: str, lines: List[str]) -> Dict[str, Any]:
        """Analyze JavaScript/TypeScript code."""
        import re

        result = {
            "comment_lines": 0,
            "code_lines": 0,
            "imports": [],
            "functions": [],
            "classes": [],
        }

        in_multiline_comment = False

        for line in lines:
            stripped = line.strip()

            # Track multiline comments
            if "/*" in stripped:
                in_multiline_comment = True
            if "*/" in stripped:
                in_multiline_comment = False

            if in_multiline_comment or stripped.startswith("//"):
                result["comment_lines"] += 1
            elif stripped:
                result["code_lines"] += 1

            # Extract imports
            if "import " in stripped or "require(" in stripped:
                result["imports"].append(stripped)

            # Extract function definitions
            func_patterns = [
                r"function\s+(\w+)\s*\(",
                r"const\s+(\w+)\s*=\s*(?:async\s*)?\(",
                r"(\w+)\s*:\s*(?:async\s*)?\(",
            ]
            for pattern in func_patterns:
                match = re.search(pattern, stripped)
                if match:
                    result["functions"].append(match.group(1))
                    break

            # Extract class definitions
            class_match = re.match(r"class\s+(\w+)", stripped)
            if class_match:
                result["classes"].append(class_match.group(1))

        return result

    def _analyze_java(self, content: str, lines: List[str]) -> Dict[str, Any]:
        """Analyze Java code."""
        import re

        result = {
            "comment_lines": 0,
            "code_lines": 0,
            "imports": [],
            "functions": [],
            "classes": [],
        }

        in_multiline_comment = False

        for line in lines:
            stripped = line.strip()

            if "/*" in stripped:
                in_multiline_comment = True
            if "*/" in stripped:
                in_multiline_comment = False

            if in_multiline_comment or stripped.startswith("//"):
                result["comment_lines"] += 1
            elif stripped:
                result["code_lines"] += 1

            # Extract imports
            if stripped.startswith("import "):
                result["imports"].append(stripped)

            # Extract method definitions
            method_match = re.search(
                r"(?:public|private|protected)?\s*(?:static)?\s*\w+\s+(\w+)\s*\(",
                stripped
            )
            if method_match and method_match.group(1) not in ["if", "while", "for", "switch"]:
                result["functions"].append(method_match.group(1))

            # Extract class definitions
            class_match = re.search(r"class\s+(\w+)", stripped)
            if class_match:
                result["classes"].append(class_match.group(1))

        return result

    def _extract_code_chunks(self, content: str, language: str) -> List[str]:
        """Extract meaningful code chunks (functions, classes)."""
        # For now, use simple chunking
        # TODO: Implement AST-based chunking for better results
        return self.chunk_text(content, chunk_size=500, overlap=100)
