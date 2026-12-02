"""PPTX -> slide images + speaker notes -> Markdown."""
from pathlib import Path


def parse_pptx(path: Path) -> str:
    """Render slides, describe them via a VLM, merge with speaker notes into Markdown."""
    raise NotImplementedError
